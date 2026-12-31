import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import { EventEmitter } from "node:events";
import {
    existsSync,
    mkdirSync,
    mkdtempSync,
    realpathSync,
    rmSync,
    symlinkSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { PassThrough } from "node:stream";
import { seededRandom } from "../extras/multiplayer/link";
import * as project from "../project";
import { downloadCloudflared } from "./cloudflared";
import { parseCliArgs } from "./index";
import { shareProject } from "./share";
import * as origins from "./share-origin";
import { shareOrigin } from "./share-origin";

const HOST = "game-fixture.trycloudflare.com";
const SIGNALS = ["SIGINT", "SIGTERM", "SIGHUP"] as const;

let root = "";
beforeEach(() => {
    root = realpathSync(mkdtempSync(join(tmpdir(), "shallot-share-test-")));
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

test("sharing is a separate verb and refuses other options", () => {
    expect(parseCliArgs(["share", "my-game"])).toEqual({ kind: "share", dir: "my-game" });
    expect(parseCliArgs(["share"])).toEqual({ kind: "share", dir: "." });
    expect(() => parseCliArgs(["share", "--target", "mac"])).toThrow("without other options");
    expect(() => parseCliArgs(["share", "a", "b"])).toThrow("without other options");
});

test("a cloudflared that is missing, changed or built for no such host is refused unwritten", async () => {
    const { signal } = new AbortController();
    const fetch = spyOn(globalThis, "fetch");
    try {
        fetch.mockResolvedValue(new Response("gone", { status: 404 }));
        await expect(downloadCloudflared(root, signal)).rejects.toThrow("HTTP 404");
        fetch.mockResolvedValue(new Response("not cloudflared"));
        await expect(downloadCloudflared(root, signal)).rejects.toThrow("checksum mismatch");
        expect(String(fetch.mock.calls[0]![0])).toStartWith(
            "https://github.com/cloudflare/cloudflared/releases/download/2026.12.2/cloudflared-",
        );
        expect(existsSync(join(root, "cloudflared"))).toBe(false);
        const platform = Object.getOwnPropertyDescriptor(process, "platform")!;
        Object.defineProperty(process, "platform", { ...platform, value: "plan9" });
        try {
            await expect(downloadCloudflared(root, signal)).rejects.toThrow(
                "not supported on plan9",
            );
        } finally {
            Object.defineProperty(process, "platform", platform);
        }
        expect(fetch).toHaveBeenCalledTimes(2);
    } finally {
        fetch.mockRestore();
    }
});

/** A socket's outcome: the first message, or undefined when it is refused. */
function open(url: string, headers: Record<string, string>): Promise<string | undefined> {
    const socket = new WebSocket(url, { headers } as unknown as string[]);
    return new Promise((resolve) => {
        socket.addEventListener("message", ({ data }) => {
            resolve(String(data));
            socket.close();
        });
        socket.addEventListener("error", () => resolve(undefined));
    });
}

test("the origin serves the built site and the game's rooms and sockets to its own hosts alone", async () => {
    const site = join(root, "site");
    mkdirSync(join(site, "assets"), { recursive: true });
    writeFileSync(join(site, "index.html"), "page");
    writeFileSync(join(site, "assets/a b.js"), "script");
    writeFileSync(join(site, "data.unknown"), "bytes");
    writeFileSync(join(root, "secret"), "secret");
    symlinkSync(join(root, "secret"), join(site, "link"));
    const seen: { method: string; url: string; body: string; headers: Headers }[] = [];
    const game = Bun.serve({
        hostname: "127.0.0.1",
        port: 0,
        async fetch(request, server) {
            if (server.upgrade(request)) return;
            const { pathname, search } = new URL(request.url);
            const body = await request.text();
            seen.push({
                method: request.method,
                url: pathname + search,
                body,
                headers: request.headers,
            });
            return Response.json("rooms", {
                status: 201,
                headers: { "X-Game": "1", "Cache-Control": "public" },
            });
        },
        websocket: { open: (socket) => void socket.send("seat"), message() {} },
    });
    const origin = await shareOrigin(site, game.port!);
    const own = { Host: new URL(origin.url).host };
    const tunnel = { Host: HOST };
    const get = (path: string, init: RequestInit = {}) =>
        fetch(origin.url + path, { headers: own, ...init });
    try {
        expect((await get("/", { headers: tunnel })).status).toBe(403);
        origin.allow(new URL(`https://${HOST}/`));
        for (const headers of [own, tunnel]) {
            const page = await get("/?v=1", { headers });
            expect(await page.text()).toBe("page");
            expect(Object.fromEntries(page.headers)).toMatchObject({
                "content-type": "text/html",
                "cache-control": "no-store",
                "cross-origin-opener-policy": "same-origin",
                "cross-origin-embedder-policy": "require-corp",
            });
        }
        const script = await get("/assets/a%20b.js");
        expect([await script.text(), script.headers.get("content-type")]).toEqual([
            "script",
            "text/javascript",
        ]);
        expect((await get("/data.unknown")).headers.get("content-type")).toBe(
            "application/octet-stream",
        );
        const head = await get("/", { method: "HEAD" });
        expect([head.status, await head.text()]).toEqual([200, ""]);
        for (const path of ["/link", "/missing", "/assets", "/%E0%A4%A", "/..%2fsecret"])
            expect((await get(path)).status, path).toBe(404);
        expect((await get("/", { method: "POST" })).status).toBe(404);

        for (const [method, body] of [
            ["GET", undefined],
            ["POST", "ask"],
        ] as const) {
            const rooms = await get("/rooms?x=1", {
                method,
                body,
                headers: { ...tunnel, Origin: `https://${HOST}` },
            });
            expect(rooms.status).toBe(201);
            expect(await rooms.json()).toBe("rooms");
            expect(rooms.headers.get("x-game")).toBe("1");
            // The origin's own policy stands over the game's.
            expect(rooms.headers.get("cache-control")).toBe("no-store");
        }
        expect(seen.map(({ method, url, body }) => [method, url, body])).toEqual([
            ["GET", "/rooms?x=1", ""],
            ["POST", "/rooms?x=1", "ask"],
        ]);
        expect((await get("/rooms", { method: "DELETE" })).status).toBe(404);
        const foreign = await get("/rooms", {
            headers: { ...own, Origin: "https://elsewhere.example" },
        });
        expect(foreign.status).toBe(403);
        expect(seen).toHaveLength(2);

        const ws = origin.url.replace("http", "ws");
        const page = { ...tunnel, Origin: `https://${HOST}` };
        expect(await open(`${ws}/?room=a`, page)).toBe("seat");
        expect(await open(`${ws}/`, { Origin: origin.url })).toBe("seat");
        for (const [path, headers] of [
            ["/", tunnel],
            ["/", { ...page, Origin: origin.url }],
            ["/", { ...page, Host: "elsewhere.example" }],
            ["/other", page],
        ] as const)
            expect(await open(ws + path, headers)).toBeUndefined();

        game.stop(true);
        await expect(get("/rooms")).rejects.toThrow();
    } finally {
        game.stop(true);
        await origin.close();
    }
    await expect(get("/")).rejects.toThrow();
});

interface Child extends EventEmitter {
    name: string;
    stdout: PassThrough;
    stderr: PassThrough;
    ended: boolean;
    end(code: number | null, signal?: string): void;
}

const settle = () => new Promise((resolve) => setImmediate(resolve));

/** The steps of one share, each an event its child or the network brings. */
const STEPS = ["build ends", "port", "download", "address", "registered"] as const;
/** What cuts a share short after some step. */
const CUTS = [
    ...SIGNALS,
    "build fails",
    "game exits",
    "tunnel exits",
    "download fails",
    "startup runs out",
    "two signals",
] as const;

/**
 * One share whose children, download and clock are the test's. A cut comes after `reached` steps, and
 * applies only where its subject is alive; the rest of the steps never come.
 */
async function play(random: () => number, ran: Record<string, number>): Promise<void> {
    const pick = <T>(from: readonly T[]) => from[Math.floor(random() * from.length)]!;
    const cut = pick(CUTS);
    const reached = Math.floor(random() * (STEPS.length + 1));
    const stubborn = random() < 0.3;
    const children: Child[] = [];
    const deadlines: AbortController[] = [];
    const order: string[] = [];
    const shown: string[] = [];
    let origin: Awaited<ReturnType<typeof shareOrigin>> | undefined;
    let temp = "";
    let downloading: PromiseWithResolvers<string> | undefined;
    writeFileSync(join(root, "server.ts"), "");
    const listeners = () => SIGNALS.map((signal) => process.listenerCount(signal));
    const before = listeners();
    const real = shareOrigin;
    const mocks = [
        spyOn(project, "resolveViteCli").mockReturnValue("vite.js"),
        spyOn(childProcess, "spawn").mockImplementation(((
            _command: string,
            args: string[],
            options: { env: Record<string, string> },
        ) => {
            const name = args[0] === "vite.js" ? "build" : args[0] === "tunnel" ? "tunnel" : "game";
            const child = Object.assign(new EventEmitter(), {
                name,
                stdout: new PassThrough(),
                stderr: new PassThrough(),
                ended: false,
                end(code: number | null, signal: string | null = null) {
                    if (child.ended) return;
                    child.ended = true;
                    child.emit("close", code, signal);
                },
                kill(signal = "SIGTERM") {
                    if (!stubborn || signal === "SIGKILL")
                        queueMicrotask(() => child.end(null, signal));
                    return true;
                },
            });
            if (name === "build") {
                temp = dirname(args[args.indexOf("--outDir") + 1]!);
                expect(options.env.VITE_SHALLOT_SERVER).toBe("/");
            }
            if (name === "tunnel") {
                expect(args.at(-1)).toBe(origin!.url);
                expect(options.env).toEqual({});
            }
            children.push(child);
            order.push(name);
            return child;
        }) as unknown as typeof childProcess.spawn),
        spyOn(origins, "shareOrigin").mockImplementation(async (site, port) => {
            expect(port).toBe(4321);
            origin = await real(site, port);
            const { allow } = origin;
            origin.allow = (url) => {
                order.push("allow");
                return allow(url);
            };
            return origin;
        }),
        spyOn(AbortSignal, "timeout").mockImplementation(() => {
            const deadline = new AbortController();
            deadlines.push(deadline);
            return deadline.signal;
        }),
        // Only the wait before a child is killed outright.
        spyOn(globalThis, "setTimeout").mockImplementation(((done: () => void) => {
            setImmediate(done);
        }) as unknown as typeof setTimeout),
        spyOn(console, "log").mockImplementation((text) => {
            order.push("print");
            shown.push(String(text));
        }),
        spyOn(console, "error").mockImplementation((text) => {
            shown.push(String(text));
        }),
    ];
    const child = (name: string) => children.find((each) => each.name === name && !each.ended);
    try {
        const shared = shareProject(root, (_dir, signal) => {
            downloading = Promise.withResolvers();
            signal.addEventListener("abort", () => downloading!.reject(signal.reason));
            return downloading.promise;
        }).then(
            () => "stopped",
            (error: Error) => error.message,
        );
        const steps: Record<(typeof STEPS)[number], () => void> = {
            "build ends"() {
                mkdirSync(join(temp, "site"), { recursive: true });
                writeFileSync(join(temp, "site/index.html"), "page");
                child("build")!.end(0);
            },
            port: () =>
                void child("game")!.stdout.write("hello\nRooms server listening on port 4321\n"),
            download: () => downloading!.resolve("cloudflared"),
            address: () =>
                void child("tunnel")!.stderr.write(
                    `2026-12-25T00:00:00Z INF Requesting\n2026-12-25T00:00:00Z ERR trouble\n2026-12-25T00:00:00Z INF |  https://${HOST}  |\n`,
                ),
            registered: () =>
                void child("tunnel")!.stderr.write(
                    "2026-12-25T00:00:00Z INF Registered tunnel connection\n",
                ),
        };
        const turn = async () => {
            for (let i = 0; i < 6; i++) await settle();
        };
        await turn();
        for (const step of STEPS.slice(0, reached)) {
            steps[step]();
            await turn();
        }
        let expected = "stopped";
        const needs = { "build fails": "build", "game exits": "game", "tunnel exits": "tunnel" }[
            cut as string
        ];
        if (needs && child(needs)) {
            child(needs)!.end(7);
            expected = {
                build: "vite build exited with status 7",
                game: "Game server exited (7)",
                tunnel: "cloudflared exited (7)",
            }[needs]!;
        } else if (cut === "download fails" && reached === 2) {
            downloading!.reject(new Error("offline"));
            expected = "offline";
        } else if (cut === "startup runs out" && [1, 3, 4].includes(reached)) {
            deadlines.at(-1)!.abort();
            expected =
                reached === 1
                    ? "Game server did not print its listening port"
                    : "cloudflared did not connect and print a Quick Tunnel URL";
        } else {
            process.emit(pick(SIGNALS));
            if (cut === "two signals") process.emit("SIGINT");
        }
        ran[`${expected} after ${reached}`] = (ran[`${expected} after ${reached}`] ?? 0) + 1;
        expect(await shared).toBe(expected);

        for (const each of children) expect(each.ended, each.name).toBe(true);
        expect(order.filter((step) => step !== "print")).toEqual(
            ["build", "game", "tunnel", "allow"].slice(0, [1, 2, 2, 3, 3, 4][reached]),
        );
        expect(existsSync(temp)).toBe(false);
        expect(listeners()).toEqual(before);
        // The link shows only once the origin answers for it.
        expect(shown.includes(`https://${HOST}/`)).toBe(reached === STEPS.length);
        if (reached === STEPS.length)
            expect(order.indexOf("allow")).toBeLessThan(order.indexOf("print"));
        if (reached > 1) expect(shown).toContain("hello");
        if (reached > 3) expect(shown).toContain("2026-12-25T00:00:00Z ERR trouble");
        expect(shown.join("\n")).not.toContain("INF");
    } finally {
        for (const mock of mocks) mock.mockRestore();
    }
    if (origin) await expect(fetch(origin.url)).rejects.toThrow();
}

test("a share cut short anywhere ends every process it started, closes its origin and names the cause", async () => {
    const ran: Record<string, number> = {};
    for (let seed = 1; seed <= Number(process.env.SEEDS ?? 40); seed++)
        await play(seededRandom(seed), ran).catch((error: Error) => {
            throw new Error(`seed: ${seed}\n${error.stack}`);
        });
    if (process.env.SEEDS) console.info(ran);
    for (let reached = 0; reached <= STEPS.length; reached++)
        expect(ran[`stopped after ${reached}`], String(reached)).toBeGreaterThan(0);
    expect(Object.keys(ran).length).toBeGreaterThan(12);
});

test("share refuses a project without a server or a page", async () => {
    await expect(shareProject(root)).rejects.toThrow("share needs a multiplayer server.ts");
    writeFileSync(join(root, "server.ts"), "");
    const mocks = [
        spyOn(project, "resolveViteCli").mockReturnValue("vite.js"),
        spyOn(project, "buildWeb").mockResolvedValue(undefined),
    ];
    try {
        await expect(shareProject(root)).rejects.toThrow("index.html at its root");
    } finally {
        for (const mock of mocks) mock.mockRestore();
    }
});
