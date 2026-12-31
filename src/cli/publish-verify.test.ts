import { afterAll, expect, spyOn, test } from "bun:test";
import { EventEmitter } from "node:events";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import type { APIRequestContext, Browser } from "playwright";
import { seededRandom } from "../extras/multiplayer/link";
import { CROSS_ORIGIN_ISOLATION } from "../project";
import { ITCH_HOST, ITCH_HTML_SCRIPT } from "./publish-itch";
import { type PublishHost, verifyPublishedGame } from "./publish-verify";

const SEEDS = Number(process.env.SEEDS ?? 0);
const directory = mkdtempSync(join(tmpdir(), "shallot-verify-"));
afterAll(() => rmSync(directory, { recursive: true, force: true }));
const FILES = {
    "index.html": "text/html; charset=utf-8",
    "game.js": "text/javascript",
    "style.css": "text/css",
    "data/a b.wasm": "application/wasm",
};
mkdirSync(join(directory, "data"));
for (const path of Object.keys(FILES)) writeFileSync(join(directory, path), `built ${path}`);
writeFileSync(join(directory, "_headers"), "");
const URL_BASE = "https://game.example/html/7/";

type APIRequestOptions = Parameters<APIRequestContext["get"]>[1];

/** How a host answers one request; what is left out is as a good host answers. */
interface Answer {
    status?: number;
    body?: string;
    type?: string;
    headers?: Record<string, string>;
    /** Milliseconds until it answers. */
    takes?: number;
    /** The connection fails instead. */
    drops?: boolean;
}

/** What the page does, in order. */
type PageEvent =
    | { kind: "startup"; detail: Record<string, unknown> }
    | { kind: "frame"; url: string }
    | { kind: "console"; type: string; text: string; url: string }
    | { kind: "pageerror"; text: string }
    | { kind: "crash" }
    | { kind: "close" }
    | { kind: "disconnected" };

const APP: PageEvent = { kind: "startup", detail: { kind: "app" } };

/** A browser whose requests and page follow a script, on a clock only its waits and answers move. */
function scripted({
    answers = {},
    missing = 404,
    events = [APP],
    onLoad = 0,
    isolated = true,
}: {
    answers?: Record<string, Answer[]>;
    missing?: number;
    events?: PageEvent[];
    /** How many of the events come before the page has loaded. */
    onLoad?: number;
    isolated?: boolean;
}) {
    const clock = { now: 0 };
    const requests: { path: string; url: string; at: number; limit: number }[] = [];
    const waits: number[] = [];
    const browser = new EventEmitter();
    const page = new EventEmitter();
    const context = new EventEmitter();
    const window = new EventTarget() as EventTarget & Record<string, unknown>;
    const pending = [...events];
    let closed = false;
    const loaded: string[] = [];
    async function advance(): Promise<void> {
        const event = pending.shift()!;
        if (event.kind === "startup")
            window.dispatchEvent(new CustomEvent("shallot:startup", { detail: event.detail }));
        else if (event.kind === "frame") {
            const socket = Object.assign(new EventEmitter(), { url: () => event.url });
            page.emit("websocket", socket);
            socket.emit("framereceived");
        } else if (event.kind === "console")
            page.emit("console", {
                type: () => event.type,
                text: () => event.text,
                location: () => ({ url: event.url, lineNumber: 4, columnNumber: 6 }),
            });
        else if (event.kind === "pageerror") page.emit("pageerror", new Error(event.text));
        else (event.kind === "disconnected" ? browser : page).emit(event.kind);
        // A failure seen here settles before the page moves on.
        for (let i = 0; i < 10; i++) await undefined;
    }
    Object.assign(page, {
        addInitScript: async (script: (arg: unknown) => void, arg: unknown) => script(arg),
        async goto(url: string) {
            loaded.push(url);
            for (let i = 0; i < onLoad && pending.length; i++) await advance();
        },
        evaluate: async (script: () => unknown) => script(),
        async waitForFunction(script: () => unknown) {
            while (!script()) {
                if (closed) return new Promise(() => {});
                if (!pending.length)
                    throw Object.assign(new Error("waited"), { name: "TimeoutError" });
                await advance();
            }
        },
    });
    Object.assign(context, {
        request: {
            async get(url: string, options?: APIRequestOptions) {
                const limit = options?.timeout;
                const path = decodeURIComponent(url.slice(URL_BASE.length).split("?")[0]!);
                const absent = path.startsWith("__shallot_missing_");
                const answer: Answer = absent
                    ? { status: missing }
                    : (answers[path]?.shift() ?? {});
                if (!absent) requests.push({ path, url, at: clock.now, limit: limit! });
                clock.now += answer.takes ?? 0;
                if (answer.drops || (limit && (answer.takes ?? 0) > limit))
                    throw new Error("connection failed");
                return {
                    status: () => answer.status ?? 200,
                    headers: () => ({
                        "content-type": answer.type ?? FILES[path as keyof typeof FILES],
                        ...Object.fromEntries(
                            Object.entries(answer.headers ?? CROSS_ORIGIN_ISOLATION).map(
                                ([name, value]) => [name.toLowerCase(), value],
                            ),
                        ),
                    }),
                    body: async () => Buffer.from(answer.body ?? `built ${path}`),
                    dispose: async () => {},
                };
            },
        },
        newPage: async () => page,
        async close() {
            closed = true;
            context.emit("close");
            page.emit("close");
        },
    });
    Object.assign(browser, { newContext: async () => context });
    return {
        requests,
        waits,
        clock,
        loaded,
        listeners: () => browser.listenerCount("disconnected"),
        async verify({
            url = URL_BASE,
            files = Object.keys(FILES),
            host,
            wait,
            server,
        }: {
            url?: string;
            files?: string[];
            host?: PublishHost;
            wait?: number;
            server?: string;
        } = {}) {
            const globals = globalThis as unknown as Record<string, unknown>;
            const had = { window: globals.window, isolated: globals.crossOriginIsolated };
            globals.window = window;
            globals.crossOriginIsolated = isolated;
            const mocks = [
                spyOn(performance, "now").mockImplementation(() => clock.now),
                spyOn(globalThis, "setTimeout").mockImplementation(((
                    done: () => void,
                    ms: number,
                ) => {
                    waits.push(ms);
                    clock.now += ms;
                    queueMicrotask(done);
                }) as unknown as typeof setTimeout),
                spyOn(process.stderr, "write").mockImplementation(() => true),
            ];
            try {
                return await verifyPublishedGame(
                    browser as unknown as Browser,
                    url,
                    directory,
                    files.map((path) => ({ path, size: 1 })),
                    undefined,
                    host,
                    wait,
                    server,
                ).catch((error: Error) => error.message);
            } finally {
                for (const mock of mocks) mock.mockRestore();
                globals.window = had.window;
                globals.crossOriginIsolated = had.isolated;
                if (had.window === undefined) delete globals.window;
                if (had.isolated === undefined) delete globals.crossOriginIsolated;
            }
        },
    };
}

function seeds(count: number, play: (random: () => number) => Promise<void>) {
    return async () => {
        for (let seed = 1; seed <= (SEEDS || count); seed++)
            await play(seededRandom(seed)).catch((error: Error) => {
                throw new Error(`seed: ${seed}\n${error.stack}`);
            });
    };
}

test("each file is requested beside the document, encoded and with its query, before the page opens", async () => {
    for (const url of [
        URL_BASE,
        `${URL_BASE}index.html`,
        `${URL_BASE}?v=3`,
        `${URL_BASE}index.html?v=3`,
    ]) {
        const run = scripted({});
        expect(
            await run.verify({ url, files: ["_headers", "_redirects", "data/a b.wasm"] }),
        ).toEqual({
            hardware: false,
            adapter: "No GPU required",
        });
        expect(run.requests.map((request) => request.url)).toEqual([
            `${URL_BASE}data/a%20b.wasm${new URL(url).search}`,
        ]);
        expect(run.loaded).toEqual([url]);
        expect(run.listeners()).toBe(0);
    }
});

test("a file with the wrong type or headers fails at once, by what its host promises", async () => {
    const coep = { "Cross-Origin-Embedder-Policy": "require-corp" };
    for (const [files, answer, host, failure] of [
        [
            "game.js",
            { type: "text/html" },
            undefined,
            "game.js: expected application/javascript, got text/html",
        ],
        ["game.js", { type: "application/javascript" }, undefined, undefined],
        ["style.css", { type: "" }, undefined, "style.css: expected text/css, got "],
        [
            "game.js",
            { headers: coep },
            undefined,
            "game.js: missing Cross-Origin-Opener-Policy: same-origin",
        ],
        ["game.js", { headers: coep }, ITCH_HOST, undefined],
        [
            "index.html",
            { headers: coep },
            ITCH_HOST,
            "index.html: missing Cross-Origin-Opener-Policy",
        ],
        ["index.html", { body: `built index.html${ITCH_HTML_SCRIPT}` }, ITCH_HOST, undefined],
        ["index.html", { status: 403 }, undefined, "index.html: expected 200, got 403"],
    ] as const) {
        const run = scripted({ answers: { [files]: [answer] } });
        const result = await run.verify({ files: [files], host });
        if (failure) expect(result).toStartWith(failure);
        else expect(result).toMatchObject({ adapter: "No GPU required" });
        expect(run.requests).toHaveLength(1);
    }
});

test("a missing path that answers, or a page that is not isolated, fails", async () => {
    expect(await scripted({ missing: 200 }).verify()).toBe("A missing path answered 200, not 404.");
    expect(await scripted({ isolated: false }).verify()).toBe(
        "The published page is not cross-origin isolated.",
    );
});

test(
    "files not yet served are retried until one deadline over them all, and a first request gets a load's bound",
    seeds(50, async (random) => {
        const pick = <T>(from: readonly T[]) => from[Math.floor(random() * from.length)]!;
        const wait = pick([2000, 10_000, 60_000]);
        const files = Object.keys(FILES);
        const scripts = files.map((path) => {
            const script = Array.from(
                { length: pick([0, 0, 1, 3, 8]) },
                (): Answer => ({
                    ...pick<Answer>([
                        { status: 404 },
                        { status: 503 },
                        { status: 599 },
                        { body: "old" },
                    ]),
                    takes: pick([0, 10, 900]),
                }),
            );
            if (random() < 0.05) script.push(pick([{ status: 410 }, { drops: true }]));
            else script.push({ takes: pick([0, 10, 3000]) });
            return [path, script] as const;
        });
        const run = scripted({
            answers: Object.fromEntries(scripts.map(([path, script]) => [path, [...script]])),
        });
        const result = await run.verify({ files, wait });

        for (const [i, { path, at, limit }] of run.requests.entries())
            if (run.requests[i - 1]?.path === path) {
                expect(at).toBeLessThan(wait);
                expect(limit).toBe(wait - at);
            } else expect(limit).toBe(TIMEOUT.startup);
        const last = run.requests.at(-1)!;
        const asked = run.requests.filter(({ path }) => path === last.path).length;
        const script = scripts.find(([path]) => path === last.path)![1];
        const answered = script[asked - 1]!;
        if (typeof result !== "string") {
            expect(run.requests).toHaveLength(
                scripts.reduce((sum, [, { length }]) => sum + length, 0),
            );
            return;
        }
        const said = ({ status }: Answer) =>
            status
                ? `${last.path}: expected 200, got ${status}`
                : `${last.path}: the deployed bytes still differ from this build`;
        const exhausted = `Availability wait of ${wait} ms exhausted; `;
        if (answered.drops || answered.takes! > last.limit) {
            // A request cut short by the deadline says what the one before it answered.
            if (asked > 1 && run.clock.now >= wait)
                expect(result).toBe(exhausted + said(script[asked - 2]!));
            else expect(result).toBe("connection failed");
        } else if (answered.status === 410) expect(result).toBe(said(answered));
        else {
            expect(run.clock.now).toBeGreaterThanOrEqual(wait);
            expect(result).toBe(exhausted + said(answered));
        }
    }),
);

test("retries back off from a quarter second to five", async () => {
    const run = scripted({
        answers: { "game.js": Array.from({ length: 7 }, () => ({ status: 404 })) },
    });
    expect(await run.verify({ files: ["game.js"] })).toMatchObject({ hardware: false });
    expect(run.waits).toEqual([250, 500, 1000, 2000, 4000, 5000, 5000]);
});

const SERVER = "wss://game.fly.dev/";
const state = (tick: unknown, endpoint = SERVER): PageEvent => ({
    kind: "startup",
    detail: { kind: "server-state", endpoint, tick },
});

test(
    "the verdict follows what the page announced, in whatever order it did",
    seeds(100, async (random) => {
        const pick = <T>(from: readonly T[]) => from[Math.floor(random() * from.length)]!;
        const startup = (detail: Record<string, unknown>): PageEvent => ({
            kind: "startup",
            detail,
        });
        const adapter = { identity: "Metal", class: pick(["real", "software"]) };
        const foreign = "https://host.example/beacon";
        const events = Array.from({ length: 12 }, () =>
            pick<PageEvent>([
                ...[startup({ kind: "app", adapter }), startup({ kind: "app" })],
                ...[startup({ kind: "physics", threads: 4, artifact: "shared" })],
                ...(random() < 0.15
                    ? [startup({ kind: "physics", threads: 1, artifact: "single" })]
                    : []),
                startup({ kind: "physics-step", threads: 4 }),
                ...[
                    state(pick([3, 10])),
                    state(pick([40, 63, 69])),
                    state(pick([70, 90])),
                    state(500),
                ],
                ...[state(900, "wss://other.example/"), state(0.5), state(-80)],
                ...[SERVER, SERVER, "wss://other.example/"].map(
                    (url): PageEvent => ({ kind: "frame", url }),
                ),
                { kind: "console", type: "warning", text: "slow", url: "" },
                { kind: "console", type: "error", text: "beacon", url: foreign },
            ]),
        );
        if (random() < 0.4)
            events[Math.floor(random() * 6)] = pick<PageEvent>([
                { kind: "console", type: "error", text: "broke", url: "https://a/b.js" },
                { kind: "console", type: "error", text: "broke", url: "" },
                { kind: "pageerror", text: "threw" },
                { kind: "crash" },
                { kind: "close" },
                { kind: "disconnected" },
            ]);
        const server = random() < 0.5 ? SERVER : undefined;
        const onLoad = Math.floor(random() * 6);

        // The contract, read event by event.
        const seen: Record<string, unknown> = {};
        let first: number | undefined;
        let tick: number | undefined;
        let frame = false;
        let fault: string | undefined;
        let next = 0;
        const take = () => {
            const event = events[next++]!;
            if (event.kind === "frame") frame ||= event.url === SERVER;
            else if (event.kind === "console") {
                if (event.type === "error" && event.url !== foreign)
                    fault = event.url ? "https://a/b.js:5:7: broke" : "\nbroke";
            } else if (event.kind === "pageerror") fault = "threw";
            else if (event.kind === "crash") fault = "The published page crashed.";
            else if (event.kind === "close") fault = "The published page closed";
            else if (event.kind === "disconnected") fault = "Chromium disconnected";
            else {
                const { detail } = event;
                if (detail.kind === "app") {
                    const found = detail.adapter as typeof adapter | undefined;
                    seen.adapter = found?.identity ?? "No GPU required";
                    seen.hardware = found?.class === "real";
                } else if (detail.kind === "server-state") {
                    const at = detail.tick as number;
                    if (detail.endpoint !== SERVER || !Number.isInteger(at) || at < 0) return;
                    first ??= at;
                    tick = at;
                } else {
                    seen.threads = detail.threads;
                    if (detail.kind === "physics") seen.artifact = detail.artifact;
                    else seen.physicsStepped = true;
                }
            }
        };
        const until = (done: () => boolean) => {
            while (!fault && !done() && next < events.length) take();
            return done();
        };
        while (!fault && next < onLoad) take();
        const started = until(() => seen.artifact === "single" || seen.adapter !== undefined);
        let expected: string | undefined = fault;
        if (!expected && !started) expected = "sent no shallot:startup app event within";
        if (!expected && seen.threads !== undefined && seen.artifact !== "shared")
            expected = `Physics initialized the ${seen.artifact ?? "unknown"} artifact`;
        if (!expected && server) {
            const advanced = until(() => first !== undefined && tick! >= first + 60);
            expected = fault;
            if (!expected && !frame) expected = `received no frames from ${SERVER}`;
            if (!expected && !advanced) expected = "did not advance confirmed server state";
        }

        const run = scripted({ events, onLoad });
        const host = {
            headers: () => CROSS_ORIGIN_ISOLATION,
            foreign: (url: string) => url === foreign,
        };
        const result = await run.verify({ files: [], host, server });
        if (expected) expect(result).toContain(expected);
        else expect(result).toEqual({ ...seen, hardware: !!seen.hardware } as never);
        expect(run.listeners()).toBe(0);
    }),
);
