import { expect, setDefaultTimeout, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { bunChild } from "../../scripts/bun-child";
import { removeTestDirectory } from "../../scripts/test-directory";
import { parseCliArgs } from "./index";

setDefaultTimeout(TIMEOUT.node);
const root = resolve(import.meta.dir, "../..");
const host = "game-fixture.trycloudflare.com";
const link = `https://${host}/`;
const warning =
    "Anyone with the link can reach the built game and its server while this command runs.";

function project() {
    const scratch = join(root, "node_modules", ".cache");
    mkdirSync(scratch, { recursive: true });
    return mkdtempSync(join(scratch, "share-test-"));
}

test("sharing is a separate verb and refuses other options", () => {
    expect(parseCliArgs(["share", "my-game"])).toEqual({ kind: "share", dir: "my-game" });
    expect(parseCliArgs(["dev"])).toMatchObject({ kind: "run" });
    expect(() => parseCliArgs(["share", "--target", "mac"])).toThrow("without other options");
});

test("only share fetches cloudflared and a corrupt pinned release is refused", () => {
    const dir = project();
    try {
        writeFileSync(join(dir, "index.html"), "<title>Game</title>");
        writeFileSync(
            join(dir, "server.ts"),
            `
            const server = Bun.serve({hostname:'127.0.0.1',port:0,fetch:()=>new Response('game')});
            console.log('Shallot server listening on port '+server.port);
        `,
        );
        writeFileSync(
            join(dir, "mock-fetch.ts"),
            `globalThis.fetch = async (url) => {
            console.error("fetch " + url); return new Response("not cloudflared");
        };`,
        );
        const args = ["--preload", join(dir, "mock-fetch.ts"), join(root, "bin/shallot.ts")];
        const local = Bun.spawnSync({ ...bunChild([...args, "dev"]), cwd: dir });
        expect(local.stderr.toString()).not.toContain("fetch https://");
        const result = Bun.spawnSync({ ...bunChild([...args, "share"]), cwd: dir });
        expect(result.exitCode).toBe(1);
        const stderr = result.stderr.toString();
        expect(stderr).toMatch(
            /fetch https:\/\/github\.com\/cloudflare\/cloudflared\/releases\/download\/2026\.12\.2\/cloudflared-/,
        );
        expect(stderr).toContain("cloudflared checksum mismatch; refusing to run it");
    } finally {
        removeTestDirectory(dir);
    }
});

function openSocket(url: string, headers: Record<string, string>) {
    const BunWebSocket = WebSocket as unknown as new (
        url: string,
        options: Bun.WebSocketOptions,
    ) => WebSocket;
    const socket = new BunWebSocket(url, { headers });
    const opened = new Promise<boolean>((resolve) => {
        socket.addEventListener("open", () => resolve(true), { once: true });
        socket.addEventListener("error", () => resolve(false), { once: true });
    });
    const message = new Promise<string>((resolve) =>
        socket.addEventListener("message", (event) => resolve(String(event.data)), { once: true }),
    );
    return { socket, opened, message };
}

const cases = [
    ["tunnel dies", "running", "cloudflared exited (7)"],
    ["game dies", "running", "Game server exited (8)"],
    ["no-port", "game", "Game server did not print"],
    ["game-start-exit", "game", "Game server exited (8)"],
    ["tunnel-start-exit", "tunnel", "cloudflared exited (7)"],
    ...(process.platform === "win32"
        ? []
        : [
              ["SIGINT", "running", ""],
              ["SIGTERM", "running", ""],
              ["terminal closes", "running", ""],
              ["build-start", "build", ""],
              ["game-start", "game", ""],
              ["download-start", "download", ""],
              ["tunnel-start", "tunnel", ""],
          ]),
];

for (const [mode, stage, failure] of cases) {
    test(`share releases its processes and origin: ${mode}`, async () => {
        const dir = project();
        writeFileSync(join(dir, "index.html"), '<script type="module" src="/game.ts"></script>');
        writeFileSync(
            join(dir, "game.ts"),
            "document.title = import.meta.env.VITE_SHALLOT_SERVER;",
        );
        writeFileSync(
            join(dir, "vite.config.ts"),
            `export default {
            base: '/custom-base/', server: { proxy: { '/rooms': 'http://not-used.invalid' } },
            plugins: [{name:'test-build', async configResolved(config) {
                console.error('Build fixture ' + JSON.stringify({pid:process.pid, dir:config.build.outDir}));
                if(process.env.SHARE_CASE==='build-start') await new Promise(()=>setInterval(()=>{},1000));
            }}],
        };`,
        );
        writeFileSync(
            join(dir, "server.ts"),
            `
            import {existsSync} from 'node:fs';
            let seats = 0;
            const server = Bun.serve({hostname:'127.0.0.1',port:Number(process.env.PORT),
                fetch(req, server) {
                    if(new URL(req.url).pathname==='/rooms') return Response.json(req.method === 'GET' ? 'room list' : 'room reservation', {headers:{'x-fixture-rooms':'1'}});
                    if(server.upgrade(req)) return;
                    return new Response(null,{status:426});
                }, websocket:{open(ws){ws.send(String(++seats));},message(){}}});
            console.log('Game fixture '+JSON.stringify({pid:process.pid,port:server.port}));
            if(!['no-port','game-start','game-start-exit'].includes(process.env.SHARE_CASE)) console.log('Shallot server listening on port '+server.port);
            setInterval(()=>{if(existsSync('stop-game')) process.exit(8);},25);
        `,
        );
        let downloading = false;
        const stalled =
            mode === "download-start"
                ? Bun.serve({
                      hostname: "127.0.0.1",
                      port: 0,
                      fetch() {
                          downloading = true;
                          return new Promise<Response>(() => {});
                      },
                  })
                : undefined;
        const args = [
            join(import.meta.dir, "fixtures/share-run.ts"),
            dir,
            mode!,
            ...(stalled ? [stalled.url.href] : []),
        ];
        const terminal = mode === "terminal closes";
        const run = Bun.spawn({
            ...(terminal
                ? {
                      cmd: [
                          "python3",
                          join(import.meta.dir, "fixtures/share-pty.py"),
                          process.execPath,
                          ...args,
                      ],
                  }
                : bunChild(args)),
            env: { ...process.env, SHARE_CASE: mode },
            stdin: "pipe",
            stdout: "pipe",
            stderr: "pipe",
        });
        let stdout = "";
        let stderr = "";
        async function read(stream: ReadableStream<Uint8Array>, log: (text: string) => void) {
            const decoder = new TextDecoder();
            for await (const bytes of stream) log(decoder.decode(bytes, { stream: true }));
            log(decoder.decode());
        }
        const output = Promise.all([
            read(run.stdout, (s) => {
                stdout += s;
            }),
            read(run.stderr, (s) => {
                stderr += s;
            }),
        ]);
        const sockets: WebSocket[] = [];
        const fixture = <T>(name: string) => {
            const match = new RegExp(`${name} ({[^\\r\\n]+})\\r?\\n`).exec(stdout + stderr);
            return match ? (JSON.parse(match[1]!) as T) : undefined;
        };
        const build = () => fixture<{ pid: number; dir: string }>("Build fixture");
        const game = () => fixture<{ pid: number; port: number }>("Game fixture");
        const tunnel = () => fixture<{ pid: number; origin: string; exitFile: string }>("Stand-in");
        try {
            const reached = () =>
                stage === "running"
                    ? stdout.includes(warning)
                    : stage === "build"
                      ? build()
                      : stage === "game"
                        ? game()
                        : stage === "tunnel"
                          ? tunnel()
                          : downloading;
            const deadline = Date.now() + 10000;
            while (!reached()) {
                if (run.exitCode !== null || Date.now() > deadline)
                    throw new Error(`Did not reach ${stage}: ${stdout}${stderr}`);
                await Bun.sleep(15);
            }
            if (mode === "tunnel dies") {
                const { origin, exitFile } = tunnel()!;
                const headers = { Host: host, Origin: `https://${host}` };
                const page = await fetch(origin, { headers });
                expect(page.headers.get("cross-origin-opener-policy")).toBe("same-origin");
                expect(page.headers.get("cross-origin-embedder-policy")).toBe("require-corp");
                const html = await page.text();
                const asset = /src="(\/assets\/[^"]+\.js)"/.exec(html)?.[1];
                expect(asset).toBeDefined();
                const bundle = await fetch(origin + asset, { headers });
                expect(bundle.headers.get("content-type")).toContain("javascript");
                const compiled = await bundle.text();
                expect(compiled).toMatch(/document\.title=["'`]\/["'`]/);
                writeFileSync(join(dir, "game.ts"), 'document.title = "edited";');
                expect(await (await fetch(origin + asset, { headers })).text()).toBe(compiled);
                expect(
                    (await fetch(origin, { headers: { Host: "other.trycloudflare.com" } })).status,
                ).toBe(403);
                for (const path of ["/game.ts", "/server.ts", "/@vite/client", `${asset}.map`])
                    expect((await fetch(origin + path, { headers })).status).toBe(404);
                const rooms = await fetch(`${origin}/rooms`, { method: "POST", headers });
                expect(await rooms.json()).toBe("room reservation");
                const list = await fetch(`${origin}/rooms`, { headers });
                expect(await list.json()).toBe("room list");
                expect(list.headers.get("x-fixture-rooms")).toBe("1");
                const ws = `${origin.replace("http:", "ws:")}/?room=demo`;
                for (const [requestHeaders, seat] of [
                    [headers, "1"],
                    [{ Origin: origin }, "2"],
                ] as const) {
                    const client = openSocket(ws, requestHeaders);
                    sockets.push(client.socket);
                    expect(await client.opened).toBe(true);
                    expect(await client.message).toBe(seat);
                }
                for (const bad of [
                    { Host: host },
                    { ...headers, Origin: "https://wrong.invalid" },
                    { ...headers, Origin: origin },
                    { ...headers, Host: "wrong.invalid" },
                ]) {
                    const client = openSocket(ws, bad);
                    sockets.push(client.socket);
                    expect(await client.opened).toBe(false);
                }
                writeFileSync(exitFile, "");
            } else if (mode === "game dies" || mode === "game-start-exit")
                writeFileSync(join(dir, "stop-game"), "");
            else if (mode === "tunnel-start-exit") writeFileSync(tunnel()!.exitFile, "");
            else if (terminal) run.stdin.end();
            else if (mode !== "no-port") run.kill(mode === "SIGINT" ? "SIGINT" : "SIGTERM");
            expect(await run.exited).toBe(failure ? 1 : 0);
            await output;
            if (failure) expect(stderr).toContain(failure);
            if (stage === "running") {
                expect(stdout).toContain(link);
                expect(stdout).toContain(warning);
                expect(stdout + stderr).not.toContain("Requesting new quick Tunnel");
                expect(stdout + stderr).toContain("Stand-in connection problem");
            } else expect(stdout).not.toContain(link);
            for (const child of [build(), game(), tunnel()])
                if (child) expect(() => process.kill(child.pid, 0)).toThrow();
            if (build()) expect(existsSync(dirname(build()!.dir))).toBe(false);
            if (game()) await expect(fetch(`http://127.0.0.1:${game()!.port}`)).rejects.toThrow();
            if (tunnel()) await expect(fetch(tunnel()!.origin)).rejects.toThrow();
        } finally {
            for (const socket of sockets) socket.close();
            if (terminal) run.stdin.end();
            else run.kill("SIGTERM");
            await run.exited;
            await output;
            stalled?.stop(true);
            removeTestDirectory(dir);
        }
    });
}
