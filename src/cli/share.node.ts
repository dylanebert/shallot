import { expect, setDefaultTimeout, test } from "bun:test";
import { existsSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { bunChild } from "../../scripts/bun-child";
import { removeTestDirectory } from "../../scripts/test-directory";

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
    ["tunnel dies", "cloudflared exited (7)"],
    // Windows ends a killed process outright and has no hangup, so neither reaches the command there.
    ...(process.platform === "win32" ? [] : [["SIGTERM"], ["terminal closes"]]),
];

for (const [mode, failure] of cases) {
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
            }}],
        };`,
        );
        writeFileSync(
            join(dir, "server.ts"),
            `
            let seats = 0;
            const server = Bun.serve({hostname:'127.0.0.1',port:Number(process.env.PORT),
                fetch(req, server) {
                    if(new URL(req.url).pathname==='/rooms') return Response.json(req.method === 'GET' ? 'room list' : 'room reservation', {headers:{'x-fixture-rooms':'1'}});
                    if(server.upgrade(req)) return;
                    return new Response(null,{status:426});
                }, websocket:{open(ws){ws.send(String(++seats));},message(){}}});
            console.log('Game fixture '+JSON.stringify({pid:process.pid,port:server.port}));
            console.log('Shallot server listening on port '+server.port);
        `,
        );
        const args = [join(import.meta.dir, "fixtures/share-run.ts"), dir];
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
            const deadline = Date.now() + 10000;
            while (!stdout.includes(warning)) {
                if (run.exitCode !== null || Date.now() > deadline)
                    throw new Error(`Did not share: ${stdout}${stderr}`);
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
            } else if (terminal) run.stdin.end();
            else run.kill("SIGTERM");
            expect(await run.exited).toBe(failure ? 1 : 0);
            await output;
            if (failure) expect(stderr).toContain(failure);
            expect(stdout).toContain(link);
            expect(stdout + stderr).not.toContain("Requesting new quick Tunnel");
            expect(stdout + stderr).toContain("Stand-in connection problem");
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
            removeTestDirectory(dir);
        }
    });
}
