import { type SpawnOptions, spawn } from "node:child_process";
import { existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createInterface } from "node:readline";
import { buildWeb, resolveViteCli, viteCliArgs } from "../project";
import { downloadCloudflared } from "./cloudflared";
import { shareOrigin } from "./share-origin";

const signals = ["SIGINT", "SIGTERM", "SIGHUP"] as const;
const portLine =
    /^(?:Shallot server listening on port |Multiplayer server: ws:\/\/localhost:|Rooms server listening on port )(\d+)\b/;
const tunnelLine = /\|\s+(https:\/\/[a-z0-9-]+\.trycloudflare\.com)\s+\|/;

type ChildOptions = Pick<SpawnOptions, "cwd" | "env">;

export async function shareProject(
    root: string,
    download = downloadCloudflared,
    startupMs = 30_000,
) {
    if (!existsSync(join(root, "server.ts")))
        throw new Error("share needs a multiplayer server.ts in the project root");
    root = realpathSync.native(root);
    const vite = resolveViteCli(root);
    const temp = mkdtempSync(join(tmpdir(), "shallot-share-"));
    const stop = new AbortController();
    const interrupt = () => stop.abort(interrupt);
    for (const signal of signals) process.on(signal, interrupt);
    const stopped = new Promise<never>((_, reject) =>
        stop.signal.addEventListener("abort", () => reject(stop.signal.reason), { once: true }),
    );
    const cleanup: (() => Promise<unknown>)[] = [];
    function start(command: string, args: string[], options: ChildOptions, onLine = console.error) {
        stop.signal.throwIfAborted();
        const child = spawn(command, args, {
            ...options,
            stdio: ["ignore", "pipe", "pipe"],
            windowsHide: true,
        });
        for (const input of [child.stdout, child.stderr])
            createInterface({ input }).on("line", onLine);
        const done = new Promise<string>((resolve) => {
            child.once("error", (error) => resolve(error.message));
            child.once("close", (code, signal) => resolve(signal ?? String(code)));
        });
        cleanup.push(async () => {
            child.kill();
            const force = setTimeout(() => child.kill("SIGKILL"), 1500);
            await done;
            clearTimeout(force);
        });
        return done;
    }
    function watch(name: string, done: Promise<string>) {
        void done.then((status) => stop.abort(new Error(`${name} exited (${status})`)));
    }
    function ready<T>(value: Promise<T>, error: string) {
        const deadline = AbortSignal.timeout(startupMs);
        const timeout = new Promise<never>((_, reject) =>
            deadline.addEventListener("abort", () => reject(new Error(error)), { once: true }),
        );
        return Promise.race([value, stopped, timeout]);
    }
    try {
        const site = join(temp, "site");
        const env = { ...process.env, VITE_SHALLOT_SERVER: "/" };
        await buildWeb(
            root,
            { outDir: site, sourcemap: false, env },
            ["--base", "/"],
            async (cwd, command, args) => {
                const build = start(process.execPath, [vite, ...viteCliArgs(command, args)], {
                    cwd,
                    env,
                });
                const status = await Promise.race([build, stopped]);
                return status === "0" ? 0 : Number(status) || 1;
            },
        );
        if (!existsSync(join(site, "index.html")))
            throw new Error("share needs a Vite build with index.html at its root");

        const port = Promise.withResolvers<number>();
        const bun = process.versions.bun ? process.execPath : "bun";
        const gameArgs = ["--bun", "server.ts", "--host", "127.0.0.1", "--port", "0"];
        watch(
            "Game server",
            start(bun, gameArgs, { cwd: root, env: { ...process.env, PORT: "0" } }, (line) => {
                const value = Number(portLine.exec(line)?.[1]);
                if (value > 0 && value <= 65535) port.resolve(value);
                else console.error(line);
            }),
        );
        const origin = await shareOrigin(
            site,
            await ready(port.promise, "Game server did not print its listening port"),
        );
        cleanup.push(origin.close);
        const binary = await download(
            temp,
            AbortSignal.any([stop.signal, AbortSignal.timeout(120_000)]),
        );
        const config = join(temp, "config.yml");
        writeFileSync(config, "{}\n");
        const link = Promise.withResolvers<URL>();
        let url: URL | undefined;
        const tunnelArgs = ["tunnel", "--config", config, "--no-autoupdate", "--url", origin.url];
        watch(
            "cloudflared",
            start(binary, tunnelArgs, { cwd: temp, env: {} }, (line) => {
                const found = tunnelLine.exec(line)?.[1];
                if (found) url = new URL(found);
                else if (url && line.includes("Registered tunnel connection")) link.resolve(url);
                // Its routine log runs to dozens of lines and would bury the link.
                else if (!/^\S+Z INF /.test(line)) console.error(line);
            }),
        );
        const publicUrl = await ready(
            link.promise,
            "cloudflared did not connect and print a Quick Tunnel URL",
        );
        origin.allow(publicUrl);
        console.log(publicUrl.href);
        console.log(
            "Anyone with the link can reach the built game and its server while this command runs.",
        );
        await stopped;
    } catch (error) {
        if (stop.signal.reason !== interrupt) throw stop.signal.reason ?? error;
    } finally {
        await Promise.allSettled(cleanup.map((close) => close()));
        for (const signal of signals) process.off(signal, interrupt);
        rmSync(temp, { recursive: true, force: true });
    }
}
