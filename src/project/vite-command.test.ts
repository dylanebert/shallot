import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import { expectError } from "../../scripts/test-console";
import { buildWeb } from "./build";
import { resolveViteCli, runVite, startViteDev, viteUrlFromLines } from "./vite-command";

let root = "";
const mocks: { mockRestore(): void }[] = [];
beforeEach(() => {
    root = realpathSync(mkdtempSync(join(tmpdir(), "shallot-vite-command-")));
});
afterEach(() => {
    for (const mock of mocks.splice(0)) mock.mockRestore();
    rmSync(root, { recursive: true, force: true });
});

/** Installs a package named vite under `directory`, and returns where its `bin` would be. */
function installVite(directory: string, bin: unknown = { vite: "bin/vite.js" }): string {
    const vite = join(directory, "node_modules/vite");
    mkdirSync(vite, { recursive: true });
    writeFileSync(join(vite, "package.json"), JSON.stringify({ bin }));
    return join(vite, "bin/vite.js");
}

test("Vite's command is the nearest one installed at or above the project's real directory", () => {
    const game = join(root, "workspace/packages/game");
    mkdirSync(game, { recursive: true });
    const linked = join(root, "linked");
    symlinkSync(game, linked, process.platform === "win32" ? "junction" : "dir");
    expect(() => resolveViteCli(linked)).toThrow(
        new Error(
            `Cannot resolve Vite from ${game}. Add vite as a devDependency with \`bun add -d vite\`.`,
        ),
    );
    const hoisted = installVite(join(root, "workspace"));
    expect(resolveViteCli(linked)).toBe(hoisted);
    const own = installVite(game, "bin/vite.js");
    expect(resolveViteCli(linked)).toBe(own);
    installVite(game, { other: "x.js" });
    expect(() => resolveViteCli(linked)).toThrow(
        new Error(
            `Vite package at ${join(game, "node_modules/vite/package.json")} does not declare its CLI binary.`,
        ),
    );
});

test("a Vite command runs in the project with its arguments, output and environment, and returns its status", () => {
    const ran: unknown[][] = [];
    let result: object = { status: 0 };
    mocks.push(
        spyOn(childProcess, "spawnSync").mockImplementation(((...args: unknown[]) => {
            ran.push(args);
            return result;
        }) as never),
    );
    expectError(/^Cannot resolve Vite from /);
    expect(runVite(root, "build")).toBe(1);
    expect(ran).toEqual([]);
    const cli = installVite(root);
    const env = { ONLY: "this" };
    for (const [command, stdout, args, stdio] of [
        ["dev", "inherit", [], ["inherit", "inherit", "inherit"]],
        ["build", 2, ["build"], ["inherit", 2, "inherit"]],
        ["preview", "quiet", ["preview"], ["inherit", "pipe", "pipe"]],
    ] as const) {
        expect(runVite(root, command, ["--mode", "x"], stdout, env)).toBe(0);
        const [executable, got, options] = ran.pop()!;
        expect(executable).toBe(process.execPath);
        expect(got).toEqual([cli, ...args, "--mode", "x"]);
        const cwd = realpathSync.native(root);
        expect(options).toEqual({ cwd, env, stdio, maxBuffer: Number.POSITIVE_INFINITY });
    }
    const written: string[] = [];
    mocks.push(
        spyOn(process.stderr, "write").mockImplementation(((text: string) => {
            written.push(text);
            return true;
        }) as never),
    );
    for (const [end, status] of [
        [{ status: 7 }, 7],
        [{ status: null, signal: "SIGTERM" }, 143],
        [{ status: null, signal: null }, 1],
    ] as const) {
        result = { ...end, stdout: "out", stderr: "err" };
        expect(runVite(root, "build")).toBe(status);
        expect(written.splice(0)).toEqual([]);
        expect(runVite(root, "build", [], "quiet")).toBe(status);
        expect(written.splice(0)).toEqual(["out", "err"]);
    }
    result = { error: new Error("no such file") };
    expect(() => runVite(root, "build")).toThrow(new Error("no such file"));
});

test("a web build passes its output where asked, after the caller's arguments, and fails as Vite does", async () => {
    const ran: unknown[][] = [];
    const run = (status: number) =>
        function vite(...args: unknown[]) {
            ran.push(args);
            return status;
        };
    await buildWeb(root, undefined, undefined, run(0));
    const env = { A: "1" };
    const output = { outDir: "site", sourcemap: false, stdout: 2, env } as const;
    await buildWeb(root, output, ["--mode", "x"], run(0));
    expect(ran).toEqual([
        [root, "build", [], undefined, undefined],
        [
            root,
            "build",
            ["--mode", "x", "--outDir", join(root, "site"), "--sourcemap=false"],
            2,
            env,
        ],
    ]);
    await expect(buildWeb(root, {}, [], run(3))).rejects.toThrow(
        new Error("vite build exited with status 3"),
    );
});

const network = "  \u001b[32m➜\u001b[39m  Network:   http://192.168.0.139:41989/game/";
const local = "  \u001b[32m➜\u001b[39m  \u001b[1mLocal\u001b[22m:     http://localhost:41989/game/";

test("the reported address is the local one, whole, or else the first network one", () => {
    const other = "  ➜  Network:   http://10.0.0.1:41989/game/";
    for (const [lines, url] of [
        [[], null],
        [["VITE ready", "  ➜  press h + enter"], null],
        [[network, other], "http://192.168.0.139:41989/game/"],
        [[local], "http://localhost:41989/game/"],
        [[network, local], "http://localhost:41989/game/"],
    ] as const)
        expect(viteUrlFromLines(lines)).toBe(url);
});

/** A dev server whose process is `child`, with what it printed through this one. */
function startDev() {
    const child = Object.assign(new EventEmitter(), {
        stdout: new PassThrough(),
        stderr: new PassThrough(),
        exitCode: null as number | null,
        signalCode: null as string | null,
        kills: [] as string[],
        kill: (signal: string) => void child.kills.push(signal),
    });
    const printed: string[] = [];
    const spawned = spyOn(childProcess, "spawn").mockReturnValue(child as never);
    mocks.push(spawned);
    for (const [name, stream] of [
        ["out", process.stdout],
        ["err", process.stderr],
    ] as const)
        mocks.push(
            spyOn(stream, "write").mockImplementation(((text: string) => {
                printed.push(`${name} ${text}`);
                return true;
            }) as never),
        );
    return { child, printed, spawned, server: startViteDev(root, ["--host"], "vite.js") };
}

test("a dev server is ready at its local address, or soon at a network one alone, and keeps printing", async () => {
    for (const [lines, url] of [
        [[local], "http://localhost:41989/game/"],
        [[network, local], "http://localhost:41989/game/"],
        [[network], "http://192.168.0.139:41989/game/"],
    ] as const) {
        const { child, printed, spawned, server } = startDev();
        child.stdout.write(`${lines.join("\n")}\n`);
        expect((await server).url).toBe(url);
        expect(spawned.mock.calls.at(-1)).toEqual([
            process.execPath,
            ["vite.js", "--host"],
            { cwd: realpathSync.native(root), stdio: ["inherit", "pipe", "pipe"] },
        ]);
        child.stderr.write("later\n");
        await Bun.sleep(1);
        expect(printed).toEqual([...lines.map((line) => `out ${line}\n`), "err later\n"]);
        for (const mock of mocks.splice(0)) mock.mockRestore();
    }
});

test("a dev server that ends before its address fails with its last 30 lines", async () => {
    const lines = Array.from({ length: 40 }, (_, i) => `line ${i}`);
    for (const [end, message] of [
        [[1, null], `(code 1):\n${lines.slice(10).join("\n")}`],
        [[null, "SIGKILL"], "(SIGKILL)"],
    ] as const) {
        const { child, server } = startDev();
        if (end[0]) child.stdout.write(`${lines.join("\n")}\n`);
        await Bun.sleep(1);
        child.emit("exit", ...end);
        await expect(server).rejects.toThrow(
            new Error(`Vite exited before reporting its dev URL ${message}`),
        );
    }
    const { child, server } = startDev();
    child.emit("error", new Error("no such file"));
    await expect(server).rejects.toThrow(new Error("no such file"));
});

test("closing a dev server ends its process once and waits for it", async () => {
    const { child, server } = startDev();
    child.stdout.write(`${local}\n`);
    const { close } = await server;
    let closed = false;
    const closing = close().then(() => {
        closed = true;
    });
    await Bun.sleep(1);
    expect(closed).toBe(false);
    expect(child.kills).toEqual(["SIGTERM"]);
    child.signalCode = "SIGTERM";
    child.emit("exit", null, "SIGTERM");
    await closing;
    await close();
    child.signalCode = null;
    child.exitCode = 0;
    await close();
    expect(child.kills).toEqual(["SIGTERM"]);
});
