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
import { basename, dirname, join, posix, resolve } from "node:path";
import { expectError } from "../../scripts/test-console";
import * as native from "../native";
import { nativeOutDir } from "../native";
import * as project from "../project";
import { resolveViteCli, viteCliArgs, viteUrlFromLines } from "../project/vite-command";
import * as build from "./build";
import { runHeadless } from "./headless";
import { main, parseCliArgs } from "./index";
import * as preview from "./preview";
import { linuxPreviewEnv, previewProject, windowsPreviewCommand } from "./preview";
import * as publish from "./publish";
import * as share from "./share";

const REPO = resolve(import.meta.dir, "../..");

interface Launch {
    command: string[];
    options: childProcess.SpawnOptions;
    child: EventEmitter & { kill(signal: string): void };
    kills: string[];
}

let root = "";
let launches: Launch[] = [];
/** How each launched process ends; by default it exits 0. */
let ends: (launch: Launch) => void = ({ child }) => child.emit("exit", 0, null);
let mocks: { mockRestore(): void }[] = [];
let log: ReturnType<typeof spyOn<typeof console, "log">>;
const platform = Object.getOwnPropertyDescriptor(process, "platform")!;
const on = (value: NodeJS.Platform) =>
    Object.defineProperty(process, "platform", { ...platform, value });

beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "shallot-launch-"));
    launches = [];
    ends = ({ child }) => child.emit("exit", 0, null);
    log = spyOn(console, "log").mockImplementation(() => {});
    mocks = [
        log,
        spyOn(childProcess, "spawn").mockImplementation(((
            command: string,
            args: string[],
            options: childProcess.SpawnOptions,
        ) => {
            const kills: string[] = [];
            const child = Object.assign(new EventEmitter(), {
                kill: (signal: string) => void kills.push(signal),
            });
            const launch = { command: [command, ...args], options, child, kills };
            launches.push(launch);
            queueMicrotask(() => ends(launch));
            return child;
        }) as unknown as typeof childProcess.spawn),
    ];
});
afterEach(() => {
    for (const mock of mocks) mock.mockRestore();
    Object.defineProperty(process, "platform", platform);
    rmSync(root, { recursive: true, force: true });
});

/** Leaves a file where the native build puts its app. */
function built(target: string, { release = false, portable = false, dev = false } = {}): string {
    const output = nativeOutDir(root, target, release, portable, dev);
    const suffix = { mac: ".app", windows: ".exe", linux: "" }[target];
    mkdirSync(output, { recursive: true });
    const artifact = join(output, `${basename(root)}${suffix}`);
    writeFileSync(artifact, "");
    return artifact;
}

test("preview launches each target's own build with the terminal's stdio", async () => {
    const app = built("mac", { release: true });
    expect(await previewProject(root, { target: "mac", release: true })).toBe(0);
    const linux = built("linux", { portable: true });
    expect(await previewProject(root, { target: "linux", portable: true })).toBe(0);
    const windows = built("windows");
    on("win32");
    expect(await previewProject(root, { target: "windows" })).toBe(0);
    on("linux");
    const wsl = spyOn(childProcess, "execSync").mockReturnValue("C:\\game\n");
    try {
        expect(await previewProject(root, { target: "windows" })).toBe(0);
        expect(wsl.mock.calls[0]![0]).toBe(`wslpath -w "${join(windows, "..")}"`);
    } finally {
        wsl.mockRestore();
    }
    expect(launches.map(({ command }) => command)).toEqual([
        ["open", "-W", app],
        [linux],
        [windows],
        ["powershell.exe", "-Command", windowsPreviewCommand("C:\\game", basename(root))],
    ]);
    expect(launches[1]!.options.env!.LD_LIBRARY_PATH).toStartWith(
        `${posix.join(dirname(linux), "cef")}:`,
    );
    expect(launches[2]!.options.cwd).toBe(join(windows, ".."));
    // Inherited, so the shell's output arrives while it runs.
    for (const { options } of launches) {
        expect(options.stdio).toBe("inherit");
        expect(options.env!.SHALLOT_DEV_URL).toBeUndefined();
    }
});

test("a dev launch runs the dev build's executable with Vite's URL", async () => {
    const app = built("mac", { dev: true });
    const linux = built("linux", { dev: true });
    const devUrl = "http://localhost:5173/";
    for (const target of ["mac", "linux"]) await previewProject(root, { target, devUrl });
    // `open` would not pass the environment on.
    expect(launches.map(({ command }) => command)).toEqual([
        [join(app, "Contents/MacOS", basename(root))],
        [linux],
    ]);
    for (const { options } of launches) expect(options.env!.SHALLOT_DEV_URL).toBe(devUrl);
});

test("preview refuses a missing build and an unknown target without launching", async () => {
    // Neither the other backend's build nor the release one stands in.
    built("linux", { portable: true, release: true });
    built("mac", { portable: true });
    await expect(previewProject(root, { target: "mac" })).rejects.toThrow(
        `no mac build found at build/mac/debug-system/${basename(root)}.app; run \`shallot build --target mac\` first.`,
    );
    await expect(previewProject(root, { target: "linux", portable: true })).rejects.toThrow(
        `no linux build found at build/linux/debug-portable/${basename(root)}; run \`shallot build --target linux --portable\` first.`,
    );
    expectError(/^unknown target: web$/);
    expectError(/^See `shallot preview --help`/);
    expect(await previewProject(root, { target: "web" })).toBe(1);
    expect(launches).toEqual([]);
});

test("a launched process's end is the command's status", async () => {
    built("linux");
    for (const [code, signal, status] of [
        [7, null, 7],
        [null, "SIGTERM", 143],
        [null, null, 1],
    ] as const) {
        ends = ({ child }) => child.emit("exit", code, signal);
        expect(await previewProject(root, { target: "linux" })).toBe(status);
    }
    ends = ({ child }) => child.emit("error", new Error("not executable"));
    await expect(previewProject(root, { target: "linux" })).rejects.toThrow("not executable");
});

test("the Linux library path adds a portable build's CEF to what the host already had", () => {
    const env = { LD_LIBRARY_PATH: "/system" };
    expect(linuxPreviewEnv("/games/app", true, env).LD_LIBRARY_PATH).toBe("/games/app/cef:/system");
    expect(linuxPreviewEnv("/games/app", false, env).LD_LIBRARY_PATH).toBe("/system");
});

test("headless runs the game's entry, forwards every signal and exits as the first one did", async () => {
    await expect(runHeadless(root)).rejects.toThrow("Headless requires a game entry at");
    mkdirSync(join(root, "src/main.ts"), { recursive: true });
    await expect(runHeadless(root)).rejects.toThrow("Headless requires a game entry at");
    expect(launches).toEqual([]);
    rmSync(join(root, "src/main.ts"), { recursive: true });
    writeFileSync(join(root, "src/main.ts"), "");
    const listeners = () => ["SIGINT", "SIGTERM"].map((signal) => process.listenerCount(signal));
    const before = listeners();
    for (const [signals, code, signal, status] of [
        [[], 0, null, 0],
        [[], 42, null, 42],
        [[], null, "SIGKILL", 137],
        [[], null, null, 1],
        [["SIGINT"], 0, null, 130],
        [["SIGTERM"], null, "SIGTERM", 143],
        [["SIGINT", "SIGTERM"], null, "SIGTERM", 130],
    ] as const) {
        ends = ({ child }) => {
            for (const each of signals) process.emit(each);
            child.emit("exit", code, signal);
        };
        expect(await runHeadless(root)).toBe(status);
        const { command, options, kills } = launches.at(-1)!;
        expect(command[0]).toBe(process.execPath);
        expect(command.slice(-1)).toEqual([join(root, "src/main.ts")]);
        expect(options.cwd).toBe(root);
        expect(kills).toEqual([...signals]);
        expect(listeners()).toEqual(before);
    }
    const missing = Object.assign(new Error("spawn bun ENOENT"), { code: "ENOENT" });
    for (const [error, message] of [
        [missing, "Install Bun and put it on PATH"],
        [new Error("denied"), "denied"],
    ] as const) {
        ends = ({ child }) => child.emit("error", error);
        await expect(runHeadless(root)).rejects.toThrow(message);
        expect(listeners()).toEqual(before);
    }
});

test("build makes the web build first, except in dev, and bundles only its target", async () => {
    const calls: unknown[][] = [];
    for (const name of ["bundleNativeWindows", "bundleNativeMac", "bundleNativeLinux"] as const)
        mocks.push(
            spyOn(native, name).mockImplementation((async (...args: unknown[]) => {
                calls.push([name, ...args]);
            }) as never),
        );
    mocks.push(
        spyOn(project, "buildWeb").mockImplementation((async (...args: unknown[]) => {
            calls.push(["web", ...args]);
        }) as never),
    );
    const args = ["--mode", "test"];
    await build.buildProject(root, { target: "windows", release: true, args });
    await build.buildProject(root, { target: "mac", dev: true });
    await build.buildProject(root, { target: "linux", portable: true });
    expect(calls).toEqual([
        ["web", root, {}, args],
        [
            "bundleNativeWindows",
            root,
            nativeOutDir(root, "windows", true, false),
            { release: true, portable: false, dev: undefined },
        ],
        [
            "bundleNativeMac",
            root,
            nativeOutDir(root, "mac", false, false, true),
            { release: false, portable: false, dev: true },
        ],
        ["web", root, {}, undefined],
        [
            "bundleNativeLinux",
            root,
            nativeOutDir(root, "linux", false, true),
            { release: false, portable: true, dev: undefined },
        ],
    ]);
});

/** The `shallot` command's status, with its native work replaced by `calls`. */
async function shallot(
    args: string[],
    {
        buildStatus = 0,
        previewed = async () => 0,
        calls = [],
        resolves = false,
    }: {
        buildStatus?: number;
        previewed?: () => Promise<number>;
        calls?: unknown[][];
        /** Looks for the project's own Vite, instead of taking one as found. */
        resolves?: boolean;
    } = {},
) {
    const added = [
        ...(resolves ? [] : [spyOn(project, "resolveViteCli").mockReturnValue("vite.js")]),
        spyOn(project, "startViteDev").mockImplementation(async (...args) => {
            calls.push(["vite", ...args]);
            return {
                url: "http://localhost:1/",
                close: async () => void calls.push(["close"]),
            } as never;
        }),
        spyOn(build, "buildProject").mockImplementation(async (_dir, options) => {
            calls.push(["build", options]);
            return buildStatus;
        }),
        spyOn(preview, "previewProject").mockImplementation(async (_dir, options) => {
            calls.push(["preview", options]);
            return previewed();
        }),
    ];
    const exit = Symbol("exit");
    let status: number | undefined;
    try {
        await main(args, (code) => {
            status ??= code;
            throw exit;
        });
    } catch (error) {
        if (error !== exit) throw error;
    } finally {
        for (const mock of added) mock.mockRestore();
    }
    return { status, calls };
}

test("native dev builds the shell, serves the page to it and closes the server however it ends", async () => {
    const args = ["dev", root, "--target", "windows", "--portable", "--port", "4000"];
    const target = "windows";
    const expected = [
        ["build", { target, release: false, portable: true, dev: true }],
        ["vite", root, ["--port", "4000"], "vite.js"],
        ["preview", { target, portable: true, devUrl: "http://localhost:1/" }],
        ["close"],
    ];
    expect(await shallot(args, { previewed: async () => 143 })).toEqual({
        status: 143,
        calls: expected,
    });
    expect(await shallot(args, { buildStatus: 3 })).toEqual({
        status: 3,
        calls: expected.slice(0, 1),
    });
    const calls: unknown[][] = [];
    const failing = shallot(args, {
        calls,
        previewed: async () => {
            throw new Error("no build");
        },
    });
    await expect(failing).rejects.toThrow("no build");
    expect(calls).toEqual(expected);
});

test("native build and preview pass on their options and status", async () => {
    const native = ["--target", "windows", "--portable", "--release"];
    expect(await shallot(["build", root, ...native, "--mode", "x"], { buildStatus: 5 })).toEqual({
        status: 5,
        calls: [
            ["build", { target: "windows", release: true, portable: true, args: ["--mode", "x"] }],
        ],
    });
    expect(await shallot(["preview", root, ...native], { previewed: async () => 9 })).toEqual({
        status: 9,
        calls: [["preview", { target: "windows", release: true, portable: true }]],
    });
    expectError(/^no windows build$/);
    const refused = await shallot(["preview", root, ...native], {
        previewed: async () => {
            throw new Error("no windows build");
        },
    });
    expect(refused.status).toBe(1);
});

test("publish and share pass on what they were asked, and a failure is printed and exits 1", async () => {
    const published = spyOn(publish, "publishProject").mockResolvedValue(undefined);
    const shared = spyOn(share, "shareProject").mockResolvedValue(undefined);
    mocks.push(published, shared);
    const publishing = ["publish", "--target", "itch", "--server", "fly"];
    // Its exit is inside the try, so the exit thrown here is printed; a real one never returns.
    expectError(/^Symbol\(exit\)$/);
    expect((await shallot(publishing)).status).toBe(0);
    expect(published.mock.calls).toEqual([[process.cwd(), "itch", "fly"]]);
    expect((await shallot(["share", root])).status).toBe(0);
    expect(shared.mock.calls).toEqual([[root]]);
    for (const [mock, args] of [
        [published, publishing],
        [shared, ["share", root]],
    ] as const) {
        mock.mockRejectedValue(new Error("provider down"));
        expectError(/^provider down$/);
        expect((await shallot([...args])).status).toBe(1);
    }
});

test("native dev without a Vite of the project's own names the devDependency, whoever runs it", async () => {
    writeFileSync(join(root, "index.html"), "<!doctype html><title>No Vite</title>");
    // A linked Shallot has its own Vite, which is not the project's.
    mkdirSync(join(root, "node_modules/@dylanebert"), { recursive: true });
    symlinkSync(REPO, join(root, "node_modules/@dylanebert/shallot"), "dir");
    const args = ["dev", root, "--target", "windows", "--portable"];
    expectError(/Add vite as a devDependency.*bun add -d vite/s);
    expect(await shallot(args, { resolves: true })).toEqual({ status: 1, calls: [] });
});

test("every native command refuses a Linux target on macOS before any build or launch", async () => {
    on("darwin");
    for (const command of ["dev", "build", "preview"]) {
        expectError(
            /^Target linux is not supported on host macOS; a linux target needs a Linux host\.$/,
        );
        const args = [command, "--target", "linux", "--portable", root];
        expect(await shallot(args)).toEqual({ status: 1, calls: [] });
    }
    expect(launches).toEqual([]);
});

test("a system-webview build for Linux is refused before any work, naming --portable", async () => {
    on("linux");
    expectError(/^ {2}Cannot build linux without --portable/);
    expectError(/^ {2}Rebuild with --portable/);
    const web = spyOn(project, "buildWeb");
    mocks.push(web);
    const exit = spyOn(process, "exit").mockImplementation((code) => {
        throw new Error(`exit ${code}`);
    });
    mocks.push(exit);
    await expect(build.buildProject(root, { target: "linux" })).rejects.toThrow("exit 1");
    expect(web).not.toHaveBeenCalled();
});

test("shallot dev preserves Vite flags and values in their original order", () => {
    expect(
        parseCliArgs(["dev", "--port", "4012", "--mode", "test", "--host", "127.0.0.1"]),
    ).toEqual({
        kind: "run",
        subcmd: "dev",
        dir: ".",
        target: undefined,
        release: false,
        portable: false,
        headless: false,
        viteArgs: ["--port", "4012", "--mode", "test", "--host", "127.0.0.1"],
    });
});

test("Vite CLI argument mapping preserves project command arguments", () => {
    const forwarded = ["--port", "4012", "--mode", "staging"];
    expect(viteCliArgs("dev", forwarded)).toEqual(forwarded);
    expect(viteCliArgs("build", forwarded)).toEqual(["build", ...forwarded]);
    expect(viteCliArgs("preview", forwarded)).toEqual(["preview", ...forwarded]);
});

test("Vite resolution finds a dependency hoisted above a workspace app reached through a symlink", () => {
    const root = resolve(import.meta.dir, "../..");
    const fixture = mkdtempSync(join(tmpdir(), "shallot-workspace-symlink-"));
    const workspace = join(fixture, "workspace");
    const projectPath = join(workspace, "packages", "game");
    const linkedProject = join(fixture, "consumer", "game");
    mkdirSync(projectPath, { recursive: true });
    const realProject = realpathSync(projectPath);
    mkdirSync(dirname(linkedProject), { recursive: true });
    symlinkSync(join(root, "node_modules"), join(workspace, "node_modules"), "dir");
    symlinkSync(realProject, linkedProject, "dir");
    try {
        expect(realpathSync(linkedProject)).toBe(realProject);
        expect(existsSync(join(workspace, "node_modules", "vite", "package.json"))).toBe(true);
        for (let current = linkedProject; ; current = dirname(current)) {
            expect(existsSync(join(current, "node_modules", "vite", "package.json"))).toBe(false);
            const parent = dirname(current);
            if (parent === current) break;
        }
        expect(resolveViteCli(linkedProject)).toBe(
            join(realpathSync(workspace), "node_modules/vite/bin/vite.js"),
        );
    } finally {
        rmSync(fixture, { recursive: true, force: true });
    }
});

test("native dev keeps the complete reported Local URL and can use a Network URL alone", () => {
    const network = "  ➜  Network:   http://192.168.0.139:41989/game/";
    const local = "  ➜  Local:     http://localhost:41989/game/";
    expect(viteUrlFromLines([network])).toBe("http://192.168.0.139:41989/game/");
    expect(viteUrlFromLines([local])).toBe("http://localhost:41989/game/");
    expect(viteUrlFromLines([network, local])).toBe("http://localhost:41989/game/");
});
