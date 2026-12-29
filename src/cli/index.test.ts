import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expectError } from "../../scripts/test-console";
import { main, parseCliArgs } from "./index";

type Result = { code: number; stdout: string; stderr: string };

class ExitStatus extends Error {
    readonly code: number;

    constructor(code: number) {
        super(`exit ${code}`);
        this.code = code;
    }
}

async function cli(...args: string[]): Promise<Result> {
    const stdout: string[] = [];
    const stderr: string[] = [];
    const log = console.log;
    const error = console.error;
    console.log = (...values: unknown[]) => stdout.push(values.join(" "));
    console.error = (...values: unknown[]) => {
        stderr.push(values.join(" "));
        error(...values);
    };
    let code = 0;
    try {
        await main(args, (status) => {
            throw new ExitStatus(status);
        });
    } catch (caught) {
        if (caught instanceof ExitStatus) code = caught.code;
        else throw caught;
    } finally {
        console.log = log;
        console.error = error;
    }
    return { code, stdout: stdout.join("\n"), stderr: stderr.join("\n") };
}

test("bare shallot presents the project map, loop, commands, targets and help contract", async () => {
    const result = await cli();
    expect(result.code).toBe(0);
    expect(result.stderr).toBe("");
    expect(result.stdout.trim()).toBe(
        `
  shallot — tools for a Shallot project

  In your project
    bun run dev                  start Vite
    bun test ./<file>            check state or GPU output, including *.node.ts
    bun test                     run *.test.ts, including *.gpu.test.ts
    bunx playwright test <file>  check page startup, focus or canvas presentation

  Commands
    create <name>                create a project from minimal or an example
    publish [options]            build, publish and verify a public web game
    share [dir]                  share a built multiplayer game for device testing
    dev --target <platform>      develop a desktop app or run headless
    build --target <platform>    build a desktop app
    preview --target <platform>  launch a desktop build

  Desktop options
    --target <platform>          windows, mac, linux
    --release                    optimized native build
    --portable                   bundle the Chromium runtime (CEF); required
    Desktop targets are experimental; see \`shallot build --help\` for status.

  Help
    -V, --version                print the installed version
    --skill                      print the Shallot project skill
    shallot <command> --help
    shallot help [command]`.trim(),
    );
});

test("version flags print the installed package version", async () => {
    const { version } = JSON.parse(
        readFileSync(new URL("../../package.json", import.meta.url), "utf8"),
    );
    for (const flag of ["--version", "-V"]) {
        expect(await cli(flag)).toEqual({ code: 0, stdout: version, stderr: "" });
    }
});

test("version and skill flags refuse extra arguments without calling the flags unknown", async () => {
    for (const flag of ["--version", "-V", "--skill"]) {
        const message = `${flag} takes no arguments`;
        expectError(new RegExp(`^${message}$`));
        expectError(/^See `shallot --help`/);
        expect(await cli(flag, "extra")).toEqual({
            code: 1,
            stdout: "",
            stderr: `${message}\nSee \`shallot --help\` for available options.`,
        });
        expect(await cli(flag, "extra", "--help")).toEqual(await cli("--help"));
    }
});

test("help precedes argument validation and stops at the Vite argument separator", async () => {
    for (const flag of ["--help", "-h"]) {
        for (const [args, command] of [
            [["help"], undefined],
            [["dev", "--target"], "dev"],
            [["build", "--target="], "build"],
            [["create", "--template"], "create"],
            [["create", "a", "b"], "create"],
        ] as const) {
            expect(await cli(...args, flag)).toEqual(
                await cli(...(command ? [command, "--help"] : ["--help"])),
            );
        }
        for (const command of ["dev", "build"]) {
            const parsed = parseCliArgs([command, "--target", "mac", "--", flag, "--release"]);
            expect(parsed.kind === "run" && parsed.viteArgs).toEqual(["--", flag, "--release"]);
            expect(parsed.kind === "run" && parsed.release).toBe(false);
        }
    }
});

test("shallot --skill prints the project skill and bare usage names it", async () => {
    const result = await cli("--skill");
    expect(result.code).toBe(0);
    expect(result.stderr).toBe("");
    expect(result.stdout).toBe(
        readFileSync(new URL("./skill.md", import.meta.url), "utf8").trimEnd(),
    );

    const usage = await cli();
    expect(usage.code).toBe(0);
    expect(usage.stdout).toContain("--skill");
});

test("leading flags never become a project command and unknown top-level input fails", async () => {
    expect(parseCliArgs(["--help"])).toEqual({ kind: "usage", exitCode: 0 });
    expect(parseCliArgs(["-h"])).toEqual({ kind: "usage", exitCode: 0 });
    expect(parseCliArgs([])).toEqual({ kind: "usage", exitCode: 0 });
    expect(parseCliArgs(["dev", "--help"])).toEqual({ kind: "command-help", command: "dev" });
    for (const args of [["--foo"], ["--target", "web"], ["--release"], ["--portable", "dev"]]) {
        expect(() => parseCliArgs(args)).toThrow(`unknown option: ${args[0]}`);
        expectError(/^unknown option:/);
        expectError(/^See `shallot --help`/);
        const result = await cli(...args);
        expect(result.code).toBe(1);
        expect(result.stdout).toBe("");
    }

    for (const args of [
        ["--help"],
        ["-h"],
        ["--target", "--help"],
        ["--skill", "--help"],
        ["--foo", "-h"],
        ["typo", "--help"],
    ]) {
        const result = await cli(...args);
        expect(result.code).toBe(0);
        expect(result.stdout).toContain("shallot — tools for a Shallot project");
        expect(result.stderr).toBe("");
    }
});

test("shallot dev --help presents dev options without build-only options", async () => {
    const result = await cli("dev", "--help");
    expect(result.code).toBe(0);
    expect(result.stdout.trim()).toBe(
        `
  shallot dev --target <platform> --portable [dir] [Vite options]
  shallot dev --target headless [dir]

  Headless runs src/main.ts under Bun without a window. Install the optional
  GPU peer with \`bun add webgpu\`. No desktop flags or Vite options apply.
  On Windows, run the CLI with a copy of Bun named node.exe so Dawn can load.

  Develop with hot reload in a native desktop shell. Web projects run \`bun run dev\`.
  The directory defaults to the current directory (.). For desktop targets, other arguments go to Vite unchanged.

  Common examples
    bun run dev
    shallot dev --target mac --portable

  Shallot options
    --target <platform>   windows, mac, linux, headless
    --portable            Bundle the Chromium runtime (CEF); required for desktop
    -h, --help            Show this help

  Desktop status (experimental)
    linux x86_64   Checked on a hardware GPU.
    mac arm64      Checked on a hardware GPU.
    windows x64    Checked only on a software GPU.
`.trim(),
    );
    expect(result.stderr).toBe("");
});

test("shallot build --help presents build options without dev-only options", async () => {
    const result = await cli("build", "--help");
    expect(result.code).toBe(0);
    expect(result.stdout).toContain(
        "shallot build --target <platform> --portable [dir] [Vite options]",
    );
    expect(result.stdout).toContain("--target <platform>   windows, mac, linux");
    expect(result.stdout).toContain("--release");
    expect(result.stdout).toContain("Native requirements");
    expect(result.stdout).toContain("GitHub Releases");
    expect(result.stdout).toContain("source checkout");
    expect(result.stdout).toContain("Rust toolchain");
    expect(result.stdout).toContain("macOS host with Xcode command line tools");
    expect(result.stdout).toContain("Linux host with libx11-dev");
    expect(result.stdout).toContain("Windows host with Visual Studio");
    expect(result.stdout).toContain("CEF_PATH");
    expect(result.stderr).toBe("");
});

test("shallot preview --help presents launch options without rebuilding or dev-only options", async () => {
    const result = await cli("preview", "--help");
    expect(result.code).toBe(0);
    expect(result.stdout).toContain("shallot preview --target <platform> --portable [dir]");
    expect(result.stdout).toContain("--target <platform>   windows, mac, linux");
    expect(result.stdout).toContain("Launch an existing native desktop build.");
    expect(result.stdout).toContain("Web projects run `bun run preview`.");
    expect(result.stdout).toContain("Native targets use the requirements");
    expect(result.stdout).toContain("shallot build --help");
    expect(result.stderr).toBe("");
});

test("web commands refuse to shadow project scripts and name the desktop target path", async () => {
    const commands = [
        [
            "dev",
            "For web, run `bun run dev`; for desktop, rerun with `--target mac|windows|linux --portable`; without a window, with `--target headless`.",
        ],
        [
            "build",
            "For web, run `bun run build`; for desktop, rerun with `--target mac|windows|linux --portable`.",
        ],
        [
            "preview",
            "For web, run `bun run preview`; for desktop, rerun with `--target mac|windows|linux --portable`.",
        ],
    ] as const;
    const expectedErrors = [
        /For web, run `bun run dev`;/,
        /For web, run `bun run build`;/,
        /For web, run `bun run preview`;/,
    ];
    for (const [index, [command, refusal]] of commands.entries()) {
        expectError(expectedErrors[index]!);
        const result = await cli(command);
        expect(result.code).toBe(1);
        expect(result.stdout).toBe("");
        expect(result.stderr).toBe(refusal);
    }

    expectError(/For web, run `bun run dev`;/);
    const webTarget = await cli("dev", "--target", "web");
    expect(webTarget.code).toBe(1);
    expect(webTarget.stdout).toBe("");
    expect(webTarget.stderr).toBe(commands[0][1]);
});

test("shallot create --help presents the outer-folder project command and templates", async () => {
    const result = await cli("create", "--help");
    expect(result.code).toBe(0);
    expect(result.stdout.trim()).toStartWith(
        `
  shallot create <name> [--template <example>]

  From the parent folder
    bun create shallot my-game

  From an existing project, using its installed version
    bunx shallot create ../my-game --template minimal

  Options
    --template <example>  Copy an installed example (default: minimal)
    -h, --help            Show this help`.trim(),
    );
    expect(result.stdout).toMatch(/\n {2}Templates\n {4}[a-z][a-z0-9-]* — [^\n]+\n/);
    expect(result.stdout).toContain("loading-screen — A game's own title card");
    expect(result.stderr).toBe("");
});

test("help aliases top-level and every command help", async () => {
    expect(await cli("help")).toEqual(await cli("--help"));
    for (const command of ["dev", "build", "preview", "create"]) {
        expect(await cli("help", command)).toEqual(await cli(command, "--help"));
    }
    expectError(/^unknown command: missing$/);
    expectError(/^See `shallot --help`/);
    const result = await cli("help", "missing");
    expect(result.code).toBe(1);
    expect(result.stderr).toContain("unknown command: missing");
});

test("shallot run is no longer accepted and points users to the command list", async () => {
    expectError(/unknown command: run/);
    expectError(/See `shallot --help` for available commands\./);
    const result = await cli("run");
    expect(result.code).toBe(1);
    expect(result.stdout).toBe("");
    expect(result.stderr).toContain("unknown command: run");
    expect(result.stderr).toContain("See `shallot --help` for available commands.");
});

test("Vite-specific flags are passed through rather than interpreted as Shallot flags", () => {
    expect(parseCliArgs(["dev", "--host", "localhost", "--mode", "development"])).toEqual({
        kind: "run",
        subcmd: "dev",
        dir: ".",
        target: undefined,
        release: false,
        portable: false,
        viteArgs: ["--host", "localhost", "--mode", "development"],
    });
});

test("dev refuses release and preview refuses arguments it cannot forward", async () => {
    for (const [command, rest, message] of [
        ["dev", ["--release"], "--release is not supported by dev"],
        ["preview", [".", "--foo", "extra"], "unexpected argument: --foo"],
        ["preview", ["--foo", "extra"], "unexpected argument: --foo"],
        ["preview", [".", "extra"], "unexpected argument: extra"],
    ] as const) {
        expect(() => parseCliArgs([command, "--target", "mac", ...rest])).toThrow(message);
        expectError(new RegExp(`^${message}$`));
        expectError(new RegExp("^See `shallot " + command + " --help`"));
        const result = await cli(command, "--target", "mac", ...rest);
        expect(result.code).toBe(1);
        expect(result.stdout).toBe("");
        expect(result.stderr).toContain(message);
    }
    for (const command of ["dev", "build"]) {
        const parsed = parseCliArgs([command, "--target", "mac", ".", "--foo", "extra"]);
        expect(parsed.kind === "run" && parsed.viteArgs).toEqual(["--foo", "extra"]);
    }
});

test("headless dev accepts a directory but refuses desktop commands and Vite arguments", async () => {
    expect(parseCliArgs(["dev", "--target=headless"])).toMatchObject({
        kind: "run",
        subcmd: "dev",
        target: "headless",
        dir: ".",
    });
    expect(parseCliArgs(["dev", "--target", "headless", "game"])).toMatchObject({ dir: "game" });
    for (const [command, ...args] of [
        ["build"],
        ["preview"],
        ["dev", "--portable"],
        ["dev", "--release"],
        ["dev", "--host"],
        ["dev", "--", "--host"],
        ["dev", "game", "extra"],
    ]) {
        const invocation = [command!, "--target", "headless", ...args];
        const detail = args.at(-1) === "extra" ? "extra" : (args[0] ?? command);
        expect(() => parseCliArgs(invocation)).toThrow(
            `Headless does not ${args.length ? "accept" : "support"} ${detail}`,
        );
        expect(() => parseCliArgs(invocation)).toThrow("shallot dev --target headless [dir]");
    }
});

test("headless dev names a missing src/main.ts", async () => {
    const path = join(tmpdir(), `shallot-missing-project-${process.pid}`);
    expectError(/^Headless requires a game entry at /);
    const result = await cli("dev", "--target", "headless", path);
    expect(result.code).toBe(1);
    expect(result.stderr).toContain(join(path, "src/main.ts"));
    expect(result.stderr).toContain("Move the startup script into src/main.ts");
});

test("native commands name a missing project directory before looking for a build", async () => {
    // An absolute path on every host, so the message names it unchanged.
    const path = join(tmpdir(), `shallot-missing-project-${process.pid}`);
    const escaped = path.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
    for (const command of ["preview", "dev", "build"]) {
        expectError(new RegExp(`^no project directory at ${escaped}$`));
        const result = await cli(command, "--target", "windows", "--portable", path);
        expect(result.code).toBe(1);
        expect(result.stderr).toBe(`no project directory at ${path}`);
    }
});

test("desktop commands without --portable refuse and name the command that works", async () => {
    for (const command of ["dev", "build", "preview"]) {
        expectError(/^Desktop targets need --portable/);
        const result = await cli(command, "--target", "windows");
        expect(result.code).toBe(1);
        expect(result.stdout).toBe("");
        expect(result.stderr).toContain(`shallot ${command} --target windows --portable`);
    }
});

test("an unknown build target reports its invocation error", async () => {
    expectError(/unknown target: not-a-platform/);
    expectError(/See `shallot build --help`/);
    const result = await cli("build", "--target", "not-a-platform");
    expect(result.code).toBe(1);
    expect(result.stdout).toBe("");
    expect(result.stderr).toContain("unknown target: not-a-platform");
    expect(result.stderr).toContain("See `shallot build --help`");
});
