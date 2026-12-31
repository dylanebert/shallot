import { readFileSync, statSync } from "node:fs";
import { resolve } from "node:path";
import { nativeHostDiagnostic } from "../native";
import { resolveViteCli, startViteDev } from "../project";
import { buildProject, type NativeTarget } from "./build";
import { previewProject } from "./preview";

const desktopStatus = `
  Desktop status (experimental)
    linux x86_64   Use --portable; WebKitGTK does not enable WebGPU by default.
    mac arm64      Without --portable, needs macOS 26 for WebGPU.
    windows x64    --portable is checked only on a software GPU; without it, unchecked.
`;

const usage = `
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
    dev --target <platform>      develop a desktop app
    dev --headless               run without a window
    build --target <platform>    build a desktop app
    preview --target <platform>  launch a desktop build

  Desktop options
    --target <platform>          windows, mac, linux
    --release                    optimized native build
    --portable                   bundle the Chromium runtime (CEF)
    Desktop targets are experimental; see \`shallot build --help\` for status.

  Help
    -V, --version                print the installed version
    --skill                      print the Shallot project skill
    shallot <command> --help
    shallot help [command]
`;

const commandUsage = {
    publish: `
  shallot publish [--target cloudflare|itch] [--server fly]

  Build with the project's Vite config, preflight the target's limits, publish,
  wait until the upload is live and verify the public link anonymously with
  Playwright. Publish verification needs the page to start runApp without
  interaction. stdout is the stable play link; progress and verification go to
  stderr. The target is saved in package.json's shallot.publish.
  Missing Wrangler or Playwright is added to devDependencies only when the
  project's nearest lockfile is bun.lock. Otherwise publish names the dependency
  to add and refuses before building.

  cloudflare (the default): Workers Static Assets, 20,000 files and 25 MiB per file.
  Wrangler requires Node.js 22 or newer on PATH.
  After a successful deploy, shallot.publish (target, name, accountId) is saved in
  package.json.
  Wrangler owns login and credentials. The account must match the link.
  First links are checked for name collisions after building, immediately before
  deployment.
  On a collision a terminal can choose another name; without a TTY, in CI or for
  an agent, publish refuses. A hand-written link deliberately authorizes an update.
  Non-interactive login: CLOUDFLARE_API_TOKEN; CLOUDFLARE_ACCOUNT_ID when ambiguous.
  Least CI token: custom, Account → Workers Scripts → Edit on the one account.
  The "Edit Cloudflare Workers" template is broader.
  Provider commands run from the project with its pinned Wrangler. Substitute
  <account> and <name> from shallot.publish.accountId and .name.
  These commands assume no Wrangler config in the project or any directory above
  it, because its account_id overrides the link's account environment variable.
  Login: CLOUDFLARE_ACCOUNT_ID=<account> bunx wrangler login
  Remote login: CLOUDFLARE_ACCOUNT_ID=<account> bunx wrangler login --device
  Preview: CLOUDFLARE_ACCOUNT_ID=<account> bunx wrangler dev --assets <web-build-directory>
  "Roll back": CLOUDFLARE_ACCOUNT_ID=<account> bunx wrangler rollback --name <name>
  "Take the game down": CLOUDFLARE_ACCOUNT_ID=<account> bunx wrangler delete --name <name>
  Confirm with the person before deleting: Wrangler auto-confirms without a TTY
  or in CI. Deletion cannot be undone.
  "See what is published": https://dash.cloudflare.com/<account>/workers/overview
  lists every Worker in the account; Wrangler has no account-wide list command.

  Server: shallot.publish.server = { "target": "fly", "app": "<app>" } deploys
  server.ts before building the client with VITE_SHALLOT_SERVER=wss://<app>.fly.dev.
  Request a first server link with --server fly. The app name defaults from the
  project name, is asked in a terminal and reported otherwise. A first link refuses
  an existing app; a complete hand-written link authorizes updating it. A saved
  server link carries the choice on later publishes. server.ts alone does not
  opt into hosting.
  Project Fly configuration is refused. The pinned, SHA-256-verified flyctl uses
  Fly's remote builder; Docker is not needed. A new app gets one shared-cpu-4x 1 GB
  Machine: about $0.0122 per hour while running, $8.78/month if never idle. It
  auto-stops with no minimum running; shared IPv4 only. A 1 GB volume costs
  $0.15/month even while stopped.
  Store records under process.env.SHALLOT_DATA_DIR and save changes on SIGTERM.
  If deployment fails after app creation, keep shallot.publishServer in package.json
  and retry. The server link does not authorize replacing a client site.
  Outbound data is billed too: a room of four players sharing a pile of cubes
  received about 100 KB/s, $0.007 per hour at $0.02/GB.
  The size is then yours to change: publish updates a Machine of any shared or
  performance size and keeps it. Resizing restarts the Machine.
  Resize: "<flyctl>" scale vm <size> --app <app>
  Sizes: "<flyctl>" platform vm-sizes
  Login: a saved Fly login or FLY_API_TOKEN. Without either, run fly auth login
  in a terminal; interactive publish offers login.
  More than one organization requires a terminal to choose one.
  Use the quoted Fly CLI path printed by publish as <flyctl>:
  Server logs: "<flyctl>" logs --app <app>
  Server rollback: check out an earlier commit, then bunx shallot publish
  Server deletion: confirm with the person first, then "<flyctl>" apps destroy <app>
  Server inventory: "<flyctl>" apps list

  itch: the page's html5 channel, 1,000 files, 200 MB per file, 500 MB in all.
  Create the page on itch.io with Kind of project HTML; shallot.publish (target
  itch, name <user>/<game>) names it. itch.io's butler is fetched at its pinned
  version into Shallot's cache and owns login and credentials. Verification plays
  the build's document on html.itch.zone, which the page's embed frames; itch.io
  serves a new build once its page is next viewed. Until then, interactive publish
  refuses; without interaction it succeeds but reports the build unverified,
  naming the page and build. Open the page, then publish again to verify it. On the
  page's Edit page, tick "This file will be played in the browser" and
  "SharedArrayBuffer support", and set Visibility to Public or Restricted, not
  Draft; verification cannot see these, so publish names them.
  Non-interactive login: butler's stored credentials or BUTLER_API_KEY.
  Use the quoted cached butler path printed by publish as <butler>, and
  shallot.publish.name as <user>/<game>:
  Login: "<butler>" login
  Preview locally: bun run preview
  "See what is published": "<butler>" status <user>/<game>
  All pages and Edit: https://itch.io/dashboard, choose Edit for <game>.
  "Take the game down": confirm with the person, then set Visibility to Draft
  on that Edit page. butler cannot unpublish or delete a page.
  "Roll back": check out an earlier commit, then bunx shallot publish --target itch
  Cleanup, preview, rollback and listing stay the providers'; Shallot adds no
  unpublish or list command.
  butler's login key has wharf scope: builds on every project the identity can
  reach, not one game. An account-settings API key can be broader still.

  Publish adds no credentials to the build. Vite's client values, public files
  and source maps can still disclose what the project puts there. Never put secrets in them.

  --target <name>       Choose and save the target: cloudflare or itch
  --server fly          Link and deploy server.ts to Fly
  -h, --help            Show this help
`,
    share: `
  shallot share [dir]

  Build a multiplayer project once and print a temporary public HTTPS link to
  the build and its server. Stop the command to close the link. Run it again
  after an edit to share a new build. The directory defaults to the current one.

  SIGKILL can leave cloudflared, the game or build process, and temporary files
  behind. It kills the loopback origin, so the tunnel cannot serve this build.

  -h, --help   Show this help
`,
    dev: `
  shallot dev --target <platform> [dir] [Vite options]
  shallot dev --headless [dir]

  Headless runs src/main.ts under Bun without a window. Install the optional
  GPU peer with \`bun add webgpu\`. No desktop flags or Vite options apply.
  On Windows, run the CLI with a copy of Bun named node.exe so Dawn can load.

  Develop with hot reload in a native desktop shell. Web projects run \`bun run dev\`.
  The directory defaults to the current directory (.). For desktop targets, other arguments go to Vite unchanged.

  Common examples
    bun run dev
    shallot dev --target mac
    shallot dev --target mac --portable

  Shallot options
    --target <platform>   windows, mac, linux
    --portable            Bundle the Chromium runtime (CEF)
    --headless            Run without a window on this machine
    -h, --help            Show this help
${desktopStatus}`,
    build: `
  shallot build --target <platform> [dir] [Vite options]

  Build a native desktop app with the project's Vite config. Web projects run \`bun run build\`.
  The directory defaults to the current directory (.). Other arguments go to Vite unchanged.

  Common examples
    bun run build
    shallot build --target mac
    shallot build --target linux --portable

  Shallot options
    --target <platform>   windows, mac, linux
    --release             Optimized native build
    --portable            Bundle the Chromium runtime (CEF) instead of the system webview.
    -h, --help            Show this help

${desktopStatus}
  Native requirements
    Native release builds use a prebuilt shell from GitHub Releases when available. A miss (404,
    offline, checksum mismatch, or source checkout) falls back to compiling the Rust native host from
    source. Debug builds always compile from source. Source builds need the Rust toolchain
    (https://rustup.rs) and, per target:
      mac       macOS host with Xcode command line tools
      linux     Linux host; --portable only (WebKitGTK does not enable WebGPU by default), with libx11-dev
      windows   Windows host with Visual Studio and its C++ workload, plus ATL for --portable;
                without --portable, another host cross-compiles with cargo-xwin and mingw-w64's windres
    Portable builds download CEF on first build, or use CEF_PATH when set.
`,
    preview: `
  shallot preview --target <platform> [dir]

  Launch an existing native desktop build. Web projects run \`bun run preview\`.
  The directory defaults to the current directory (.).

  Common examples
    bun run preview
    shallot preview --target mac
    shallot preview --target linux --portable

  Shallot options
    --target <platform>   windows, mac, linux
    --release             Launch the optimized native build
    --portable            Launch the build with its bundled Chromium runtime (CEF)
    -h, --help            Show this help

${desktopStatus}
  Native targets use the requirements documented by 'shallot build --help'.
`,
} as const;

export type CliArgs =
    | { kind: "create"; rest: string[] }
    | { kind: "share"; dir: string }
    | { kind: "publish"; target?: string; server?: string }
    | { kind: "skill" }
    | { kind: "version" }
    | { kind: "command-help"; command: keyof typeof commandUsage }
    | { kind: "unknown"; verb: string }
    | { kind: "usage"; exitCode: 0 | 1 }
    | {
          kind: "run";
          subcmd: "dev" | "build" | "preview";
          dir: string;
          target?: string;
          release: boolean;
          portable: boolean;
          headless: boolean;
          viteArgs: string[];
      };

const PROJECT_VERBS = ["dev", "build", "preview"] as const;
const TARGETS: readonly NativeTarget[] = ["windows", "mac", "linux"];

function isNativeTarget(target: string): target is NativeTarget {
    return (TARGETS as readonly string[]).includes(target);
}

/** Separate Shallot's target flags; preserve every Vite argument and its order. */
export function parseCliArgs(raw: string[]): CliArgs {
    const separator = raw.indexOf("--");
    const options = separator < 0 ? raw : raw.slice(0, separator);
    if (options.some((arg) => arg === "--help" || arg === "-h")) {
        const command = raw[0] === "help" ? options[1] : options[0];
        if (command === "create") return { kind: "create", rest: ["--help"] };
        if (command && Object.hasOwn(commandUsage, command))
            return { kind: "command-help", command: command as keyof typeof commandUsage };
        return { kind: "usage", exitCode: 0 };
    }
    if (raw[0] === "help") {
        if (raw.length > 2) throw new Error(`unexpected argument: ${raw[2]}`);
        const command = raw[1];
        if (!command) return { kind: "usage", exitCode: 0 };
        if (command === "create") return { kind: "create", rest: ["--help"] };
        if (Object.hasOwn(commandUsage, command))
            return { kind: "command-help", command: command as keyof typeof commandUsage };
        return { kind: "unknown", verb: command };
    }
    const verb = raw[0];
    if (verb === "--version" || verb === "-V" || verb === "--skill") {
        if (raw.length > 1) throw new Error(`${verb} takes no arguments`);
        return { kind: verb === "--skill" ? "skill" : "version" };
    }
    if (verb === "create") return { kind: "create", rest: raw.slice(1) };
    if (verb === "publish") {
        const parsed: Extract<CliArgs, { kind: "publish" }> = { kind: "publish" };
        for (let i = 1; i < raw.length; i++) {
            const [flag, inline] = raw[i]!.split(/=(.*)/s);
            if (flag !== "--target" && flag !== "--server")
                throw new Error("publish accepts only --target <name> and --server fly");
            const key = flag === "--target" ? "target" : "server";
            const value = inline ?? raw[++i];
            if (!value || value.startsWith("-") || parsed[key] !== undefined)
                throw new Error(
                    "publish accepts only --target <name> and --server fly, each once with a value",
                );
            parsed[key] = value;
        }
        return parsed;
    }
    if (verb === "share") {
        if (raw.length > 2 || raw[1]?.startsWith("-"))
            throw new Error("Use shallot share [dir] without other options");
        return { kind: "share", dir: raw[1] ?? "." };
    }
    const subcmd = PROJECT_VERBS.find((command) => command === verb);
    if (!subcmd) {
        if (!verb) return { kind: "usage", exitCode: 0 };
        if (verb.startsWith("-")) throw new Error(`unknown option: ${verb}`);
        return { kind: "unknown", verb };
    }
    let target: string | undefined;
    let release = false;
    let portable = false;
    let headless = false;
    const viteArgs: string[] = [];

    for (let i = subcmd ? 1 : 0; i < raw.length; i++) {
        const arg = raw[i];
        if (arg === "--") {
            viteArgs.push(...raw.slice(i));
            break;
        }
        if (arg === "--target") {
            const value = raw[i + 1];
            if (!value || value.startsWith("-")) throw new Error("--target requires a platform");
            target = value;
            i++;
        } else if (arg.startsWith("--target=")) {
            target = arg.slice("--target=".length);
            if (!target) throw new Error("--target requires a platform");
        } else if (arg === "--release") {
            release = true;
        } else if (arg === "--portable") {
            portable = true;
        } else if (arg === "--headless") {
            headless = true;
        } else {
            viteArgs.push(arg);
        }
    }

    // The leading positional is the project's working directory.
    const dir = viteArgs[0] && !viteArgs[0].startsWith("-") ? viteArgs.shift()! : ".";
    if (headless) {
        if (subcmd !== "dev") {
            throw new Error(
                `Headless does not support ${subcmd}; use \`shallot dev --headless [dir]\`.`,
            );
        }
        const extra =
            target !== undefined
                ? "--target"
                : portable
                  ? "--portable"
                  : release
                    ? "--release"
                    : viteArgs[0];
        if (extra !== undefined) {
            throw new Error(
                `Headless does not accept ${extra}; use \`shallot dev --headless [dir]\`.`,
            );
        }
    }
    if (subcmd === "dev" && release) throw new Error("--release is not supported by dev");
    if (subcmd === "preview" && viteArgs.length)
        throw new Error(`unexpected argument: ${viteArgs[0]}`);
    return { kind: "run", subcmd, dir, target, release, portable, headless, viteArgs };
}

function helpHint(raw: string[]): string {
    const command =
        raw[0] &&
        (raw[0] === "publish" ||
            raw[0] === "share" ||
            PROJECT_VERBS.some((verb) => verb === raw[0]))
            ? `shallot ${raw[0]}`
            : "shallot";
    return `See \`${command} --help\` for available options.`;
}

/** run the `shallot` CLI over argv (without the runtime and script) and exit with its status. */
export async function main(
    raw: string[],
    exit: (code: number) => never = process.exit,
): Promise<void> {
    let parsed: CliArgs;
    try {
        parsed = parseCliArgs(raw);
    } catch (e) {
        console.error(e instanceof Error ? e.message : String(e));
        console.error(helpHint(raw));
        exit(1);
    }

    if (parsed.kind === "usage") {
        console.log(usage);
        exit(parsed.exitCode);
    }
    if (parsed.kind === "command-help") {
        console.log(commandUsage[parsed.command]);
        exit(0);
    }
    if (parsed.kind === "version") {
        const { version } = JSON.parse(
            readFileSync(new URL("../../package.json", import.meta.url), "utf8"),
        );
        console.log(version);
        exit(0);
    }
    if (parsed.kind === "skill") {
        console.log(
            readFileSync(new URL("../../src/cli/skill.md", import.meta.url), "utf8").trimEnd(),
        );
        exit(0);
    }
    if (parsed.kind === "create") {
        const { runCreate } = await import("./create");
        exit(runCreate(parsed.rest));
    }
    if (parsed.kind === "unknown") {
        console.error(`unknown command: ${parsed.verb}`);
        console.error("See `shallot --help` for available commands.");
        exit(1);
    }

    if (parsed.kind === "publish") {
        try {
            const { publishProject } = await import("./publish");
            await publishProject(process.cwd(), parsed.target, parsed.server);
            exit(0);
        } catch (error) {
            console.error(error instanceof Error ? error.message : String(error));
            exit(1);
        }
    }

    if (parsed.kind === "share") {
        try {
            const { shareProject } = await import("./share");
            await shareProject(resolve(parsed.dir));
        } catch (error) {
            console.error(error instanceof Error ? error.message : String(error));
            exit(1);
        }
        exit(0);
    }
    const target = parsed.target;
    if (parsed.headless) {
        let status: number;
        try {
            const { runHeadless } = await import("./headless");
            status = await runHeadless(resolve(parsed.dir));
        } catch (error) {
            console.error(error instanceof Error ? error.message : String(error));
            exit(1);
        }
        exit(status);
    }
    if (!target || target === "web") {
        console.error(
            `For web, run \`bun run ${parsed.subcmd}\`; for desktop, rerun with \`--target mac|windows|linux\`${
                parsed.subcmd === "dev" ? "; without a window, with `--headless`" : ""
            }.`,
        );
        exit(1);
    }
    if (!isNativeTarget(target)) {
        console.error(`unknown target: ${target}`);
        console.error(`See \`shallot ${parsed.subcmd} --help\` for available targets and options.`);
        exit(1);
    }

    const hostDiagnostic = nativeHostDiagnostic(target);
    if (hostDiagnostic) {
        console.error(hostDiagnostic);
        exit(1);
    }

    const projectDir = resolve(parsed.dir);
    if (!statSync(projectDir, { throwIfNoEntry: false })?.isDirectory()) {
        console.error(`no project directory at ${projectDir}`);
        exit(1);
    }
    if (parsed.subcmd === "dev") {
        let viteCli: string;
        try {
            viteCli = resolveViteCli(projectDir);
        } catch (error) {
            console.error(error instanceof Error ? error.message : String(error));
            exit(1);
        }
        const status = await buildProject(projectDir, {
            target,
            release: false,
            portable: parsed.portable,
            dev: true,
        });
        if (status !== 0) exit(status);
        const server = await startViteDev(projectDir, parsed.viteArgs, viteCli);
        let appStatus: number;
        try {
            appStatus = await previewProject(projectDir, {
                target,
                portable: parsed.portable,
                devUrl: server.url,
            });
        } finally {
            await server.close();
        }
        exit(appStatus);
    }

    if (parsed.subcmd === "build") {
        exit(
            await buildProject(projectDir, {
                target,
                release: parsed.release,
                portable: parsed.portable,
                args: parsed.viteArgs,
            }),
        );
    }

    try {
        exit(
            await previewProject(projectDir, {
                target,
                release: parsed.release,
                portable: parsed.portable,
            }),
        );
    } catch (error) {
        if (!(error instanceof Error)) throw error;
        console.error(error.message);
        exit(1);
    }
}
