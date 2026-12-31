import { afterAll, afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import { createHash } from "node:crypto";
import {
    existsSync,
    mkdirSync,
    mkdtempSync,
    readdirSync,
    readFileSync,
    rmSync,
    statSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import * as readline from "node:readline/promises";
import * as web from "../project";
import { publishProject } from "./publish";
import * as cloudflare from "./publish-cloudflare";
import { CLOUDFLARE_LOGIN_ARGS, type WranglerResult } from "./publish-cloudflare";
import { installDev } from "./publish-dependencies";
import { ensureFly, FLY_ARCHIVES, FLY_VERSION } from "./publish-fly";
import * as itch from "./publish-itch";
import { BUTLER_ARCHIVES, type ButlerResult, butlerPath, ensureButler } from "./publish-itch";
import * as verify from "./publish-verify";

const root = mkdtempSync(join(tmpdir(), "shallot-publish-setup-"));
afterAll(() => rmSync(root, { recursive: true, force: true }));
const env = process.env;
let said: string[] = [];
let stderr: { mockRestore(): void };
beforeEach(() => {
    said = [];
    process.env = { PATH: env.PATH, HOME: root, XDG_CACHE_HOME: mkdtempSync(join(root, "cache-")) };
    process.env.LOCALAPPDATA = process.env.XDG_CACHE_HOME;
    stderr = spyOn(process.stderr, "write").mockImplementation((text) => {
        said.push(String(text));
        return true;
    });
});
afterEach(() => {
    stderr.mockRestore();
    process.env = env;
});

/** What this file's `tar` unpacks to one file. */
const tarball = (_name: string, body: string): Buffer => Buffer.from(`tar:${body}`);

/** Extracts a {@link tarball} as flyctl's is asked to be. */
function untar(command: string, args: string[]) {
    const [flags, archive, into, directory, name] = args;
    expect([command, flags, into]).toEqual(["tar", "-xzf", "-C"]);
    const body = readFileSync(archive!, "utf8");
    if (!body.startsWith("tar:")) return { status: 1 };
    writeFileSync(join(directory!, name!), body.slice(4), { mode: 0o644 });
    return { status: 0 };
}

/** A zip of one stored file. */
function zip(name: string, body: string): Buffer {
    const local = Buffer.alloc(30);
    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50);
    central.writeUInt32LE(body.length, 20);
    central.writeUInt16LE(name.length, 28);
    central.writeUInt32LE((0o755 << 16) >>> 0, 38);
    const end = Buffer.alloc(22);
    end.writeUInt32LE(0x06054b50);
    end.writeUInt16LE(1, 10);
    local.writeUInt16LE(name.length, 26);
    const data = Buffer.concat([local, Buffer.from(name + body)]);
    end.writeUInt32LE(data.length, 16);
    return Buffer.concat([data, central, Buffer.from(name), end]);
}

for (const [tool, platform, archives, executable, pack] of [
    ["flyctl", "Linux_x86_64", FLY_ARCHIVES, "flyctl", tarball],
    ["flyctl", "Windows_x86_64", FLY_ARCHIVES, "flyctl.exe", zip],
    ["butler", "linux-amd64", BUTLER_ARCHIVES, "butler", zip],
] as const)
    test(`${tool} for ${platform} is fetched once, and an unfinished or refused fetch leaves nothing that runs`, async () => {
        const archive = pack(executable, "tool");
        const serve = (body: Buffer, status = 200) =>
            spyOn(globalThis, "fetch").mockImplementation(
                (async () =>
                    new Response(new Uint8Array(body), {
                        status,
                    })) as unknown as typeof globalThis.fetch,
            );
        const ensure = () => (tool === "flyctl" ? ensureFly(platform) : ensureButler(platform));
        const directory =
            tool === "flyctl"
                ? join(process.env.XDG_CACHE_HOME!, "shallot/flyctl", FLY_VERSION, platform)
                : dirname(butlerPath(platform));
        const pinned = archives[platform]!;
        const tar = spyOn(childProcess, "spawnSync").mockImplementation(
            untar as unknown as typeof childProcess.spawnSync,
        );
        let fetch = serve(archive, 503);
        try {
            await expect(ensure()).rejects.toThrow("503");
            fetch.mockRestore();
            fetch = serve(archive);
            await expect(ensure()).rejects.toThrow("SHA-256");
            expect(existsSync(dirname(directory))).toBe(false);

            // A pinned archive that does not extract is not installed either.
            archives[platform] = createHash("sha256").update("not an archive").digest("hex");
            fetch.mockRestore();
            fetch = serve(Buffer.from("not an archive"));
            await expect(ensure()).rejects.toThrow();
            if (existsSync(dirname(directory))) expect(readdirSync(dirname(directory))).toEqual([]);

            // An install that was cut short is replaced; two fetches at once agree on one install.
            mkdirSync(directory, { recursive: true });
            writeFileSync(join(directory, "stale"), "");
            archives[platform] = createHash("sha256").update(archive).digest("hex");
            fetch.mockRestore();
            fetch = serve(archive);
            const [path, same] = await Promise.all([ensure(), ensure()]);
            expect(path).toBe(join(directory, executable));
            expect(same).toBe(path!);
            expect(readFileSync(path!, "utf8")).toBe("tool");
            if (process.platform !== "win32") expect(statSync(path!).mode & 0o777).toBe(0o755);
            expect(readdirSync(directory).sort()).toEqual([".complete", executable]);
            expect(readdirSync(dirname(directory))).toHaveLength(1);
            expect(fetch).toHaveBeenCalledTimes(2);
            expect(await ensure()).toBe(path!);
            expect(fetch).toHaveBeenCalledTimes(2);
        } finally {
            fetch.mockRestore();
            tar.mockRestore();
            archives[platform] = pinned;
        }
    });

test("a platform without a flyctl build is refused before any fetch", async () => {
    await expect(ensureFly("Plan9_mips")).rejects.toThrow(
        "Unsupported flyctl platform: Plan9_mips",
    );
});

test("a failed install shows the package manager's output and stops", () => {
    const project = mkdtempSync(join(root, "install-"));
    writeFileSync(join(project, "bun.lock"), "{}");
    const spawn = spyOn(childProcess, "spawnSync").mockReturnValue({
        status: 1,
        stdout: "resolving",
        stderr: "no network",
    } as ReturnType<typeof childProcess.spawnSync>);
    try {
        expect(() => installDev(project, "wrangler@1.0.0")).toThrow(
            "Could not install wrangler@1.0.0.",
        );
        expect(said.join("")).toMatch(/resolving no network/);
        spawn.mockReturnValue({ error: new Error("spawn bun ENOENT") } as never);
        expect(() => installDev(project, "wrangler@1.0.0")).toThrow("spawn bun ENOENT");
    } finally {
        spawn.mockRestore();
    }
});

const A = { id: "a".repeat(32), name: "studio" };
const B = { id: "b".repeat(32), name: "home" };

/** A person's first Cloudflare publish from a terminal, up to its build. */
async function terminal(
    whoami: object[],
    typed: string[],
    { login = 0, taken = [] as string[] } = {},
) {
    const project = mkdtempSync(join(root, "game-"));
    writeFileSync(join(project, "package.json"), JSON.stringify({ name: "@me/My_Game" }));
    const ran: string[][] = [];
    const deployed: string[] = [];
    const asked: string[] = [];
    const tty = [process.stdin.isTTY, process.stdout.isTTY] as const;
    process.stdin.isTTY = process.stdout.isTTY = true;
    const answer = (status: number, stdout: unknown = "", entries: object[] = []) =>
        ({ status, stdout: JSON.stringify(stdout), stderr: "", entries }) as WranglerResult;
    const mocks = [
        spyOn(cloudflare, "resolveWrangler").mockReturnValue("wrangler"),
        spyOn(cloudflare, "runWrangler").mockImplementation((_cwd, _cli, args, _out, open) => {
            const [verb] = args;
            const { name } = JSON.parse(readFileSync(args[args.indexOf("--config") + 1]!, "utf8"));
            ran.push(args.slice(0, args.indexOf("--config")));
            if (verb === "whoami") return answer(0, whoami.shift());
            expect(open).toBe(verb !== "versions");
            if (verb === "login") return answer(login);
            if (verb === "versions")
                return taken.includes(name)
                    ? answer(0, [])
                    : answer(1, "", [{ type: "command-failed", code: 10007 }]);
            deployed.push(name);
            return answer(1);
        }),
        spyOn(verify, "resolveProjectPlaywright").mockReturnValue("playwright"),
        spyOn(web, "buildWeb").mockImplementation(async (_project, options) => {
            mkdirSync(options!.outDir!);
            writeFileSync(join(options!.outDir!, "index.html"), "");
        }),
        spyOn(readline, "createInterface").mockImplementation((() => ({
            question: async (question: string) => {
                asked.push(question);
                return typed.shift() ?? "";
            },
            close() {},
        })) as unknown as typeof readline.createInterface),
    ];
    try {
        const failure = await publishProject(project).then(
            () => "",
            (error: Error) => error.message,
        );
        return { failure, ran, asked, deployed };
    } finally {
        for (const mock of mocks) mock.mockRestore();
        [process.stdin.isTTY, process.stdout.isTTY] = tty;
    }
}

test("a terminal publish logs in, asks which account and name, and asks again for a taken name", async () => {
    const run = await terminal(
        [{ loggedIn: false }, { loggedIn: true, accounts: [A, B] }],
        [B.id, "", "other"],
        { taken: ["my-game"] },
    );
    expect(run.failure).toContain("Wrangler deploy failed");
    expect(run.asked).toEqual([
        "Cloudflare account id: ",
        "Worker name [my-game]: ",
        "Choose another Worker name: ",
    ]);
    expect(run.deployed).toEqual(["other"]);
    expect(run.ran).toContainEqual([...CLOUDFLARE_LOGIN_ARGS]);
    expect(said.join("")).toContain("Using Cloudflare account home");
    expect(said.join("")).toContain('Worker "my-game" already exists in account');
});

test("a terminal publish stops at a failed login, a foreign account or an invalid name", async () => {
    const out = { loggedIn: false };
    expect((await terminal([out], [], { login: 1 })).failure).toBe("Wrangler login failed.");
    expect((await terminal([out, out], [])).failure).toContain("did not report a login");
    const both = { loggedIn: true, accounts: [A, B] };
    expect((await terminal([both], ["c".repeat(32)])).failure).toContain("is not accessible");
    const one = { loggedIn: true, accounts: [A] };
    expect((await terminal([one], ["Bad Name"])).failure).toContain(
        'Invalid Worker name "Bad Name"',
    );
    const renamed = await terminal([one], ["", "Bad Name"], { taken: ["my-game"] });
    expect(renamed.failure).toContain('Invalid Worker name "Bad Name"');
    expect(renamed.deployed).toEqual([]);
    process.env.SSH_CONNECTION = "10.0.0.1";
    const remote = await terminal([out], [], { login: 1 });
    expect(remote.ran.at(-1)).toEqual([...CLOUDFLARE_LOGIN_ARGS, "--device"]);
});

test("a first itch.io publish from a terminal asks for the page's project and logs in once", async () => {
    const answers = (message?: string): ButlerResult =>
        message
            ? { status: 1, stderr: "", entries: [{ type: "error", message }] }
            : {
                  status: 0,
                  stderr: "",
                  entries: [{ type: "result", value: { channels: [] } }],
              };
    const missing = "No credentials and stdin is not a terminal";
    const tty = [process.stdin.isTTY, process.stdout.isTTY] as const;
    process.stdin.isTTY = process.stdout.isTTY = true;
    const typed = spyOn(readline, "createInterface");
    const butler = spyOn(itch, "runButler");
    const mocks = [
        typed,
        butler,
        spyOn(itch, "ensureButler").mockResolvedValue("butler"),
        spyOn(verify, "resolveProjectPlaywright").mockReturnValue("playwright"),
        spyOn(web, "buildWeb").mockRejectedValue(new Error("build reached")),
    ];
    try {
        for (const [name, replies, login, failure, ran] of [
            ["me/game", [answers()], 0, "build reached", ["status"]],
            [
                "me/game",
                [answers(missing), answers()],
                0,
                "build reached",
                ["status", "login", "status"],
            ],
            ["me/game", [answers(missing)], 1, "butler login failed", ["status", "login"]],
            ["me/game", [answers("invalid game")], 0, "no project me/game", ["status"]],
            ["game", [], 0, 'Invalid itch.io project "game"', []],
        ] as const) {
            const project = mkdtempSync(join(root, "itch-"));
            writeFileSync(join(project, "package.json"), "{}");
            const pending = [...replies];
            typed.mockReturnValue({ question: async () => name, close() {} } as never);
            butler.mockClear();
            butler.mockImplementation((_butler, [verb], options) => {
                expect(!!options?.terminal).toBe(verb === "login");
                return verb === "login" ? { ...answers(), status: login } : pending.shift()!;
            });
            await expect(publishProject(project, "itch")).rejects.toThrow(failure);
            expect(butler.mock.calls.map(([, [verb]]) => verb!)).toEqual([...ran]);
        }
    } finally {
        for (const mock of mocks) mock.mockRestore();
        [process.stdin.isTTY, process.stdout.isTTY] = tty;
    }
});
