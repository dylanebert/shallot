import { afterEach, beforeEach, expect, type Mock, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import {
    existsSync,
    mkdirSync,
    mkdtempSync,
    readdirSync,
    readFileSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { extractTarGz, prebuiltCacheDir, sha256Hex, tryPrebuilt } from "./prebuilt";

const LINUX = "x86_64-unknown-linux-gnu";
const MAC = "aarch64-apple-darwin";
const WINDOWS = "x86_64-pc-windows-msvc";

let root = "";
let said: string[] = [];
let fetched: string[] = [];
/** What each release asset's address answers. */
let assets: Record<string, () => Response> = {};
let tar: Mock<typeof childProcess.execSync>;
let mocks: { mockRestore(): void }[] = [];
const cacheVariables = ["XDG_CACHE_HOME", "LOCALAPPDATA"] as const;
const environment = cacheVariables.map((name) => process.env[name]);

beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "shallot-prebuilt-"));
    for (const name of cacheVariables) process.env[name] = root;
    said = [];
    fetched = [];
    // An archive here is a JSON object of its files.
    tar = spyOn(childProcess, "execSync").mockImplementation(((
        command: string,
        { cwd }: { cwd: string },
    ) => {
        const [, flags, name] = command.match(/^tar (-\w+) "([^":]+)"$/)!;
        const files = JSON.parse(readFileSync(join(cwd, name!), "utf8")) as Record<string, string>;
        if (flags === "-tzf") return `${Object.keys(files).join("\n")}\n`;
        for (const [path, content] of Object.entries(files)) {
            mkdirSync(dirname(join(cwd, path)), { recursive: true });
            writeFileSync(join(cwd, path), content);
        }
        return "";
    }) as never);
    mocks = [
        tar,
        spyOn(console, "log").mockImplementation((line) => void said.push(line)),
        spyOn(globalThis, "fetch").mockImplementation((async (url: string) => {
            fetched.push(url);
            const answer = assets[url.slice(url.lastIndexOf("/") + 1)];
            if (!answer) return new Response("", { status: 404 });
            return answer();
        }) as never),
    ];
});
afterEach(() => {
    for (const mock of mocks) mock.mockRestore();
    cacheVariables.forEach((name, i) => {
        if (environment[i] === undefined) delete process.env[name];
        else process.env[name] = environment[i];
    });
    rmSync(root, { recursive: true, force: true });
});

/** Publishes an archive of `files` and its checksums. */
function publish(target: string, mode: string, files: object, hash?: string): void {
    const name = `shallot-native-${target}-${mode}.tar.gz`;
    const archive = JSON.stringify(files);
    const line = (sum: string, file: string) => `${sum}  ${file}`;
    const sums = [
        line("0".repeat(64), `other-${name}`),
        line(hash ?? sha256Hex(Buffer.from(archive)), name),
        line("1".repeat(64), "last"),
    ];
    assets = {
        [name]: () => new Response(archive),
        SHA256SUMS: () => new Response(sums.join("\n")),
    };
}

const binary = { "shallot-native": "shell", "./cef/libcef.so": "cef" };
const gone = () => {
    throw new TypeError("no route");
};

test("a published shell is downloaded once, checked, and then used from the cache", async () => {
    for (const [target, portable, files, result] of [
        [LINUX, false, binary, { binaryPath: "shallot-native" }],
        [LINUX, true, binary, { binaryPath: "shallot-native", cefDir: "cef" }],
        [
            WINDOWS,
            true,
            { "shallot-native.exe": "shell" },
            { binaryPath: "shallot-native.exe", cefDir: "cef" },
        ],
        [
            MAC,
            true,
            { "shallot-native": "shell", "shallot-helper": "helper" },
            { binaryPath: "shallot-native", cefDir: "", helperPath: "shallot-helper" },
        ],
    ] as const) {
        const mode = portable ? "portable" : "system";
        publish(target, mode, files);
        const cache = prebuiltCacheDir("1.2.3", target, mode);
        expect(cache).toBe(join(root, "shallot/prebuilt/1.2.3", `${target}-${mode}`));
        const want = Object.fromEntries(
            Object.entries(result).map(([key, path]) => [key, join(cache, path)]),
        );
        const release = "https://github.com/dylanebert/shallot/releases/download/v1.2.3";
        for (const [line, addresses] of [
            [
                "  prebuilt: downloaded + SHA256 verified",
                [`${release}/shallot-native-${target}-${mode}.tar.gz`, `${release}/SHA256SUMS`],
            ],
            ["  prebuilt: cache hit", []],
        ] as const) {
            expect(await tryPrebuilt(target, true, portable, "1.2.3")).toEqual(want as never);
            expect(said.splice(0)).toEqual([line]);
            expect(fetched.splice(0)).toEqual([...addresses]);
        }
        expect(readdirSync(cache)).not.toContain(`shallot-native-${target}-${mode}.tar.gz`);
    }
});

test("a debug build, and a source checkout, download nothing", async () => {
    publish(LINUX, "system", binary);
    expect(await tryPrebuilt(LINUX, false, false, "1.2.3")).toBeNull();
    expect(said).toEqual([]);
    expect(await tryPrebuilt(LINUX, true, false)).toBeNull();
    expect(said).toEqual([
        "  prebuilt: source checkout — prebuilts are keyed to published versions",
    ]);
    expect(fetched).toEqual([]);
});

test("whatever goes wrong is said, leaves nothing to be taken for a shell, and is tried again", async () => {
    const name = `shallot-native-${LINUX}-system.tar.gz`;
    const cache = () => prebuiltCacheDir("1.2.3", LINUX, "system");
    const broken = () => new Response(new ReadableStream({ start: (c) => c.error(new Error()) }));
    for (const [what, break_, reason] of [
        ["no release", () => delete assets[name], "no matching release for this version"],
        [
            "no sums",
            () => {
                assets.SHA256SUMS = () => new Response("unrelated  file");
            },
            "no matching release for this version",
        ],
        ["no network", () => (assets[name] = gone), "offline — could not reach GitHub"],
        ["a cut download", () => (assets[name] = broken), "offline — could not reach GitHub"],
        [
            "a failing host",
            () => (assets[name] = () => new Response("", { status: 503 })),
            "offline — could not reach GitHub",
        ],
        [
            "another hash",
            () => publish(LINUX, "system", binary, "2".repeat(64)),
            "checksum mismatch — archive may be corrupted",
        ],
        [
            "no shell in it",
            () => publish(LINUX, "system", { readme: "" }),
            "no matching release for this version",
        ],
        [
            "a path out of it",
            () => publish(LINUX, "system", { ...binary, "../../escaped": "" }),
            "extract failed — archive may be corrupt or disk full",
        ],
        [
            "an extraction cut short",
            () =>
                tar.mockImplementationOnce(((_: string, { cwd }: { cwd: string }) => {
                    writeFileSync(join(cwd, "shallot-native"), "half");
                    throw new Error("disk full");
                }) as never),
            "extract failed — archive may be corrupt or disk full",
        ],
        [
            "no room for the cache",
            () => {
                mkdirSync(dirname(cache()), { recursive: true });
                writeFileSync(cache(), "a file");
            },
            "cache error — could not write to cache dir",
        ],
    ] as [string, () => unknown, string][]) {
        publish(LINUX, "system", binary);
        break_();
        expect(await tryPrebuilt(LINUX, true, false, "1.2.3"), what).toBeNull();
        expect(said.splice(0), what).toEqual([`  prebuilt: ${reason}`]);
        expect(existsSync(join(cache(), "shallot-native")), what).toBe(false);
        expect(existsSync(join(root, "shallot/prebuilt/escaped")), what).toBe(false);
        publish(LINUX, "system", binary);
        expect(await tryPrebuilt(LINUX, true, false, "1.2.3"), what).not.toBeNull();
        said = [];
        rmSync(cache(), { recursive: true });
    }
});

test("a cache that lost its shell, or never finished filling, is filled again", async () => {
    publish(LINUX, "system", binary);
    for (const lost of ["shallot-native", ".complete"]) {
        const shell = (await tryPrebuilt(LINUX, true, false, "1.2.3"))!.binaryPath;
        rmSync(join(dirname(shell), lost));
        said = [];
        expect(await tryPrebuilt(LINUX, true, false, "1.2.3")).toEqual({ binaryPath: shell });
        expect(said).toEqual(["  prebuilt: downloaded + SHA256 verified"]);
        expect(readFileSync(shell, "utf8")).toBe("shell");
    }
});

test("an archive that names an absolute path is refused before anything is written", () => {
    const archive = join(root, "a.tar.gz");
    writeFileSync(archive, JSON.stringify({ "fine.txt": "", "/etc/passwd": "" }));
    expect(() => extractTarGz(archive, join(root, "out"))).toThrow(
        new Error("archive entry escapes dest dir: /etc/passwd"),
    );
    writeFileSync(join(root, "b.tar.gz"), JSON.stringify({ "fine.txt": "", "a/../../b": "" }));
    expect(() => extractTarGz(join(root, "b.tar.gz"), root)).toThrow(
        new Error("archive entry escapes dest dir: a/../../b"),
    );
    expect(existsSync(join(root, "fine.txt"))).toBe(false);
});
