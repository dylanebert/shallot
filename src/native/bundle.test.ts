import { afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import * as childProcess from "node:child_process";
import {
    copyFileSync,
    cpSync,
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
import { dirname, join, resolve } from "node:path";
import { normalizePath } from "../project";
import { bundleNativeLinux, bundleNativeMac, bundleNativeWindows } from "./index";
import * as prebuilts from "./prebuilt";

const PACKAGE = resolve(import.meta.dir, "../..");
const standardIcon = readFileSync(join(PACKAGE, "assets/icon-1024.png"));
const shippedIco = readFileSync(join(PACKAGE, "crates/native/icon.ico"));
const FRAMEWORK = "Chromium Embedded Framework";

const platforms = {
    linux: { bundle: bundleNativeLinux, target: "x86_64-unknown-linux-gnu" },
    mac: { bundle: bundleNativeMac, target: "aarch64-apple-darwin" },
    windows: { bundle: bundleNativeWindows, target: "x86_64-pc-windows-msvc" },
};
type Platform = keyof typeof platforms;
const names = Object.keys(platforms) as Platform[];

let root = "";
let project = "";
let output = "";
let commands: string[] = [];
let asked: unknown[][] = [];
/** Whether a prebuilt shell is found; without one the bundler turns to Cargo, which these tests stop. */
let found = true;
let cargo: { command: string; env: NodeJS.ProcessEnv } | undefined;
let errors: string[] = [];
let mocks: { mockRestore(): void }[] = [];
const swiftshader = process.env.SHALLOT_DROP_SWIFTSHADER;

function put(path: string, content: string | Buffer = path): string {
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, content);
    return path;
}

/** Every file under `directory`, by its path from there, in order. */
function tree(directory: string): string[] {
    return Array.from(readdirSync(directory, { recursive: true, encoding: "utf8" }), normalizePath)
        .filter((path) => statSync(join(directory, path)).isFile())
        .sort();
}

/** Mac's tools, as far as a bundle sees them: each leaves a copy where it is told to. */
function macTool(command: string): void {
    const paths = [...command.matchAll(/"([^"]+)"/g)].map(([, path]) => path!);
    const [from, to] = [paths[0]!, paths.at(-1)!];
    commands.push(
        command
            .replaceAll(root, "")
            .replace(/"[^"]*\/app\.app\/Contents/g, '"Contents')
            .split(' "')[0]!,
    );
    if (command.startsWith("ditto")) cpSync(from, to, { recursive: true });
    if (command.startsWith("sips") && paths.length > 1) copyFileSync(from, to);
    if (command.startsWith("iconutil")) copyFileSync(join(from, "icon_16x16.png"), to);
}

beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), "shallot-bundle-"));
    project = join(root, "game");
    output = join(root, "out");
    commands = [];
    asked = [];
    found = true;
    cargo = undefined;
    errors = [];
    delete process.env.SHALLOT_DROP_SWIFTSHADER;
    for (const path of ["index.html", "assets/main.js"]) put(join(project, "dist", path));
    put(join(output, "stale"));
    const shell = join(root, "shell");
    const cef = join(root, "cef");
    put(join(shell, "shallot-native"), "shell");
    put(join(shell, "shallot-helper"), "helper");
    for (const name of [
        ...["libcef.so", "libEGL.so", "chrome-sandbox", "libvk_swiftshader.so"],
        ...["libcef.dll", "libEGL.dll", "vk_swiftshader.dll", "vk_swiftshader_icd.json"],
        ...["icudtl.dat", "resources.pak", "locales/en-US.pak", "locales/fr.pak"],
        ...["swiftshader/libGLESv2.so", "LICENSE.txt"],
        ...[FRAMEWORK, "Resources/resources.pak", "Resources/en.lproj/locale.pak"].map(
            (path) => `${FRAMEWORK}.framework/${path}`,
        ),
        ...["Resources/fr.lproj/locale.pak", "Resources/locales/fr.pak"].map(
            (path) => `${FRAMEWORK}.framework/${path}`,
        ),
        `${FRAMEWORK}.framework/Resources/locales/en-US.pak`,
    ])
        put(join(cef, name));
    mocks = [
        spyOn(console, "log").mockImplementation(() => {}),
        spyOn(console, "error").mockImplementation((line) => void errors.push(line)),
        spyOn(process, "exit").mockImplementation((code) => {
            throw new Error(`exit ${code}`);
        }),
        spyOn(prebuilts, "tryPrebuilt").mockImplementation(async (...args) => {
            asked.push(args);
            if (!found) return null;
            return {
                binaryPath: join(shell, "shallot-native"),
                ...(args[2] && { cefDir: cef, helperPath: join(shell, "shallot-helper") }),
            };
        }),
        spyOn(childProcess, "execSync").mockImplementation(((
            command: string,
            options: { env: NodeJS.ProcessEnv },
        ) => {
            if (!command.startsWith("cargo")) return macTool(command);
            cargo = { command, env: options.env };
            throw new Error("cargo");
        }) as never),
    ];
});
afterEach(() => {
    for (const mock of mocks) mock.mockRestore();
    if (swiftshader === undefined) delete process.env.SHALLOT_DROP_SWIFTSHADER;
    else process.env.SHALLOT_DROP_SWIFTSHADER = swiftshader;
    rmSync(root, { recursive: true, force: true });
});

const site = ["assets/main.js", "icon.png", "index.html"];
/** What each platform's bundle holds besides its page. */
function shellFiles(platform: Platform, portable: boolean, swift: boolean): string[] {
    if (platform === "windows")
        return [
            "game.exe",
            ...(portable
                ? ["icudtl.dat", "libEGL.dll", "libcef.dll", "locales/en-US.pak", "resources.pak"]
                : []),
            ...(portable && swift ? ["vk_swiftshader.dll", "vk_swiftshader_icd.json"] : []),
        ];
    if (platform === "linux")
        return [
            "game",
            ...(portable
                ? [
                      ...["chrome-sandbox", "icudtl.dat", "libEGL.so", "libcef.so"],
                      ...["locales/en-US.pak", "resources.pak"],
                      ...(swift ? ["libvk_swiftshader.so", "swiftshader/libGLESv2.so"] : []),
                  ].map((path) => `cef/${path}`)
                : []),
        ];
    const contents = ["Info.plist", "MacOS/game", "Resources/app.icns"];
    if (portable) {
        for (const suffix of ["", " (GPU)", " (Renderer)", " (Plugin)", " (Alerts)"]) {
            const helper = `game Helper${suffix}`;
            contents.push(
                `Frameworks/${helper}.app/Contents/Info.plist`,
                `Frameworks/${helper}.app/Contents/MacOS/${helper}`,
            );
        }
        for (const path of [
            FRAMEWORK,
            "Resources/en.lproj/locale.pak",
            "Resources/locales/en-US.pak",
            "Resources/resources.pak",
        ])
            contents.push(`Frameworks/${FRAMEWORK}.framework/${path}`);
    }
    return contents.map((path) => `game.app/Contents/${path}`);
}
const pageOf = (platform: Platform) =>
    platform === "mac" ? "game.app/Contents/Resources/dist" : "dist";

test("a bundle replaces the last one with its shell, its runtime, and its page or a dev build's icon alone", async () => {
    for (const platform of names)
        for (const portable of [false, true])
            for (const [release, dev] of [
                [false, false],
                [true, false],
                [false, true],
            ] as const)
                for (const swift of portable ? [true, false] : [true]) {
                    const label = `${platform} ${portable} ${release} ${dev} ${swift}`;
                    if (!swift) process.env.SHALLOT_DROP_SWIFTSHADER = "1";
                    else delete process.env.SHALLOT_DROP_SWIFTSHADER;
                    await platforms[platform].bundle(project, output, { release, portable, dev });
                    const page = pageOf(platform);
                    expect(tree(output), label).toEqual(
                        [
                            ...shellFiles(platform, portable, swift),
                            ...(dev ? ["icon.png"] : site).map((path) => `${page}/${path}`),
                        ].sort(),
                    );
                    expect(asked.pop(), label).toEqual([
                        platforms[platform].target,
                        release,
                        portable,
                    ]);
                    const shell = shellFiles(platform, portable, swift).find((path) =>
                        /(^|\/)game(\.exe)?$/.test(path),
                    )!;
                    expect(readFileSync(join(output, shell), "utf8"), label).toBe("shell");
                    if (platform !== "windows" && process.platform !== "win32")
                        expect(statSync(join(output, shell)).mode & 0o111, label).toBe(0o111);
                    if (platform === "mac" && portable) {
                        const helper = `game.app/Contents/Frameworks/game Helper (GPU).app/Contents`;
                        const read = (path: string) =>
                            readFileSync(join(output, helper, path), "utf8");
                        expect(read("MacOS/game Helper (GPU)")).toBe("helper");
                        expect(read("Info.plist")).toContain("<string>game Helper (GPU)</string>");
                        expect(read("Info.plist")).toContain("<key>LSUIElement</key>");
                    }
                }
});

test("a Mac bundle is trimmed and filled before it is signed, whole when it nests a framework", async () => {
    const strip = 'strip -x -S "';
    for (const [portable, release, want] of [
        [false, true, ["codesign --force --sign -"]],
        [true, false, ["ditto", "codesign --force --deep --sign -"]],
        [true, true, ["ditto", strip.slice(0, -2), "codesign --force --deep --sign -"]],
    ] as const) {
        commands = [];
        await bundleNativeMac(project, output, { release, portable });
        expect(commands.filter((command) => !/^(sips|iconutil)/.test(command))).toEqual([...want]);
    }
});

test("a game's own icon reaches its page and its Mac app, from public in dev and dist otherwise", async () => {
    const own = Buffer.from("own icon");
    const built = Buffer.from("built icon");
    for (const custom of [false, true])
        for (const platform of names)
            for (const dev of [false, true]) {
                const label = `${platform} ${custom} ${dev}`;
                const inDist = join(project, "dist/icon.png");
                rmSync(inDist, { force: true });
                if (custom) {
                    put(join(project, "public/icon.png"), own);
                    put(inDist, built);
                }
                await platforms[platform].bundle(project, output, { dev });
                const want = custom ? (dev ? own : built) : standardIcon;
                const got = readFileSync(join(output, pageOf(platform), "icon.png"));
                expect(got.equals(want), label).toBe(true);
                if (platform === "mac") {
                    const app = readFileSync(join(output, "game.app/Contents/Resources/app.icns"));
                    expect(app.equals(want), label).toBe(true);
                }
                // Mac's icon passes through a copy beside it.
                expect(existsSync(join(project, "dist/icon.png.mac.png")), label).toBe(false);
            }
});

test("a project without its built page is refused before anything is compiled or replaced, except in dev", async () => {
    for (const platform of names) {
        for (const [missing, message] of [
            ["dist/index.html", "  vite build produced no dist/index.html"],
            ["dist", "  vite build produced no dist/ directory"],
        ] as const) {
            rmSync(join(project, missing), { recursive: true });
            await expect(platforms[platform].bundle(project, output, {})).rejects.toThrow(
                new Error("exit 1"),
            );
            expect(errors.splice(0)).toEqual([message]);
        }
        expect(asked).toEqual([]);
        expect(tree(output)).toEqual(["stale"]);
        await platforms[platform].bundle(project, output, { dev: true });
        expect(existsSync(join(project, "dist"))).toBe(false);
        asked = [];
        rmSync(output, { recursive: true });
        put(join(output, "stale"));
        for (const path of ["index.html", "assets/main.js"]) put(join(project, "dist", path));
    }
});

test("without a prebuilt shell Cargo builds one, baking in the page only for a release", async () => {
    found = false;
    for (const platform of names)
        for (const release of [false, true]) {
            const host = process.platform === "win32" || platform !== "windows";
            await expect(platforms[platform].bundle(project, output, { release })).rejects.toThrow(
                new Error("cargo"),
            );
            const { command, env } = cargo!;
            expect(command).toBe(
                `cargo ${host ? "" : "xwin "}build --target ${platforms[platform].target}${release ? " --release" : ""} --message-format=json-render-diagnostics`,
            );
            expect(env.SHALLOT_DIST).toBe(release ? join(project, "dist") : undefined);
            expect(env.SHALLOT_ICON_ICO).toBe("");
            expect(env.CARGO_TARGET_DIR).toEndWith("target");
            expect(env.PATH).toBe(process.env.PATH);
        }
    expect(tree(output)).toEqual(["stale"]);
});

test("a Windows icon of the game's own needs a source build, the standard one does not, and a broken one is refused", async () => {
    const path = join(project, "public/icon.ico");
    for (const release of [false, true]) {
        put(path, shippedIco);
        await bundleNativeWindows(project, output, { release });
        expect(asked).toHaveLength(1);
        put(path, Buffer.concat([shippedIco, Buffer.from("own")]));
        await expect(bundleNativeWindows(project, output, { release })).rejects.toThrow("cargo");
        expect(cargo!.env.SHALLOT_ICON_ICO).toBe(path);
        expect(asked.splice(0)).toHaveLength(1);
    }
    const header = (...words: number[]) => {
        const bytes = Buffer.alloc(22);
        words.forEach((word, i) => void bytes.writeUInt16LE(word, i * 2));
        return bytes;
    };
    for (const bytes of [
        Buffer.from("bad"),
        header(0, 1, 1).subarray(0, 21),
        header(1, 1, 1),
        header(0, 2, 1),
        header(0, 1, 0),
    ]) {
        put(path, bytes);
        await expect(bundleNativeWindows(project, output, {})).rejects.toThrow(
            new Error(`invalid Windows icon: ${path}; supply an ICO file`),
        );
    }
    expect(asked).toEqual([]);
});
