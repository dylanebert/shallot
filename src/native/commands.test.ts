import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import {
    cargoBuildEnvironment,
    cargoTarget,
    isStaleLocaleEntry,
    macHelperBin,
    macInfoPlist,
    missingCrateDiagnostic,
    nativeOutDir,
    resolveCargoInvocation,
} from "./index";
import { cargoRuntimeDir, requireRuntimeDir } from "./provenance.js";

const WINDOWS = "x86_64-pc-windows-msvc";
const LINUX = "x86_64-unknown-linux-gnu";
const portable = ["--no-default-features", "--features", "portable"];

test("each target and host selects one Cargo command, and only its own toolchain's linker", () => {
    for (const [target, release, bundled, wsl, host, kind, flags] of [
        [LINUX, false, false, false, "linux", "native", []],
        [LINUX, true, true, false, "linux", "native", [...portable, "--release"]],
        [WINDOWS, true, false, false, "win32", "native", ["--release"]],
        [WINDOWS, false, true, false, "win32", "native", portable],
        [WINDOWS, false, false, false, "darwin", "xwin", []],
        [WINDOWS, false, false, true, "linux", "xwin", []],
        [WINDOWS, true, true, true, "linux", "devshell", [...portable, "--release"]],
    ] as const) {
        const invocation = resolveCargoInvocation(target, release, bundled, wsl, host);
        expect(invocation, `${target} on ${host}`).toEqual({
            kind,
            flags: ["--target", target, ...flags],
        });
        expect(cargoBuildEnvironment(target, invocation, { PATH: "/bin" })).toEqual({
            PATH: "/bin",
            ...(target === WINDOWS &&
                kind === "native" && {
                    CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER: "link.exe",
                }),
        });
    }
    expect(() => resolveCargoInvocation(WINDOWS, true, true, false, "darwin")).toThrow(
        new Error(
            "Compiling the portable Windows shell needs a Windows host with Visual Studio, its C++ workload and ATL. Another host can only use the prebuilt shell of a published version, with --release.",
        ),
    );
});

test("each profile, backend and dev shell has its own place", () => {
    const places = [false, true].flatMap((release) =>
        [false, true].flatMap((bundled) =>
            [false, true].map((dev) => nativeOutDir("/game", "mac", release, bundled, dev)),
        ),
    );
    expect(places).toEqual(
        [
            "debug-system",
            "debug-system-dev",
            "debug-portable",
            "debug-portable-dev",
            "release-system",
            "release-system-dev",
            "release-portable",
            "release-portable-dev",
        ].map((name) => resolve("/game/build/mac", name)),
    );
    expect(cargoTarget(LINUX, false, "/t")).toBe(resolve("/t", LINUX, "debug/shallot-native"));
    expect(cargoTarget(WINDOWS, true, "/t")).toBe(
        resolve("/t", WINDOWS, "release/shallot-native.exe"),
    );
    expect(macHelperBin(true)).toEndWith(join("aarch64-apple-darwin", "release/shallot-helper"));
    expect(macHelperBin(false)).toEndWith(join("aarch64-apple-darwin", "debug/shallot-helper"));
});

test("a bundle's property list names it, whatever its directory is called, and marks a helper", () => {
    const keys = (plist: string): Record<string, string | true> =>
        Object.fromEntries(
            [...plist.matchAll(/<key>(\w+)<\/key>\s*(?:<string>(.*?)<\/string>|<true\/>)/g)].map(
                ([, key, value]) => [key!, value ?? true],
            ),
        );
    const names = { executable: "a & <b>", bundleName: "a & <b>", identifier: "com.a & <b>" };
    const own: Record<string, string | true> = {
        CFBundleExecutable: "a &amp; &lt;b>",
        CFBundleIdentifier: "com.a &amp; &lt;b>",
        CFBundleName: "a &amp; &lt;b>",
        CFBundleVersion: "1.0",
        CFBundlePackageType: "APPL",
        NSHighResolutionCapable: true,
        NSSupportsAutomaticGraphicsSwitching: true,
        LSMinimumSystemVersion: "11.0",
    };
    expect(keys(macInfoPlist({ ...names, helper: false, icon: true }))).toEqual({
        ...own,
        CFBundleIconFile: "app",
    });
    expect(keys(macInfoPlist({ ...names, helper: true, icon: false }))).toEqual({
        ...own,
        LSUIElement: true,
    });
});

test("only other languages' files are stale in a copied CEF framework", () => {
    const entries = ["en.lproj", "en_US.lproj", "fr.lproj", "en-US.pak", "fr.pak", "icudtl.dat"];
    const stale = (scope: "bundle" | "locales") =>
        entries.filter((entry) => isStaleLocaleEntry(entry, scope));
    expect(stale("bundle")).toEqual(["fr.lproj"]);
    expect(stale("locales")).toEqual(["fr.lproj", "fr.pak"]);
});

let root = "";
beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), "shallot-native-commands-"));
    for (const name of ["first", "second"]) {
        mkdirSync(join(root, name));
        writeFileSync(join(root, name, "libcef.so"), "");
    }
});
afterAll(() => rmSync(root, { recursive: true, force: true }));

test("the runtime is the one the shell's own build script last named, if it is there", () => {
    const ran = (
        path: string,
        { id = "shallot-native@0.1", reason = "build-script-executed" } = {},
    ) =>
        JSON.stringify({
            reason,
            ["package_id"]: id,
            env: [
                ["OTHER", join(root, "first")],
                ["SHALLOT_CEF_DIR", path],
            ],
        });
    const first = join(root, "first");
    const second = join(root, "second");
    const none = JSON.stringify({
        reason: "build-script-executed",
        ["package_id"]: "shallot-native",
    });
    for (const [lines, want] of [
        [[], null],
        [["   Compiling", "{not json", none, ran(first)], first],
        [[ran(first), ran(second)], second],
        [[ran(first), ran(join(root, "gone"))], first],
        [[ran(first), ran(second, { id: "cef-dll-sys" })], first],
        [[ran(first), ran(second, { reason: "compiler-artifact" })], first],
    ] as const) {
        expect(cargoRuntimeDir(lines.join("\n"), "libcef.so")).toBe(want);
        expect(cargoRuntimeDir(lines.join("\r\n"), "libcef.so")).toBe(want);
    }
    expect(cargoRuntimeDir(ran(first), "libcef.dll")).toBeNull();
    expect(
        cargoRuntimeDir(ran("C:\\cef"), "libcef.so", (path) => (path === "C:\\cef" ? first : path)),
    ).toBe(first);
    expect(requireRuntimeDir(first, "libcef.so")).toBe(first);
    for (const path of [null, undefined, join(root, "gone")])
        expect(() => requireRuntimeDir(path, "libcef.so")).toThrow(
            new Error("selected native build has no CEF runtime provenance containing libcef.so"),
        );
    expect(missingCrateDiagnostic(root)).toBeNull();
    expect(missingCrateDiagnostic(join(root, "gone"))).toStartWith(
        `no crates/native crate found at ${join(root, "gone")}.`,
    );
});
