import { afterAll, beforeAll, expect, spyOn, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expectError } from "../../scripts/test-console";
import { contentType, resolveAssetPath } from "./assets";
import { requireBackend } from "./floor";

let root = "";
beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), "shallot-assets-"));
    mkdirSync(join(root, "site/models"), { recursive: true });
    mkdirSync(join(root, "site-private"));
    for (const file of ["site/a b.png", "site/models/tree.glb", "site-private/key", "secret"])
        writeFileSync(join(root, file), "");
});
afterAll(() => rmSync(root, { recursive: true, force: true }));

test("a path names a file inside its directory or nothing, however it climbs", () => {
    const site = join(root, "site");
    for (const [path, want] of [
        ["/a b.png", "a b.png"],
        ["/models/tree.glb", "models/tree.glb"],
        ["/models/../a b.png", "a b.png"],
        ["/", null],
        ["/models", null],
        ["/gone.png", null],
        ["/../secret", null],
        ["/models/../../secret", null],
        // Its name begins with the directory's own.
        ["/../site-private/key", null],
    ] as const)
        expect(resolveAssetPath(site, path), path).toBe(want && join(site, want));
});

test("a file's type follows its last extension, in any case", () => {
    for (const [path, type] of [
        ["icon.svg", "image/svg+xml"],
        ["a.b/PHOTO.JPG", "image/jpeg"],
        ["kernel.wasm", "application/wasm"],
        ["tree.glb", "model/gltf-binary"],
        ["notes.unknown", undefined],
        ["LICENSE", undefined],
    ] as const)
        expect(contentType(path), path).toEqual(type as string);
});

test("only Linux's system webview is refused, before anything is built", () => {
    const exit = spyOn(process, "exit").mockImplementation((code) => {
        throw new Error(`exit ${code}`);
    });
    try {
        for (const [target, portable] of [
            ["linux", true],
            ["mac", false],
            ["windows", false],
        ] as const)
            requireBackend(target, portable);
        expectError(/^ {2}Cannot build linux without --portable: its system webview has no usable WebGPU\.$/);
        expectError(/^ {2}Rebuild with --portable for the bundled Chromium runtime\.$/);
        expect(() => requireBackend("linux", false)).toThrow(new Error("exit 1"));
    } finally {
        exit.mockRestore();
    }
});
