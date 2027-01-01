import { expect, test } from "bun:test";
import { resolve } from "node:path";

const ROOT = resolve(import.meta.dir, "..");
const BUILTINS = /^(?:node:|bun:|fs$|path$|os$|child_process$)/;

function checkBuild(result: Awaited<ReturnType<typeof Bun.build>>, label: string) {
    if (!result.success || result.metafile === undefined) {
        throw new Error(`${label} bundle failed:\n${result.logs.map(String).join("\n")}`);
    }
    return result.metafile;
}

function edgesOf(metafile: { inputs: Record<string, { imports: { path: string }[] }> }) {
    return Object.values(metafile.inputs).flatMap((input) =>
        input.imports.map((edge) => edge.path),
    );
}

test("browser exports load without Bun- or Node-only modules", async () => {
    const result = await Bun.build({
        entrypoints: [resolve(ROOT, "scripts/capture-page.ts")],
        target: "browser",
        format: "esm",
        outdir: resolve(ROOT, ".artifacts/entry-browser"),
        metafile: true,
    });
    const metafile = checkBuild(result, "browser capture");
    expect(edgesOf(metafile).filter((path) => BUILTINS.test(path))).toEqual([]);
    expect(Object.keys(metafile.inputs).some((path) => /(?:playwright|webgpu)/.test(path))).toBe(
        false,
    );
});

test("Bun engine exports load without Node-only modules or project tooling", async () => {
    const result = await Bun.build({
        entrypoints: [resolve(ROOT, "scripts/bun-engine-entry.ts")],
        target: "bun",
        outdir: resolve(ROOT, ".artifacts/entry-bun"),
        metafile: true,
    });
    const metafile = checkBuild(result, "Bun engine");
    expect(
        edgesOf(metafile).filter((path) => /^(?:node:|fs$|path$|os$|child_process$)/.test(path)),
    ).toEqual([]);
    expect(Object.keys(metafile.inputs).some((path) => path.includes("src/project/"))).toBe(false);
});

for (const [target, hasLoading] of [
    ["browser", true],
    ["bun", false],
] as const) {
    test(`minimal's ${target} bundle ${hasLoading ? "includes" : "omits"} the built-in loading screen`, async () => {
        const result = await Bun.build({
            entrypoints: [resolve(ROOT, "examples/minimal/src/main.ts")],
            target,
            metafile: true,
            throw: false,
        });
        const metafile = checkBuild(result, `${target} minimal`);
        const loadingInputs = Object.keys(metafile.inputs).filter((path) =>
            path.includes("src/dom/loading/"),
        );
        if (hasLoading) expect(loadingInputs).toContain("src/dom/loading/index.ts");
        else expect(loadingInputs).toEqual([]);
        const code = await result.outputs[0].text();
        expect(code.includes("data-shallot-loading")).toBe(hasLoading);
    });
}

test("Node project tooling stays outside the browser and Bun engine graph", async () => {
    const result = await Bun.build({
        entrypoints: [
            resolve(ROOT, "src/project/vite.js"),
            resolve(ROOT, "src/project/testing.js"),
        ],
        target: "node",
        external: [
            "vite",
            "unplugin-typegpu",
            "unplugin-typegpu/vite",
            "node:fs",
            "node:path",
            "node:module",
            "fs",
            "path",
        ],
        outdir: resolve(ROOT, ".artifacts/entry-node"),
        metafile: true,
    });
    const metafile = checkBuild(result, "Node Vite");
    expect(edgesOf(metafile).filter((path) => path.startsWith("bun:"))).toEqual([]);
    const inputs = Object.keys(metafile.inputs);
    expect(inputs.some((path) => path.endsWith("src/project/vite.js"))).toBe(true);
    expect(inputs.some((path) => path.endsWith("src/project/isolation.js"))).toBe(true);
    expect(inputs.some((path) => path.endsWith("src/project/testing.js"))).toBe(true);
    expect(
        inputs.filter((path) => /src\/(?:engine|core|standard|extras|dom)\//.test(path)),
    ).toEqual([]);
});
