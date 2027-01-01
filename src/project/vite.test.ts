import { expect, test } from "bun:test";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { shallot } from "./vite";

function shallotProject(projectDir?: string) {
    const plugin = shallot(projectDir).find(({ name }) => name === "shallot");
    if (!plugin) throw new Error("shallot() did not return its project plugin");
    return plugin;
}

test("dependencies and devDependencies consuming Shallot are deduped and excluded, unlike unrelated packages", () => {
        const root = mkdtempSync(join(tmpdir(), "shallot-project-plugin-"));
        try {
            const dependencies = { "peer-plugin": "1", "direct-plugin": "1", unrelated: "1" };
            const devDependencies = { "dev-plugin": "1" };
            writeFileSync(join(root, "package.json"), JSON.stringify({ dependencies, devDependencies }));
            for (const [name, engineSection] of [["peer-plugin", "peerDependencies"], ["direct-plugin", "dependencies"], ["dev-plugin", "peerDependencies"], ["unrelated", "devDependencies"]]) {
                const directory = join(root, "node_modules", name);
                mkdirSync(directory, { recursive: true });
                writeFileSync(join(directory, "package.json"), JSON.stringify({ name, main: "index.js", [engineSection]: { "@dylanebert/shallot": "*" } }));
                writeFileSync(join(directory, "index.js"), "export {};");
            }
            const plugins = shallot(root);
            expect(plugins.map(({ name }) => name)).toEqual(["unplugin-typegpu", "shallot"]);
            const plugin = plugins.find(({ name }) => name === "shallot");
            if (!plugin) throw new Error("shallot() did not return its project plugin");
            const configHook = plugin.config as unknown as (
                config: { root: string },
                env: unknown,
            ) => unknown;
            const config = configHook({ root }, {}) as {
                resolve?: { dedupe?: string[] };
                optimizeDeps?: { exclude?: string[] };
                server?: { headers?: Record<string, string> };
            };
            const expected = ["@dylanebert/shallot", "typegpu", "peer-plugin", "direct-plugin", "dev-plugin"];
            expect(config.resolve?.dedupe).toEqual(expected);
            expect(config.optimizeDeps?.exclude).toEqual(expected);
            expect(config.server?.headers).toEqual({
                "Cross-Origin-Opener-Policy": "same-origin",
                "Cross-Origin-Embedder-Policy": "require-corp",
            });
        } finally {
            rmSync(root, { recursive: true, force: true });
        }
    });

test("a build's base is relative unless the project or its command sets one", () => {
    const config = shallotProject().config as unknown as (config: object) => object;
    expect(config({})).toMatchObject({ base: "./" });
    for (const base of ["/game/", ""]) expect(config({ base })).not.toHaveProperty("base");
});

test("a project config cannot apply TypeGPU's metadata transform twice", () => {
        const plugins = shallot();
        const project = plugins.find(({ name }) => name === "shallot");
        if (!project) throw new Error("shallot() did not return its project plugin");
        const resolved = project.configResolved as unknown as (config: {
            plugins: { name: string }[];
        }) => void;
        const names = plugins.map(({ name }) => ({ name }));
        expect(() => resolved({ plugins: names })).not.toThrow();
        expect(() => resolved({ plugins: [...names, { name: "unplugin-typegpu" }] })).toThrow(
            "shallot() includes the TypeGPU transform",
        );
    });

test("an asset stays as long as some file that stays names it, in whatever order they are listed", () => {
    const asset = (fileName: string, source: string) => [
        fileName,
        { type: "asset", fileName, source, originalFileNames: [fileName] },
    ];
    const files = [
        asset("grain.png", "pixels"),
        asset("paper.svg", '<image href="grain.png"/>'),
        asset("menu.css", "url(paper.svg)"),
        ["entry.js", { type: "chunk", fileName: "entry.js", code: 'load("menu.css")' }],
        asset("lost.png", "pixels"),
        asset("lost.svg", '<image href="lost.png"/>'),
    ] as [string, unknown][];
    const generate = shallotProject().generateBundle as unknown as (
        this: { info(message: string): void },
        options: unknown,
        bundle: Record<string, unknown>,
    ) => void;
    for (const order of [files, files.toReversed()]) {
        const bundle = Object.fromEntries(order);
        const messages: string[] = [];
        generate.call({ info: (message) => void messages.push(message) }, {}, bundle);
        expect(Object.keys(bundle).sort()).toEqual([
            "entry.js",
            "grain.png",
            "menu.css",
            "paper.svg",
        ]);
        expect(messages).toEqual(["pruned 2 orphaned asset(s), 0KB"]);
    }
});
