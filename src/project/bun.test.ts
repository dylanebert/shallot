import { afterAll, expect, spyOn, test } from "bun:test";
import {
    existsSync,
    mkdirSync,
    mkdtempSync,
    readFileSync,
    realpathSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import type { PluginBuilder } from "bun";
import { shallot } from "./bun";

const shallotManifest = JSON.parse(
    readFileSync(resolve(import.meta.dir, "../../package.json"), "utf8"),
);
const range: string = shallotManifest.peerDependencies.typegpu;
const accepted = range.replace("~", "");

// These tests run under this plugin themselves, which would answer for the checkout's own TypeGPU.
const resolveSync = spyOn(Bun, "resolveSync").mockImplementation((path, from) => {
    const file = path === "typegpu" ? "index.js" : `${path.slice("typegpu/".length)}.js`;
    const found = join(from, "node_modules/typegpu", path.endsWith(".json") ? "package.json" : file);
    if (!existsSync(found)) throw new Error(`Cannot find ${path}`);
    return found;
});
afterAll(() => resolveSync.mockRestore());

type Resolve = (args: { path: string; importer: string }) => { path: string } | undefined;

/** A project under `root` with its own TypeGPU at `version`, and the plugin's answer to an import. */
async function projectWith(root: string, version: string | undefined, files: string[] = []) {
    writeFileSync(join(root, "package.json"), "{}");
    const typegpu = join(root, "node_modules/typegpu");
    if (version) {
        mkdirSync(typegpu, { recursive: true });
        writeFileSync(join(typegpu, "package.json"), JSON.stringify({ version }));
        for (const file of files) {
            mkdirSync(dirname(join(typegpu, file)), { recursive: true });
            writeFileSync(join(typegpu, file), "");
        }
    }
    const resolvers: { filter: RegExp; resolve: Resolve }[] = [];
    await shallot({ root: join(root, "tests") }).setup({
        onResolve: ({ filter }: { filter: RegExp }, resolve: Resolve) =>
            void resolvers.push({ filter, resolve }),
        onLoad() {},
        onStart() {},
        config: {},
    } as unknown as PluginBuilder);
    return {
        typegpu,
        resolve: (path: string, importer = "") =>
            resolvers.find(({ filter }) => filter.test(path))?.resolve({ path, importer })?.path,
    };
}

function inProject(run: (root: string) => Promise<void>): () => Promise<void> {
    return async () => {
        const root = realpathSync(mkdtempSync(join(tmpdir(), "shallot-bun-plugin-")));
        try {
            await run(root);
        } finally {
            rmSync(root, { recursive: true, force: true });
        }
    };
}

test(
    "every TypeGPU import reaches the project's own copy, whichever copy it was written against",
    inProject(async (root) => {
        const { typegpu, resolve } = await projectWith(root, accepted, [
            "index.js",
            "data.js",
            "data/inner.js",
        ]);
        const linked = join(root, "linked/node_modules/typegpu");
        const own = (path: string) => join(typegpu, path);
        for (const [path, importer, want] of [
            ["typegpu", "/engine/src/a.ts", own("index.js")],
            ["typegpu/data", "/engine/src/a.ts", own("data.js")],
            ["./inner.js", join(linked, "data/index.js"), own("data/inner.js")],
            ["../data.js", join(linked, "data/index.js"), own("data.js")],
            [join(linked, "data.js"), "", own("data.js")],
            // The project's own files, those of others and a path out of the package resolve as they would.
            ["./inner.js", own("data/index.js"), undefined],
            [own("data.js"), "", undefined],
            ["./own.js", "/engine/src/a.ts", undefined],
            ["../../other/index.js", join(linked, "index.js"), undefined],
            ["three", "/engine/src/a.ts", undefined],
        ] as const)
            expect(resolve(path, importer), `${path} from ${importer}`).toBe(want);
        const missing = `in project TypeGPU ${accepted} at ${own("package.json")}.`;
        const importer = join(linked, "index.js");
        expect(() => resolve("./gone.js", importer)).toThrow(
            new Error(
                `Shallot's TypeGPU peer ${range} cannot resolve ./gone.js from ${importer} ${missing}`,
            ),
        );
        expect(() => resolve(join(linked, "gone.js"))).toThrow(
            new Error(`Shallot's TypeGPU peer ${range} cannot resolve gone.js ${missing}`),
        );
    }),
);

test(
    "a TypeGPU outside Shallot's range is refused by version and place, and none leaves resolution to Bun",
    inProject(async (root) => {
        const { resolve } = await projectWith(root, undefined);
        expect(resolve("typegpu")).toBeUndefined();
        const at = join(root, "node_modules/typegpu/package.json");
        await expect(projectWith(root, "0.1.0")).rejects.toThrow(
            new Error(
                `Shallot requires TypeGPU ${range}, but the project has TypeGPU 0.1.0 at ${at}.`,
            ),
        );
    }),
);

test("a preload with no package above it is refused", () => {
    const top = resolve("/");
    expect(() => shallot({ root: top })).toThrow(
        new Error(
            `Shallot could not find a package.json at or above the Bun preload root ${top}.`,
        ),
    );
});

test("the project's TypeGPU manifest can be imported, as its modules can", async () => {
    resolveSync.mockRestore();
    const { version } = await import("typegpu/package.json");
    expect(Bun.semver.satisfies(version, range)).toBe(true);
    expect(Bun.resolveSync("typegpu/package.json", import.meta.dir)).toEndWith("package.json");
});
