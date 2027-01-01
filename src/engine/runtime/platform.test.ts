import { expect, test } from "bun:test";
import { build } from "vite";
import { World } from "../ecs";
import { Runtime, readBinary, readFile, requestFrame } from "./platform";
import * as web from "./platform.web";
import { resizeViewport, Viewports } from "./viewport";

test("Bun selects the headless platform", () => {
    expect(Runtime).toBe("headless");
});

test("Vite includes the web platform and excludes the Bun platform", async () => {
    const result = await build({
        configFile: false,
        logLevel: "silent",
        build: {
            lib: { entry: `${import.meta.dir}/platform.ts`, formats: ["es"] },
            write: false,
        },
    });
    if (!Array.isArray(result) || !("output" in result[0]!))
        throw new Error("Expected a Vite bundle");
    const modules = result[0].output.flatMap((item) =>
        item.type === "chunk" ? item.moduleIds : [],
    );
    expect(modules.some((id) => id.endsWith("/platform.web.ts"))).toBe(true);
    expect(modules.some((id) => id.endsWith("/platform.headless.ts"))).toBe(false);
});

test("the web platform passes each animation frame's own timestamp, and reads files or names why not", async () => {
    const previous = {
        fetch: globalThis.fetch,
        requestAnimationFrame: globalThis.requestAnimationFrame,
    };
    const files: Record<string, string> = { "/a.txt": "text" };
    Object.assign(globalThis, {
        requestAnimationFrame: (callback: (timestamp: number) => void) => callback(16.7),
        fetch: async (path: string) =>
            path in files ? new Response(files[path]) : new Response("", { status: 404 }),
    });
    try {
        let timestamp: number | undefined;
        web.requestFrame((t) => {
            timestamp = t;
        });
        expect(timestamp).toBe(16.7);
        expect(await web.readFile("/a.txt")).toBe("text");
        expect(new TextDecoder().decode(await web.readBinary("/a.txt"))).toBe("text");
        for (const read of [web.readFile, web.readBinary])
            await expect(read("/b.txt")).rejects.toThrow("Failed to load /b.txt: 404");
    } finally {
        Object.assign(globalThis, previous);
    }
});

test("the headless platform gives a frame no timestamp, and reads files from disk", async () => {
    const args = await new Promise<unknown[]>((resolve) =>
        requestFrame((...args) => resolve(args)),
    );
    expect(args).toEqual([]);
    const text = await readFile(import.meta.path);
    expect(text).toStartWith("import { expect, test }");
    expect(new TextDecoder().decode(await readBinary(import.meta.path))).toBe(text);
    await expect(readFile("/absent")).rejects.toThrow();
});

test("a viewport row holds sizes of at least zero and a usable pixel ratio, in its own World", () => {
    const [world, other] = [new World(), new World()];
    for (const [[width, height, ratio], [cssWidth, cssHeight, dpr]] of [
        [
            [640, 480, 2],
            [640, 480, 2],
        ],
        [
            [-1, Number.NaN, 0],
            [0, 0, 1],
        ],
        [
            [Infinity, 0, -2],
            [0, 0, 1],
        ],
        [
            [1, 1, Number.NaN],
            [1, 1, 1],
        ],
        [
            [1, 1, Infinity],
            [1, 1, 1],
        ],
    ] as const) {
        resizeViewport(world, 1, width, height, ratio);
        expect([...world.resource(Viewports)]).toEqual([[1, { cssWidth, cssHeight, dpr }]]);
    }
    expect(other.resource(Viewports).size).toBe(0);
});
