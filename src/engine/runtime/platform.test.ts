import { expect, test } from "bun:test";
import { build } from "vite";
import { Runtime } from "./platform";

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
