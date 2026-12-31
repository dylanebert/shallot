// Prints, as JSON, the text Bun runs for each source file named, as the test preload's plugin loads it:
// coverage counts that text's lines, and the TypeGPU transform moves them.
import { resolve } from "node:path";
import type { OnLoadCallback, OnLoadResult, PluginBuilder } from "bun";
import { shallot } from "../src/project/bun";

const loads: { filter: RegExp; load: OnLoadCallback }[] = [];
await shallot({ root: import.meta.dir }).setup({
    onLoad: ({ filter }: { filter: RegExp }, load: OnLoadCallback) => loads.push({ filter, load }),
    onResolve() {},
} as unknown as PluginBuilder);

const loaded: Record<string, string> = {};
for (const file of process.argv.slice(2)) {
    const path = resolve(file);
    const plugin = loads.find(({ filter }) => filter.test(path));
    const result = (await plugin?.load({
        path,
        loader: file.endsWith("x") ? "tsx" : "ts",
    } as Parameters<OnLoadCallback>[0])) as OnLoadResult | undefined;
    if (result && "contents" in result) loaded[file] = String(result.contents);
}
console.log(JSON.stringify(loaded));
