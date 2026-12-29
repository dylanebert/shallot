import { expect, setDefaultTimeout, test } from "bun:test";
import { resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { normalizePath } from "../src/project/paths";

setDefaultTimeout(TIMEOUT.node);

const ROOT = resolve(import.meta.dir, "..");

for (const [target, conditions, producer] of [
    ["web", [], "host.web.ts"],
    ["Bun", ["--customConditions", "bun"], "host.headless.ts"],
] as const) {
    test(`minimal's ${target} TypeScript program selects only ${producer}`, () => {
        const result = Bun.spawnSync(
            [
                "node",
                "node_modules/typescript/bin/tsc",
                "--ignoreConfig",
                "--module",
                "esnext",
                "--moduleResolution",
                "bundler",
                "--listFilesOnly",
                "--pretty",
                "false",
                ...conditions,
                "examples/minimal/src/main.ts",
            ],
            { cwd: ROOT },
        );
        if (result.exitCode !== 0)
            throw new Error(result.stderr.toString() || result.stdout.toString());
        const producers = result.stdout
            .toString()
            .split(/\r?\n/)
            .map(normalizePath)
            .flatMap(
                (file) =>
                    file.match(/\/src\/core\/input\/(host\.(?:web|headless)\.ts)$/)?.[1] ?? [],
            );
        expect(producers).toEqual([producer]);
    });
}
