import { bunChild } from "./bun-child";
import { hostFiles, ONLY } from "./test-hosts";

const kept = new Set(hostFiles(Object.keys(ONLY)));
const elsewhere = Object.keys(ONLY)
    .filter((path) => path.endsWith(".gpu.test.ts") && !kept.has(path))
    .flatMap((path) => ["--path-ignore-patterns", path]);
const child = Bun.spawn({
    ...bunChild(["test", "gpu.test", ...elsewhere, ...process.argv.slice(2)]),
    env: { ...process.env, SHALLOT_GPU_COMPILE_ORACLE: "1" },
    stdin: "inherit",
    stdout: "inherit",
    stderr: "inherit",
});
process.exit(await child.exited);
