import { resolve } from "node:path";
import { runVite } from "./vite-command";

/** Build through the project's own Vite config. */
export async function buildWeb(
    projectDir: string,
    output: { outDir?: string; sourcemap?: boolean; stdout?: "inherit" | 2 | "quiet"; env?: NodeJS.ProcessEnv } = {},
    args: string[] = [],
    run: (...params: Parameters<typeof runVite>) => number | Promise<number> = runVite,
): Promise<void> {
    const outputArgs = [
        ...(output.outDir === undefined ? [] : ["--outDir", resolve(projectDir, output.outDir)]),
        ...(output.sourcemap === undefined ? [] : [`--sourcemap=${output.sourcemap}`]),
    ];
    const status = await run(projectDir, "build", [...args, ...outputArgs], output.stdout, output.env);
    if (status !== 0) throw new Error(`vite build exited with status ${status}`);
}
