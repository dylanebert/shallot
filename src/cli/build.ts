import { basename, relative } from "node:path";
import { bundleNativeLinux, bundleNativeMac, bundleNativeWindows, nativeOutDir } from "../native";
import { buildWeb, normalizePath } from "../project";

export type NativeTarget = "windows" | "mac" | "linux";

export async function buildProject(
    projectDir: string,
    opts: {
        target: NativeTarget;
        release?: boolean;
        args?: string[];
        dev?: boolean;
    },
): Promise<number> {
    const target = opts.target;
    const release = opts.release ?? false;

    if (!opts.dev) await buildWeb(projectDir, {}, opts.args);

    const outputDir = nativeOutDir(projectDir, target, release, opts.dev);
    const label = normalizePath(relative(projectDir, outputDir));
    console.log(`\n  building ${basename(projectDir)} → ${label}/\n`);
    const bundleOpts = { release, dev: opts.dev };
    if (target === "windows") await bundleNativeWindows(projectDir, outputDir, bundleOpts);
    else if (target === "mac") await bundleNativeMac(projectDir, outputDir, bundleOpts);
    else await bundleNativeLinux(projectDir, outputDir, bundleOpts);
    console.log(`\n  done. ${label}/\n`);
    return 0;
}
