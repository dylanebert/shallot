import { normalizePath } from "../src/project/paths";

/**
 * Test files and browser subjects hosted CI runs on only the listed platforms, keyed by repository-relative path;
 * every other one runs on every host. A claim runs on the cheapest host that can fail on it, and each host-only
 * class keeps files that red it on its own host. A darwin path runs before a release on the maintainer's Mac, and
 * hosted only by hand. Outside GitHub Actions, as in scripts/lavapipe.sh, every path
 * runs on every platform.
 */
export const ONLY: Readonly<Record<string, readonly NodeJS.Platform[]>> = {
    // Converged fog images fail alike on every adapter, and Metal runs them in a fifth of llvmpipe's time and a
    // ninth of WARP's. The software adapters' float class stays held there by fog's other files, targets.node.ts
    // and examples/particles/src/motes.node.ts.
    "src/extras/fog/filter.gpu.test.ts": ["darwin"],
    "src/extras/fog/flicker.gpu.test.ts": ["darwin"],
    "src/extras/fog/fog-motion.gpu.test.ts": ["darwin"],
    "src/extras/fog/fog.gpu.test.ts": ["darwin"],
    "src/extras/fog/hall.gpu.test.ts": ["darwin"],
    "src/extras/fog/in-scatter.gpu.test.ts": ["darwin"],
    "src/extras/fog/lamp.gpu.test.ts": ["darwin"],
    "src/extras/fog/leak.gpu.test.ts": ["darwin"],
    "src/extras/fog/lighting.gpu.test.ts": ["darwin"],
    "src/extras/fog/silhouette.gpu.test.ts": ["darwin"],
    "examples/volumetric-fog/src/motes-fog.node.ts": ["darwin"],
    // These browser subjects' claims fail alike on every adapter, and hosted macOS's Chromium, on the Apple
    // Paravirtual device, runs each fastest. The subjects every host keeps hold the software adapters' browser
    // classes and Windows layout rounding.
    "examples/ambient-occlusion": ["darwin"],
    "examples/bloom": ["darwin"],
    "examples/day-night-cycle": ["darwin"],
    "examples/day-night-cycle/tests/frames": ["darwin"],
    "examples/interact": ["darwin"],
    "examples/tonemapping": ["darwin"],
    "examples/view-model": ["darwin"],
    "examples/minimap": ["darwin"],
    "examples/volumetric-fog": ["darwin"],
    "src/project/browser": ["darwin"],
    // These claims read external-image texture contents, which Chromium's D3D12 WARP adapter corrupts
    // between consecutive copies. The Windows browser tier forces that adapter despite Chromium blocking it
    // as non-conformant (https://issues.chromium.org/issues/536046187). Windows layout and input stay held by
    // the subjects every host keeps.
    "examples/gltf": ["darwin", "linux"],
    // Its claims fail on a real GPU; SwiftShader adds only frame time, which 2,560 skinned, shadowed CesiumMan stretch
    // past a screenshot's 60 s wait (run 43272315430).
    "examples/gltf/tests/crowd": ["darwin"],
    "src/core/rendering/tests/images": ["darwin", "linux"],
    "src/extras/effect-stack/browser": ["darwin", "linux"],
    "src/extras/gltf/browser": ["darwin", "linux"],
    // Its cost is DOM-bound, so SwiftShader's runners run it no slower than the other hosts.
    "examples/color-grading": ["linux"],
    // Its one host-sensitive claim is label fit, from text width; it bundles its fonts, which Chromium shapes with
    // HarfBuzz on every host, so Ubuntu and Windows hold it, and the other macOS panels hold the shared kit's fit.
    // On macOS's single browser shard it took 5.0 of 17.1 min (run 40757815928). A macOS-only label overflow
    // reopens it as a macOS label-fit subject, not the whole example.
    "examples/physics": ["linux", "win32"],
    "examples/physics/tests/panels": ["linux", "win32"],
    "examples/physics/tests/hints": ["linux", "win32"],
    "examples/physics/tests/layout": ["linux", "win32"],
    "examples/physics/tests/stepped": ["linux", "win32"],
    "examples/physics/tests/stepped-controls": ["linux", "win32"],
    // Its packaging classes are Windows paths and Linux case; macOS adds none, and there, on runners GitHub caps at
    // five, it is the costliest file (8 min). The packed CLI on macOS stays held by mac-native, packed-gpu and
    // icons-packed.
    "scripts/packed-install.node.ts": ["linux", "win32"],
    // POSIX signal termination preserves the shell's 128 + signal status; Windows has no such termination status.
    "src/cli/preview-signal.node.ts": ["darwin", "linux"],
    // The release publisher runs on Ubuntu; its boundary model executes that job's POSIX shell and tools.
    "scripts/release.node.ts": ["linux"],
    // Its desktop opener shim is POSIX.
    "scripts/publish-browser-session.node.ts": ["darwin", "linux"],
};

const HOSTED = process.env.GITHUB_ACTIONS === "true";

/** Whether the path, relative to the repository root, runs on `platform`; `hosted` applies {@link ONLY}. */
function runsOn(
    path: string,
    platform: NodeJS.Platform = process.platform,
    hosted = HOSTED,
): boolean {
    return !hosted || (ONLY[normalizePath(path).replace(/^\.\//, "")]?.includes(platform) ?? true);
}

/** The `paths` that run on `platform`, in order. */
export function hostFiles(
    paths: readonly string[],
    platform: NodeJS.Platform = process.platform,
    hosted = HOSTED,
): string[] {
    return paths.filter((path) => runsOn(path, platform, hosted));
}

// Usage: bun scripts/test-hosts.ts <path>... prints, one per line, the paths this host runs.
if (import.meta.main) for (const path of hostFiles(process.argv.slice(2))) console.log(path);
