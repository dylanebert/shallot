import { expect, test } from "bun:test";
import { DiagnosticsStore } from "../../engine";
import { collectStats, textureByteSize } from "./index";

test("gap is frame time minus CPU total regardless of overlapping GPU latency", () => {
    const store = new DiagnosticsStore();
    store.record("frame_time", 16, 1, "ms");
    store.record("render/draw/elapsed_cpu", 5, 1, "ms");
    store.record("render/draw%2Fpart/elapsed_cpu", 2, 1, "ms");
    store.record("render/update/elapsed_cpu", 3, 1, "ms");
    for (const latency of [0, 4, 20]) {
        store.remove("frame/fence_wait");
        store.record("frame/fence_wait", latency, 1, "ms");
        expect(collectStats(store).fenceWaitMs).toBe(latency);
        expect(collectStats(store).gapMs).toBe(8);
    }
});

test("the startup rows name each pipeline once, without the total", () => {
    const store = new DiagnosticsStore();
    store.record("compile/%/elapsed", 2, 1, "ms");
    store.record("compile/a%2Fb/elapsed", 3, 1, "ms");
    store.record("compile/elapsed", 4, 1, "ms");
    const stats = collectStats(store);
    expect(stats.compileEntries).toEqual([
        ["(unlabeled)", 2],
        ["a/b", 3],
    ]);
    expect(stats.compileTotalMs).toBe(4);
});

test("a texture's bytes count its format, mips, layers and samples", () => {
    const usage = 0;
    for (const [descriptor, bytes] of [
        [{ size: [4, 2], format: "rgba8unorm" }, 32],
        [{ size: { width: 4 }, format: "r8unorm" }, 4],
        [{ size: [4], format: "bgra8unorm-srgb" }, 16],
        [{ size: { width: 2, height: 2, depthOrArrayLayers: 6 }, format: "rg8snorm" }, 48],
        [{ size: [1, 1], format: "r16float" }, 2],
        [{ size: [1, 1], format: "rg16uint" }, 4],
        [{ size: [1, 1], format: "rgba16float" }, 8],
        [{ size: [1, 1], format: "r32uint" }, 4],
        [{ size: [1, 1], format: "rg32float" }, 8],
        [{ size: [1, 1], format: "rgba32float" }, 16],
        [{ size: [1, 1], format: "rgb10a2unorm" }, 4],
        [{ size: [1, 1], format: "rg11b10ufloat" }, 4],
        [{ size: [1, 1], format: "stencil8" }, 1],
        [{ size: [1, 1], format: "depth16unorm" }, 2],
        [{ size: [1, 1], format: "depth24plus" }, 4],
        [{ size: [1, 1], format: "depth32float" }, 4],
        [{ size: [1, 1], format: "depth32float-stencil8" }, 5],
        [{ size: [5, 4], format: "bc1-rgba-unorm" }, 16],
        [{ size: [5, 4], format: "bc7-rgba-unorm" }, 32],
        [{ size: [4, 4], format: "etc2-rgb8unorm" }, 8],
        [{ size: [4, 4], format: "etc2-rgb8a1unorm-srgb" }, 8],
        [{ size: [4, 4], format: "etc2-rgba8unorm" }, 16],
        [{ size: [4, 4], format: "eac-r11unorm" }, 8],
        [{ size: [6, 5], format: "astc-6x5-unorm" }, 16],
        [{ size: [4, 2], format: "r8unorm", mipLevelCount: 3 }, 11],
        [{ size: [4, 4, 4], format: "r8unorm", mipLevelCount: 3 }, 84],
        [{ size: [4, 4, 4], format: "r8unorm", mipLevelCount: 3, dimension: "3d" }, 73],
        [{ size: [4, 2], format: "rgba16float", sampleCount: 4 }, 256],
    ] as [Omit<GPUTextureDescriptor, "usage">, number][])
        expect(textureByteSize({ ...descriptor, usage }), JSON.stringify(descriptor)).toBe(bytes);
});
