import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { probeTexture } from "./probe";

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [] }], {
    warmFrame: false,
});

/** The bytes a texel of each copyable format takes, which the device checks against the copy's layout. */
const FORMATS: Record<number, GPUTextureFormat[]> = {
    1: ["r8unorm", "r8snorm", "r8uint", "r8sint", "stencil8"],
    2: [
        ...(["r16uint", "r16sint", "r16float", "depth16unorm"] as const),
        ...(["rg8unorm", "rg8snorm", "rg8uint", "rg8sint"] as const),
    ],
    4: [
        ...(["r32uint", "r32sint", "r32float", "rg16uint", "rg16sint", "rg16float"] as const),
        ...(["rgba8unorm", "rgba8unorm-srgb", "rgba8snorm", "rgba8uint", "rgba8sint"] as const),
        ...(["bgra8unorm", "bgra8unorm-srgb", "rgb10a2uint", "rgb10a2unorm"] as const),
        ...(["rg11b10ufloat", "rgb9e5ufloat"] as const),
    ],
    8: [
        ...(["rg32uint", "rg32sint", "rg32float"] as const),
        ...(["rgba16uint", "rgba16sint", "rgba16float"] as const),
    ],
    16: ["rgba32uint", "rgba32sint", "rgba32float"],
};

test("every copyable format a device writes reads back byte for byte, a region and a mip too", async () => {
    const { world } = subjects()[0]!;
    const { device } = world.gpu;
    const reads: Promise<void>[] = [];
    for (const [texel, formats] of Object.entries(FORMATS))
        for (const format of formats) {
            const bytes = Number(texel);
            const texture = device.createTexture({
                label: format,
                size: [6, 4, 2],
                format,
                mipLevelCount: 2,
                usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
            });
            const content = [0, 1].map((mipLevel) => {
                const [width, height] = [6 >> mipLevel, 4 >> mipLevel];
                // Small bytes, since a float's special values need not survive a copy.
                const data = new Uint8Array(width * height * 2 * bytes).map((_, i) => i % 59);
                const layout = { bytesPerRow: width * bytes, rowsPerImage: height };
                device.queue.writeTexture({ texture, mipLevel }, data, layout, [width, height, 2]);
                return data;
            });
            const whole = [0, 1].map(async (mipLevel) => {
                const probe = await probeTexture(world, texture, { mipLevel });
                expect(new Uint8Array(probe.bytes), format).toEqual(content[mipLevel]!);
            });
            reads.push(...whole);
            if (/depth|stencil/.test(format)) continue;
            reads.push(
                probeTexture(world, texture, { origin: [2, 1, 1], size: [3, 2] }).then((probe) => {
                    const rows = [1, 2].map((y) => {
                        const at = ((4 + y) * 6 + 2) * bytes;
                        return [...content[0]!.subarray(at, at + 3 * bytes)];
                    });
                    expect([...new Uint8Array(probe.bytes)], format).toEqual(rows.flat());
                }),
            );
        }
    await Promise.all(reads);
});

test("a depth or stencil aspect of a combined texture reads back what a pass cleared it to", async () => {
    const { world } = subjects()[0]!;
    const { device } = world.gpu;
    const clear = (format: GPUTextureFormat, stencil: boolean) => {
        const texture = device.createTexture({
            size: [4, 2],
            format,
            usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT,
        });
        const encode = (encoder: GPUCommandEncoder) =>
            encoder
                .beginRenderPass({
                    colorAttachments: [],
                    depthStencilAttachment: {
                        view: texture.createView(),
                        depthClearValue: 0.25,
                        depthLoadOp: "clear",
                        depthStoreOp: "store",
                        ...(stencil && {
                            stencilClearValue: 7,
                            stencilLoadOp: "clear",
                            stencilStoreOp: "store",
                        }),
                    },
                })
                .end();
        return { texture, encode };
    };
    const depth = clear("depth32float", false);
    const { bytes } = await probeTexture(world, depth.texture, depth);
    expect([...new Float32Array(bytes)]).toEqual(Array(8).fill(0.25));
    const combined = clear("depth24plus-stencil8", true);
    const stencil = await probeTexture(world, combined.texture, {
        ...combined,
        aspect: "stencil-only",
    });
    expect([...new Uint8Array(stencil.bytes)]).toEqual(Array(8).fill(7));
});
