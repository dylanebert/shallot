import { expect, test } from "bun:test";
import type { World } from "../ecs";
import {
    type BufferProbeOptions,
    probeBuffer,
    probeTexture,
    type TextureProbeOptions,
} from "./probe";
import { controlledReadback } from "./readback.fixture";

const BYTES = 1 << 20;
/** A 16-byte buffer and an 8×4 texture of two layers and two mips, unless told otherwise. */
const buffer = (world: World, members: object = {}) =>
    owned(world, { label: "source", size: 16, usage: 4, mapState: "unmapped", ...members });
const texture = (world: World, members: object = {}) =>
    owned(world, {
        label: "source",
        format: "rgba8unorm",
        usage: 1,
        sampleCount: 1,
        mipLevelCount: 2,
        dimension: "2d",
        width: 8,
        height: 4,
        depthOrArrayLayers: 2,
        ...members,
    });
function owned(world: World, members: object): never {
    const source = { ...members, destroy() {} };
    world.own(source);
    return source as never;
}

const BUFFER_REFUSALS: [string, object, BufferProbeOptions, string][] = [
    ["no copy usage", { usage: 8 }, {}, "source is missing GPUBufferUsage.COPY_SRC"],
    ["a mapped source", { mapState: "mapped" }, {}, "source must be unmapped, got mapped"],
    ...([{ offset: -4 }, { offset: 0.5 }, { size: 0 }, { size: 1.5 }, { offset: 16 }] as const).map(
        (options): [string, object, BufferProbeOptions, string] => [
            JSON.stringify(options),
            {},
            options,
            "offset and size must describe a non-empty byte range",
        ],
    ),
    ["a range past the end", {}, { offset: 12, size: 5 }, "range exceeds source size"],
    [
        "a tail no aligned copy reaches",
        { size: 18 },
        { offset: 16 },
        "trailing bytes have no aligned copy range in the source",
    ],
    [
        "more than one staging buffer holds",
        { size: BYTES + 4 },
        {},
        "staging copy exceeds device.limits.maxBufferSize",
    ],
];
test("a buffer probe that cannot be copied is refused before it encodes", () =>
    controlledReadback(async (world, slots) => {
        const encode = () => {
            throw new Error("encoded");
        };
        for (const [name, members, options, message] of BUFFER_REFUSALS)
            await expect(
                probeBuffer(world, buffer(world, members), { encode, ...options }),
                name,
            ).rejects.toThrow(`probeBuffer: ${message}`);
        expect(slots).toEqual([]);
    }));

test("a buffer probe copies the aligned range around the bytes it returns, after what it encodes", () =>
    controlledReadback(async (world, slots, _fake, copies) => {
        const source = buffer(world);
        const content = Array.from({ length: 16 }, (_, i) => i + 1);
        for (const [offset, size, start, end] of [
            [undefined, undefined, 0, 16],
            [4, 8, 4, 12],
            [5, undefined, 4, 16],
            [5, 2, 4, 8],
            [3, 2, 0, 8],
            [4, 3, 4, 8],
        ] as const) {
            copies.length = 0;
            let before: number | undefined;
            const pending = probeBuffer(world, source, {
                offset,
                size,
                encode: () => {
                    before = copies.length;
                },
            });
            const slot = slots.find(({ buffer }) => buffer.mapState === "pending")!;
            expect(before).toBe(0);
            expect(copies).toEqual([[source, start, slot.buffer, 0, end - start]]);
            slot.resolve(content.slice(start, end));
            const probe = await pending;
            const from = offset ?? 0;
            const count = size ?? 16 - from;
            expect([...new Uint8Array(probe.bytes)]).toEqual(content.slice(from, from + count));
            expect([probe.offset, probe.size, probe.frame, probe.fixedTick]).toEqual([
                from,
                count,
                0,
                0,
            ]);
        }
    }));

const DEPTH = "depth32float";
const BOTH = "depth32float-stencil8";
const REGION = "region is outside the source texture";
const ORIGIN = "origin must contain non-negative integer coordinates";
const MIP = "mipLevel is outside the source texture";
const TEXTURE_REFUSALS: [object, TextureProbeOptions, string][] = [
    [{ usage: 2 }, {}, "source is missing GPUTextureUsage.COPY_SRC"],
    [{ sampleCount: 4 }, {}, "multisampled textures cannot be copied"],
    [{}, { mipLevel: 2 }, MIP],
    [{}, { mipLevel: -1 }, MIP],
    [{}, { mipLevel: 0.5 }, MIP],
    [{}, { origin: [-1] }, ORIGIN],
    [{}, { origin: [0, -1] }, ORIGIN],
    [{}, { origin: { z: 0.5 } }, ORIGIN],
    [{}, { origin: [8] }, REGION],
    [{}, { origin: [0, 4] }, REGION],
    [{}, { origin: [0, 0, 2] }, REGION],
    [{}, { size: [0] }, REGION],
    [{}, { size: [1, 0] }, REGION],
    [{}, { size: [1, 1, 0] }, REGION],
    [{}, { size: [9] }, REGION],
    [{}, { size: { width: 1, height: 5 } }, REGION],
    [{}, { size: [1, 1, 3] }, REGION],
    [{}, { size: [8], mipLevel: 1 }, REGION],
    [{}, { origin: [7], size: [2] }, REGION],
    [{}, { aspect: "depth-only" }, 'color format rgba8unorm requires aspect "all"'],
    [{ format: DEPTH }, { aspect: "all" }, `${DEPTH} requires aspect "depth-only"`],
    [{ format: "stencil8" }, { aspect: "all" }, 'stencil8 requires aspect "stencil-only"'],
    [{ format: BOTH }, {}, `${BOTH} requires an explicit depth-only or stencil-only aspect`],
    [
        { format: "depth24plus-stencil8" },
        { aspect: "all" },
        "depth24plus-stencil8 requires an explicit depth-only or stencil-only aspect",
    ],
    [
        { format: "depth24plus-stencil8" },
        { aspect: "depth-only" },
        "depth24plus-stencil8 depth has no portable buffer-copy representation",
    ],
    [{ format: "depth24plus" }, {}, "depth24plus has no portable buffer-copy representation"],
    [
        { format: "bc7-rgba-unorm" },
        {},
        "bc7-rgba-unorm is compressed; this probe accepts uncompressed copyable textures only",
    ],
    [{ format: DEPTH }, { size: [7, 4] }, `${DEPTH} is copied a whole mip at a time`],
    [{ format: DEPTH }, { size: [8, 3] }, `${DEPTH} is copied a whole mip at a time`],
    [{ format: DEPTH }, { origin: [1] }, `${DEPTH} is copied a whole mip at a time`],
    [
        { format: "stencil8" },
        { origin: [0, 1], size: [8, 3] },
        "stencil8 is copied a whole mip at a time",
    ],
    [
        { width: 512, height: 2049 },
        { size: [512, 2049] },
        "staging copy exceeds device.limits.maxBufferSize",
    ],
];
test("a texture probe that cannot be copied is refused before it encodes", () =>
    controlledReadback(async (world, slots) => {
        const encode = () => {
            throw new Error("encoded");
        };
        for (const [members, options, message] of TEXTURE_REFUSALS)
            await expect(
                probeTexture(world, texture(world, members), { encode, ...options }),
                `${JSON.stringify(members)} ${JSON.stringify(options)}`,
            ).rejects.toThrow(`probeTexture: ${message}`);
        expect(slots).toEqual([]);
    }));

test("a texture probe copies its region of its mip and returns rows without their padding", () =>
    controlledReadback(async (world, slots, _fake, copies) => {
        for (const [members, options, origin, size] of [
            [{}, {}, [0, 0, 0], [8, 4, 2]],
            [{}, { mipLevel: 1 }, [0, 0, 0], [4, 2, 2]],
            [{ dimension: "3d" }, { mipLevel: 1 }, [0, 0, 0], [4, 2, 1]],
            [{ dimension: "1d", height: 1, depthOrArrayLayers: 1 }, {}, [0, 0, 0], [8, 1, 1]],
            [{}, { origin: [1, 2, 1] }, [1, 2, 1], [7, 2, 1]],
            [{}, { origin: { y: 1 }, size: { width: 3 } }, [0, 1, 0], [3, 1, 1]],
            [{}, { origin: new Set([5]), size: new Set([2, 3]) }, [5, 0, 0], [2, 3, 1]],
            [{ height: 1, mipLevelCount: 4 }, { mipLevel: 3 }, [0, 0, 0], [1, 1, 2]],
            [{ format: DEPTH }, { origin: [0, 0, 1] }, [0, 0, 1], [8, 4, 1]],
        ] as [object, TextureProbeOptions, number[], number[]][]) {
            copies.length = 0;
            const source = texture(world, members);
            const pending = probeTexture(world, source, options);
            const slot = slots.find(({ buffer }) => buffer.mapState === "pending")!;
            const [x, y, z] = origin;
            const [width, height, depthOrArrayLayers] = size as [number, number, number];
            const aspect = (source as GPUTexture).format === DEPTH ? "depth-only" : "all";
            expect(copies).toEqual([
                [
                    {
                        texture: source,
                        mipLevel: options.mipLevel ?? 0,
                        origin: { x, y, z },
                        aspect,
                    },
                    { buffer: slot.buffer, bytesPerRow: 256, rowsPerImage: height },
                    { width, height, depthOrArrayLayers },
                ],
            ]);
            const rows = height * depthOrArrayLayers;
            slot.resolve(
                Array.from({ length: rows * 256 }, (_, i) =>
                    i % 256 < width * 4 ? Math.floor(i / 256) * 16 + (i % 16) : 255,
                ),
            );
            const { bytes, ...probe } = await pending;
            expect([...new Uint8Array(bytes)]).toEqual(
                Array.from({ length: rows }, (_, row) =>
                    Array.from({ length: width * 4 }, (_, i) => row * 16 + (i % 16)),
                ).flat(),
            );
            expect(probe).toEqual({
                frame: 0,
                fixedTick: 0,
                format: (source as GPUTexture).format,
                aspect,
                width,
                height,
                depthOrArrayLayers,
                bytesPerRow: width * 4,
            });
        }
    }));

test("a probe of a source its World does not own, or of a disposed World, is refused", () =>
    controlledReadback(async (world) => {
        const foreign = { label: "", destroy() {} } as never;
        await expect(probeBuffer(world, foreign)).rejects.toThrow(
            'probeBuffer: buffer "unlabeled buffer" is not owned by this world',
        );
        await expect(probeTexture(world, foreign)).rejects.toThrow(
            'probeTexture: texture "unlabeled texture" is not owned by this world',
        );
        const source = buffer(world);
        world.dispose();
        for (const probe of [probeBuffer, probeTexture])
            await expect(probe(world, source)).rejects.toThrow(
                "readback world or device is disposed",
            );
    }));
