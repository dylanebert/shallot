import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import type { World } from "../ecs";
import { precompile } from "../runtime";
import { probeBuffer } from "../runtime/probe";
import { linearToOklabWgsl, oklabToLinearWgsl, srgbToLinear } from "./color";
import {
    hdrColorPackWgsl,
    hdrColorUnpackWgsl,
    ldrColorPackWgsl,
    ldrColorUnpackWgsl,
    octEncode,
    octEncodeWgsl,
    packColor4,
    packHdrColor,
    quatSnorm16x4Wgsl,
    smallest3Wgsl,
    unpackHdrColor,
    unpackLdrColor,
} from "./encode";

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [] }], {
    warmFrame: false,
});

const COUNT = 256;
/** Runs `body`, which fills `packed` and `output` from `input[i]`, over each input on the device. */
async function run(
    world: World,
    label: string,
    chunks: string[],
    body: string,
    inputs: number[][],
) {
    const { device } = world.gpu;
    const [input, output, packed] = [16, 16, 8].map((bytes) =>
        device.createBuffer({
            size: COUNT * bytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        }),
    ) as [GPUBuffer, GPUBuffer, GPUBuffer];
    device.queue.writeBuffer(input, 0, new Float32Array(inputs.flat()));
    const entries = [input, output, packed].map((buffer, binding) => ({
        binding,
        resource: { buffer },
    }));
    const group = device.createBindGroupLayout({
        entries: entries.map(({ binding }) => ({
            binding,
            visibility: GPUShaderStage.COMPUTE,
            buffer: { type: "storage" },
        })),
    });
    const module = device.createShaderModule({
        code: `${chunks.join("\n")}
@group(0) @binding(0) var<storage, read_write> input: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> output: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> packed: array<vec2u>;
@compute @workgroup_size(${COUNT}) fn main(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    ${body}
}`,
    });
    let pipeline!: GPUComputePipeline;
    await precompile(world, label, () => ({
        async initAsync() {
            pipeline = await device.createComputePipelineAsync({
                label,
                layout: device.createPipelineLayout({ bindGroupLayouts: [group] }),
                compute: { module },
            });
        },
    }));
    const encode = (encoder: GPUCommandEncoder) => {
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, device.createBindGroup({ layout: group, entries }));
        pass.dispatchWorkgroups(1);
        pass.end();
    };
    const out = new Float32Array((await probeBuffer(world, output, { encode })).bytes);
    const words = new Uint32Array((await probeBuffer(world, packed)).bytes);
    return inputs.map((_, i) => ({
        out: [...out.subarray(i * 4, i * 4 + 4)],
        packed: [...words.subarray(i * 2, i * 2 + 2)],
    }));
}

let state = 0x2545f491;
const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
};
const filled = (edges: number[][], make: () => number[]) => [
    ...edges,
    ...Array.from({ length: COUNT - edges.length }, make),
];
const unit = (size: number) => () => {
    const v = Array.from({ length: size }, () => random() * 2 - 1);
    const length = Math.hypot(...v);
    return [...v.map((c) => c / length), 0].slice(0, 4);
};
const axes = (size: number) =>
    Array.from({ length: size * 2 }, (_, i) =>
        Array.from({ length: 4 }, (_, j) => (j === i >> 1 ? (i % 2 ? -1 : 1) : 0)),
    );
/** The largest distance between each output and what it should be, over `lanes`. */
const worst = (got: { out: number[] }[], want: number[][], lanes: number) =>
    Math.max(
        ...got.flatMap(({ out }, i) =>
            out.slice(0, lanes).map((value, j) => Math.abs(value - want[i]![j]!)),
        ),
    );

test("normals and rotations survive their packing on a device within its step, axes exactly, and match the CPU's words", async () => {
    const { world } = subjects()[0]!;
    const normals = filled(axes(3), unit(3));
    const oct = await run(
        world,
        "oct",
        [octEncodeWgsl()],
        "let e = octEncodeNormal(input[i].xyz); packed[i].x = e; output[i] = vec4f(octDecodeNormal(e), 0);",
        normals,
    );
    expect(worst(oct, normals, 3)).toBeLessThan(1e-4);
    for (let i = 0; i < 6; i++) expect(oct[i]!.out.slice(0, 3)).toEqual(normals[i]!.slice(0, 3));
    for (const [i, { packed }] of oct.entries()) {
        // Devices may round a lane that lands between two steps either way.
        const [want, got] = [
            octEncode(...(normals[i]!.slice(0, 3) as [number, number, number])),
            packed[0]!,
        ];
        for (const shift of [0, 16])
            expect(Math.abs(((want << shift) >> 16) - ((got << shift) >> 16))).toBeLessThanOrEqual(
                1,
            );
    }

    const rotations = filled(axes(4), unit(4));
    const snorm = await run(
        world,
        "snorm",
        [quatSnorm16x4Wgsl()],
        "packed[i] = packQuatSnorm16x4(input[i]); output[i] = unpackQuatSnorm16x4(packed[i]);",
        rotations,
    );
    expect(worst(snorm, rotations, 4)).toBeLessThan(2 / 32767);
    const smallest = await run(
        world,
        "smallest",
        [smallest3Wgsl()],
        "packed[i].x = packQuatSmallest3(input[i]); output[i] = unpackQuatSmallest3(packed[i].x);",
        rotations,
    );
    // A rotation comes back with its largest part positive, as itself or its negative.
    const signed = rotations.map((q) => {
        const largest = q.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a));
        return q.map((c) => c * Math.sign(largest));
    });
    expect(worst(smallest, signed, 4)).toBeLessThan(4e-3);
    for (let largest = 0; largest < 4; largest++)
        expect(smallest.some(({ packed }) => packed[0]! >>> 30 === largest)).toBe(true);
});

test("colors survive their packing on a device and on the CPU alike, clamped to what each format holds", async () => {
    const { world } = subjects()[0]!;
    const ldr = filled(
        [
            [0, 0, 0, 0],
            [1, 1, 1, 1],
            [2, -1, 0.0031308, 2],
        ],
        () => [random(), random() * 0.01, random(), random()],
    );
    const low = await run(
        world,
        "ldr",
        [ldrColorPackWgsl(), ldrColorUnpackWgsl()],
        "packed[i].x = packLdrColor(input[i].rgb, input[i].a); output[i] = unpackLdrColor(packed[i].x);",
        ldr,
    );
    for (const [i, { packed, out }] of low.entries()) {
        const want = packColor4(...(ldr[i] as [number, number, number, number]));
        for (const shift of [0, 8, 16, 24])
            expect(
                Math.abs(((want >>> shift) & 255) - ((packed[0]! >>> shift) & 255)),
            ).toBeLessThanOrEqual(1);
        const cpu = unpackLdrColor(packed[0]!);
        for (const [lane, value] of [cpu.x, cpu.y, cpu.z, cpu.w].entries())
            expect(Math.abs(out[lane]! - value)).toBeLessThan(1e-5);
        const channel = (shift: number) => ((packed[0]! >>> shift) & 255) / 255;
        expect(Math.abs(cpu.x - srgbToLinear(channel(0)))).toBeLessThan(1e-6);
        expect(Math.abs(cpu.w - channel(24))).toBeLessThan(1e-6);
    }

    const hdr = filled(
        [
            [0, 0, 0, 0],
            [1, 2, 4, 0],
            [1e6, -1, 65024, 0],
        ],
        () => [2 ** (random() * 20 - 5), random() * 4, 2 ** (random() * 20 - 5), 0],
    );
    const high = await run(
        world,
        "hdr",
        [hdrColorPackWgsl(), hdrColorUnpackWgsl()],
        "packed[i].x = packHdrColor(input[i].rgb); output[i] = vec4f(unpackHdrColor(packed[i].x), 0);",
        hdr,
    );
    expect(high.slice(0, 3).map(({ out }) => out.slice(0, 3))).toEqual([
        [0, 0, 0],
        [1, 2, 4],
        [65024, 0, 64512],
    ]);
    for (const [i, { out }] of high.entries())
        for (const [lane, bits] of [6, 6, 5].entries()) {
            const want = Math.min(Math.max(hdr[i]![lane]!, 0), 65024);
            // Dropping mantissa bits truncates; below 2^-14 the step stops shrinking.
            const step = Math.max(want, 2 ** -14) * 2 ** -bits;
            expect(out[lane]!).toBeLessThanOrEqual(want * (1 + 1e-3));
            expect(out[lane]!).toBeGreaterThan(want - step * 1.1);
        }
    for (const [r, g, b] of hdr as [number, number, number][]) {
        const cpu = unpackHdrColor(packHdrColor(d.vec3f(r, g, b)));
        const [want] = high.filter((_, i) => hdr[i]![0] === r && hdr[i]![2] === b);
        for (const [lane, value] of [cpu.x, cpu.y, cpu.z].entries())
            expect(Math.abs(want!.out[lane]! - value)).toBeLessThanOrEqual(value * 0.04);
    }
});

test("OkLab takes white, black and red where its author puts them, and returns every color", async () => {
    const { world } = subjects()[0]!;
    const colors = filled(
        [
            [1, 1, 1, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
        ],
        () => [random(), random(), random(), 0],
    );
    const lab = await run(
        world,
        "to oklab",
        [linearToOklabWgsl()],
        "output[i] = vec4f(linearToOklab(input[i].rgb), 0);",
        colors,
    );
    // https://bottosson.github.io/posts/oklab/
    const known = [
        [1, 0, 0],
        [0, 0, 0],
        [0.628, 0.2249, 0.1258],
    ];
    expect(worst(lab.slice(0, 3), known, 3)).toBeLessThan(1e-3);
    const back = await run(
        world,
        "from oklab",
        [oklabToLinearWgsl()],
        "output[i] = vec4f(oklabToLinear(input[i].rgb), 0);",
        lab.map(({ out }) => out),
    );
    expect(worst(back, colors, 3)).toBeLessThan(1e-3);
});
