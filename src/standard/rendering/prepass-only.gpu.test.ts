import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import { gpuScene } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    BaseColorPrepass,
    Camera,
    captureTexture,
    NormalPrepass,
    RenderContext,
    RenderPhases,
    Tonemapping,
    TonemappingMethod,
} from "../../core/rendering";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import { probeBuffer, type World } from "../../engine";
import {
    BackgroundContext,
    backgroundLayout,
    CameraBackground,
    MaterialPlugin,
    materialType,
    PrepassOnly,
    prepassDepth,
    registerBackground,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";
import { AlphaMode, Materials, MeshMaterial, StandardMaterial } from "./material";
import { MeshRenderPlugin } from "./mesh-render";
import { prepassTextures } from "./prepass-textures";

setDefaultTimeout(TIMEOUT.gpu);
const size = 16;
const center = (size / 2) * (size + 1);
const blended = center + 4;
const backdrop = size - 1;
const clear = [255, 0, 0, 255];
const green = [0, 255, 0, 255];

// Sample each attachment in place, including every MSAA sample (a resolve could hide a mismatch).
function prepassReader(world: World, samples: 1 | 4) {
    const device = world.gpu.device;
    const multisampled = samples > 1;
    const layout = device.createBindGroupLayout({
        entries: [
            ...(["depth", "unfilterable-float", "unfilterable-float"] as const).map(
                (sampleType, binding) => ({
                    binding,
                    visibility: GPUShaderStage.COMPUTE,
                    texture: { sampleType, multisampled },
                }),
            ),
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        ],
    });
    const pipeline = device.createComputePipeline({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: {
            module: device.createShaderModule({
                code: `
@group(0) @binding(0) var depth: ${multisampled ? "texture_depth_multisampled_2d" : "texture_depth_2d"};
@group(0) @binding(1) var normal: ${multisampled ? "texture_multisampled_2d" : "texture_2d"}<f32>;
@group(0) @binding(2) var color: ${multisampled ? "texture_multisampled_2d" : "texture_2d"}<f32>;
struct Sample { depth: u32, normal: u32, baseColor: array<u32, 4> }
@group(0) @binding(3) var<storage, read_write> output: array<Sample>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
    let xy = vec2i(id.xy);
    let index = (id.y * textureDimensions(depth).x + id.x) * ${samples}u + id.z;
    let n = vec4u(round(textureLoad(normal, xy, i32(id.z)) * vec4f(1023, 1023, 1023, 3)));
    let c = bitcast<vec4u>(textureLoad(color, xy, i32(id.z)));
    output[index] = Sample(
        bitcast<u32>(textureLoad(depth, xy, i32(id.z))),
        n.x | (n.y << 10u) | (n.z << 20u) | (n.w << 30u),
        array(c.x, c.y, c.z, c.w),
    );
}
`,
            }),
        },
    });
    const output = device.createBuffer({
        size: size * size * samples * 6 * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    world.own(output);
    return async (eid: number) => {
        const targets = world.resource(viewTargetsKey);
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(
            0,
            device.createBindGroup({
                layout,
                entries: [
                    { binding: 0, resource: targets.depth.get(eid)!.view },
                    { binding: 1, resource: targets.normal.get(eid)!.view },
                    { binding: 2, resource: targets.baseColor.get(eid)!.view },
                    { binding: 3, resource: { buffer: output } },
                ],
            }),
        );
        pass.dispatchWorkgroups(size, size, samples);
        pass.end();
        device.queue.submit([encoder.finish()]);
        return new Uint32Array((await probeBuffer(world, output)).bytes);
    };
}

const BlendParameters = d.struct({ opacity: d.f32 });
const blendValues = { opacity: 0.75 };
const BlendReader = materialType({
    name: "PrepassOnlyBlendReader",
    parameters: BlendParameters,
    defaults: blendValues,
    readsPrepass: { depth: true },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(1, 1, prepassDepth(ctx.fragCoord), ctx.parameters.opacity);
    },
});

const subject = gpuScene(
    import.meta.path,
    {
        defaults: false,
        plugins: [StandardRenderingPlugin, MeshRenderPlugin, MaterialPlugin(BlendReader)],
    },
    (world) => {
        const materials = world.resource(Materials);
        const cube = world.create();
        world.add(cube, Transform);
        world.add(cube, MeshInstance);
        world.add(cube, MeshMaterial, materials.add(StandardMaterial()));
        const blend = world.create();
        world.add(blend, Transform, { translation: [1.15, 0, 0, 0], scale: [0.45, 0.45, 0.45, 0] });
        world.add(blend, MeshInstance);
        world.add(
            blend,
            MeshMaterial,
            world.resource(BlendReader).add(blendValues, { alphaMode: AlphaMode.Blend }),
        );
        const background = registerBackground(world, {
            name: "PrepassOnlyBackground",
            layout: backgroundLayout({}),
            fs: tgpu.fn(
                [BackgroundContext],
                d.vec3f,
            )(() => {
                "use gpu";
                return d.vec3f(0, 0, 1);
            }),
        });

        function camera(antialias: number, only: boolean) {
            const eid = world.create();
            world.add(eid, Transform, { translation: [0, 0, 4, 0] });
            world.add(eid, Camera, { antialias, clearColor: 0xff0000 });
            world.add(eid, Tonemapping, { method: TonemappingMethod.None });
            world.add(eid, NormalPrepass);
            world.add(eid, BaseColorPrepass);
            world.add(eid, only ? PrepassOnly : StandardRenderer);
            world.add(eid, CameraBackground, { background });
            attachTexture(world, eid, { width: size, height: size });
            return eid;
        }
        const pairs = ([1, 4] as const).map((samples) => ({
            samples,
            control: camera(Number(samples > 1), false),
            only: camera(Number(samples > 1), true),
            read: prepassReader(world, samples),
        }));
        const device = world.gpu.device;
        const marker = device.createShaderModule({
            code: `
@vertex fn vertex(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.5, 1.0);
}
@fragment fn fragment() -> @location(0) vec4f { return vec4f(0, 1, 0, 1); }
`,
        });
        const pipeline = device.createRenderPipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [] }),
            vertex: { module: marker, entryPoint: "vertex" },
            fragment: {
                module: marker,
                entryPoint: "fragment",
                targets: [{ format: world.resource(RenderContext).format }],
            },
            depthStencil: {
                format: "depth32float",
                depthWriteEnabled: false,
                depthCompare: "always",
            },
        });
        function mark(eid: number, pass: GPURenderPassEncoder, x: number) {
            if (eid !== pairs[0].only || !world.has(eid, PrepassOnly)) return;
            pass.setPipeline(pipeline);
            pass.setScissorRect(x, 0, 1, 1);
            pass.draw(3);
            pass.setScissorRect(0, 0, size, size);
        }
        world.resource(RenderPhases).push({
            opaque(_world, eid, _view, pass) {
                mark(eid, pass, 0);
            },
            afterOpaque(_world, eid, _view, pass) {
                mark(eid, pass, 1);
            },
        });
        return pairs;
    },
);

for (const index of [0, 1]) {
    test(`PrepassOnly preserves every depth, normal and base-color sample at ${index ? 4 : 1}x`, async () => {
        const { world, scene } = subject();
        const { control, only, samples, read } = scene[index];
        world.step(1 / 60);
        const expected = await read(control);
        const actual = await read(only);
        const mismatches = { depth: 0, normal: 0, baseColor: 0 };
        for (let i = 0; i < expected.length; i += 6) {
            mismatches.depth += Number(actual[i] !== expected[i]);
            mismatches.normal += Number(actual[i + 1] !== expected[i + 1]);
            mismatches.baseColor += Number(
                actual[i + 2] !== expected[i + 2] ||
                    actual[i + 3] !== expected[i + 3] ||
                    actual[i + 4] !== expected[i + 4] ||
                    actual[i + 5] !== expected[i + 5],
            );
        }
        expect(expected[center * samples * 6]).not.toBe(0);
        expect(expected[center * samples * 6 + 1]).not.toBe(0);
        expect(expected[center * samples * 6 + 5]).not.toBe(0);
        expect(mismatches).toEqual({ depth: 0, normal: 0, baseColor: 0 });
    });
}

test("standard resolves MSAA prepass inputs only for the camera using its color draws", () => {
    const { world, scene } = subject();
    const { control, only } = scene[1];
    world.step(1 / 60);
    const resolved = world.resource(prepassTextures).cameras;
    expect(resolved.has(control)).toBe(true);
    expect(resolved.has(only)).toBe(false);
});

function pixel(rgba: Uint8ClampedArray, at: number) {
    return Array.from(rgba.slice(at * 4, at * 4 + 4));
}

test("PrepassOnly skips opaque, background and blended draws but leaves peer opaque and afterOpaque draws", async () => {
    const { world, scene } = subject();
    const { control, only } = scene[0];
    world.step(1 / 60);
    const rendered = (await captureTexture(world, control)).rgba;
    const color = (await captureTexture(world, only)).rgba;
    expect(pixel(rendered, center)).not.toEqual(pixel(rendered, backdrop));
    expect(pixel(rendered, backdrop)).toEqual([0, 0, 255, 255]);
    expect(pixel(rendered, blended)).not.toEqual(pixel(rendered, backdrop));
    expect(pixel(color, backdrop)).toEqual(clear);
    expect(pixel(color, blended)).toEqual(clear);
    expect(pixel(color, center)).toEqual(clear);
    expect(pixel(color, 0)).toEqual(green);
    expect(pixel(color, 1)).toEqual(green);
});

test("removing PrepassOnly restores standard color on the next frame", async () => {
    const { world, scene } = subject();
    const { control, only } = scene[0];
    try {
        world.step(1 / 60);
        expect(pixel((await captureTexture(world, only)).rgba, center)).toEqual(clear);
        world.remove(only, PrepassOnly);
        world.step(1 / 60);
        const expected = (await captureTexture(world, control)).rgba;
        const restored = (await captureTexture(world, only)).rgba;
        expect(pixel(restored, center)).toEqual(pixel(expected, center));
    } finally {
        if (!world.has(only, PrepassOnly)) world.add(only, PrepassOnly);
    }
});
