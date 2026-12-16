import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    attachTexture,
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
import { type Plugin, probeBuffer, probeTexture } from "../../engine";
import { PrepassOnly, StandardRenderer, StandardRenderingPlugin } from "./index";
import { Materials, MeshMaterial, StandardMaterial } from "./material";
import { MeshRenderPlugin } from "./mesh-render";

setDefaultTimeout(TIMEOUT.gpu);
const size = 16;
const center = (size / 2) * (size + 1);
let control: number;
let prepassOnly: number;
let readDepth: (view: GPUTextureView) => Promise<Uint32Array>;

const Scene: Plugin = {
    name: "PrepassOnlyScene",
    dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
    initialize(world) {
        const cube = world.create();
        world.add(cube, Transform);
        world.add(cube, MeshInstance);
        world.add(cube, MeshMaterial, world.resource(Materials).add(StandardMaterial()));

        function camera() {
            const eid = world.create();
            world.add(eid, Transform, { translation: [0, 0, 4, 0] });
            world.add(eid, Camera, { antialias: 0, clearColor: 0xff0000 });
            world.add(eid, Tonemapping, { method: TonemappingMethod.None });
            world.add(eid, NormalPrepass);
            attachTexture(world, eid, { width: size, height: size });
            return eid;
        }
        control = camera();
        world.add(control, StandardRenderer);
        prepassOnly = camera();
        world.add(prepassOnly, PrepassOnly);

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
        world.resource(RenderPhases).push({
            opaque(_world, eid, _view, pass) {
                if (eid !== prepassOnly) return;
                pass.setPipeline(pipeline);
                pass.setScissorRect(0, 0, 1, 1);
                pass.draw(3);
                pass.setScissorRect(0, 0, size, size);
            },
        });

        // Core's depth attachment is sampleable, not copyable.
        const depthLayout = device.createBindGroupLayout({
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.COMPUTE,
                    texture: { sampleType: "depth" },
                },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
        });
        const depthRead = device.createComputePipeline({
            layout: device.createPipelineLayout({ bindGroupLayouts: [depthLayout] }),
            compute: {
                module: device.createShaderModule({
                    code: `
@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
    output[id.y * textureDimensions(depth).x + id.x] = textureLoad(depth, vec2i(id.xy), 0);
}
`,
                }),
            },
        });
        const output = device.createBuffer({
            size: size * size * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
        });
        world.own(output);
        readDepth = async (view) => {
            const encoder = device.createCommandEncoder();
            const pass = encoder.beginComputePass();
            pass.setPipeline(depthRead);
            pass.setBindGroup(
                0,
                device.createBindGroup({
                    layout: depthLayout,
                    entries: [
                        { binding: 0, resource: view },
                        { binding: 1, resource: { buffer: output } },
                    ],
                }),
            );
            pass.dispatchWorkgroups(size, size);
            pass.end();
            device.queue.submit([encoder.finish()]);
            return new Uint32Array((await probeBuffer(world, output)).bytes);
        };
    },
};
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [Scene] }]);

test("PrepassOnly preserves cube depth and normals, leaving clear color and other opaque draws", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const targets = world.resource(viewTargetsKey);
    const depth = await readDepth(targets.depth.get(control)!.view);
    expect(depth[center]).toBeGreaterThan(0);
    expect(await readDepth(targets.depth.get(prepassOnly)!.view)).toEqual(depth);
    const normals = async (eid: number) =>
        new Uint32Array((await probeTexture(world, targets.normal.get(eid)!.texture)).bytes);
    const expectedNormals = await normals(control);
    expect(expectedNormals[center]).not.toBe(0);
    expect(await normals(prepassOnly)).toEqual(expectedNormals);

    const rendered = (await captureTexture(world, control)).rgba;
    const color = (await captureTexture(world, prepassOnly)).rgba;
    const clear = new Uint8ClampedArray([255, 0, 0, 255]);
    expect(rendered.slice(center * 4, center * 4 + 4)).not.toEqual(clear);
    expect(color.slice(center * 4, center * 4 + 4)).toEqual(clear);
    expect(color.slice(0, 4)).toEqual(new Uint8ClampedArray([0, 255, 0, 255]));
});
