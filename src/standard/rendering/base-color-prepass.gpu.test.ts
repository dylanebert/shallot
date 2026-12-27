import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { registerImage } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { Meshes, MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    BASE_COLOR_FORMAT,
    BaseColorPrepass,
    Camera,
    DEPTH_FORMAT,
    ENTITY_FORMAT,
    EntityPrepass,
    NORMAL_FORMAT,
    NormalPrepass,
    RenderPhases,
    Views,
} from "../../core/rendering";
import { imageTextures } from "../../core/rendering/image";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import { type Plugin, precompile, probeTexture, type World } from "../../engine";
import { StandardRenderer } from "./forward";
import {
    AlphaMode,
    lit,
    type MaterialHandle,
    MaterialPlugin,
    Materials,
    MeshMaterial,
    materialType,
    StandardMaterial,
    StandardRenderingPlugin,
} from "./index";
import { MeshRenderPlugin } from "./mesh-render";

setDefaultTimeout(TIMEOUT.gpu);
const SIDE = 33;
const EMPTY = [0, 0, 0, 0];
// sRGB bytes of the image halves, and of linear 0.5 and 0.25 as BASE_COLOR_FORMAT stores them.
const LEFT = [200, 64, 32, 255];
const RIGHT = [16, 128, 240, 255];
const HALF = 188;
const QUARTER = 137;
// Each subject sits on its own x offset with its own cameras, so the views do not overlap.
const AT = { texture: 0, position: 100, unlit: 200, occluded: 300, calls: 400 };
// Lighting call patterns, one wide box each, every box split at its center by world x.
const CALLS = { repeated: 0, conditional: 1, postLighting: 2, litBranch: 3 } as const;
const SplitParameters = d.struct({ split: d.f32 });
const ColorParameters = d.struct({ color: d.vec4f });
// Lit, with a base color chosen per pixel by the fragment's world position: one row, two colors.
const Positional = materialType({
    name: "BaseColorPositional",
    parameters: SplitParameters,
    defaults: { split: AT.position },
    depthPass: { prepass: true },
    fragment: (ctx) => {
        "use gpu";
        const color = std.select(
            d.vec3f(1, 0.5, 0),
            d.vec3f(0, 0.5, 1),
            ctx.world.x > ctx.parameters.split,
        );
        return d.vec4f(lit(color, ctx.worldNormal), 1);
    },
});
const CallParameters = d.struct({ calls: d.u32, split: d.f32 });
const Calls = materialType({
    name: "BaseColorCalls",
    parameters: CallParameters,
    defaults: { calls: 0, split: 0 },
    depthPass: { prepass: true },
    fragment: (ctx) => {
        "use gpu";
        const red = d.vec3f(1, 0, 0);
        const blue = d.vec3f(0, 0, 1);
        const calls = ctx.parameters.calls;
        // The last call executed is blue.
        if (calls === 0) {
            const first = lit(red, ctx.worldNormal);
            return d.vec4f(std.add(first, lit(blue, ctx.worldNormal)), 1);
        }
        // Right of the split executes no call and returns green.
        if (calls === 1) {
            if (ctx.world.x > ctx.parameters.split) return d.vec4f(0, 1, 0, 1);
            return d.vec4f(lit(red, ctx.worldNormal), 1);
        }
        // Color computed from lighting's result: blue added to lit red.
        if (calls === 2) return d.vec4f(std.add(lit(red, ctx.worldNormal), blue), 1);
        // Lights blue only where lit red is nonzero, which the prepass's zero lighting never is.
        const first = lit(red, ctx.worldNormal);
        if (first.x > 0) return d.vec4f(lit(blue, ctx.worldNormal), 1);
        return d.vec4f(first, 1);
    },
});
// Reaches no lighting, so its returned color is its base color.
const Unlit = materialType({
    name: "BaseColorUnlit",
    parameters: ColorParameters,
    defaults: { color: d.vec4f(0.25, 1, 0.25, 1) },
    depthPass: { prepass: true },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.parameters.color);
    },
});
const Unprepassed = materialType({
    name: "BaseColorUnprepassed",
    parameters: ColorParameters,
    defaults: { color: d.vec4f(1) },
    depthPass: { prepass: false },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.parameters.color);
    },
});

function camera(
    world: World,
    x: number,
    antialias: number,
    ...requests: (typeof BaseColorPrepass)[]
) {
    const eid = world.create();
    world.add(eid, Transform, { translation: [x, 0, 5, 0] });
    world.add(eid, Camera, { antialias });
    world.add(eid, StandardRenderer);
    for (const request of requests) world.add(eid, request);
    attachTexture(world, eid, { width: SIDE, height: SIDE });
    return eid;
}
function box(
    world: World,
    translation: [number, number, number],
    material: MaterialHandle,
    scale: [number, number, number] = [1, 1, 1],
) {
    const eid = world.create();
    world.add(eid, Transform, { translation: [...translation, 0], scale: [...scale, 0] });
    world.add(eid, MeshInstance);
    world.add(eid, MeshMaterial, material);
    return eid;
}

// Dawn has no image decoder; the image's pixels are uploaded directly, as base-color-texture does.
function uploadImage(world: World) {
    const png =
        "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAYAAACp8Z5+AAAAEklEQVR4nGP4z8DwH4SRIKkCADRIH+EDrgQAAAAAAElFTkSuQmCC";
    const id = registerImage(
        world,
        new Blob([Uint8Array.from(atob(png), (c) => c.charCodeAt(0))], { type: "image/png" }),
    );
    const image = world.gpu.device.createTexture({
        size: [4, 4, 1],
        format: "rgba8unorm-srgb",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    world.own(image);
    const pixels = new Uint8Array(4 * 4 * 4);
    for (let i = 0; i < 16; i++) pixels.set(i % 4 < 2 ? LEFT : RIGHT, i * 4);
    world.gpu.device.queue.writeTexture({ texture: image }, pixels, { bytesPerRow: 16 }, [4, 4, 1]);
    world.resource(imageTextures).textures[0][0] = image;
    return id;
}

const cameras = {
    texture: 0,
    all: 0,
    normals: 0,
    multisampled: 0,
    position: 0,
    unlit: 0,
    occluded: 0,
    calls: [] as number[],
};
const eids = { quad: 0, occluded: [] as number[] };
function scene(world: World) {
    const materials = world.resource(Materials);
    const quad = world.resource(Meshes).add({
        name: "base-color-quad",
        vertices: new Float32Array([
            -2, -2, 0, 0, 0, 0, 1, 0, 2, -2, 0, 1, 0, 0, 1, 0, 2, 2, 0, 1, 0, 0, 1, 1, -2, 2, 0, 0,
            0, 0, 1, 1,
        ]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    eids.quad = world.create();
    world.add(eids.quad, Transform);
    world.add(eids.quad, MeshInstance, { mesh: quad });
    world.add(
        eids.quad,
        MeshMaterial,
        materials.add(StandardMaterial({ baseColorTexture: uploadImage(world) })),
    );
    cameras.texture = camera(world, AT.texture, 0, BaseColorPrepass);
    cameras.all = camera(world, AT.texture, 0, NormalPrepass, BaseColorPrepass, EntityPrepass);
    cameras.normals = camera(world, AT.texture, 0, NormalPrepass);
    // Off center by 0.1, so the quad's left edge crosses its pixel column between samples.
    cameras.multisampled = camera(world, AT.texture + 0.1, 1, BaseColorPrepass);

    box(
        world,
        [AT.position, 0, 0],
        world.resource(Positional).add({ split: AT.position }),
        [3, 1, 1],
    );
    cameras.position = camera(world, AT.position, 0, BaseColorPrepass);
    box(world, [AT.unlit, 0, 0], world.resource(Unlit).add({ color: d.vec4f(0.25, 1, 0.25, 1) }));
    cameras.unlit = camera(world, AT.unlit, 0, BaseColorPrepass);
    for (const calls of Object.values(CALLS)) {
        const x = AT.calls + calls * 100;
        box(world, [x, 0, 0], world.resource(Calls).add({ calls, split: x }), [3, 1, 1]);
        cameras.calls.push(camera(world, x, 0, BaseColorPrepass));
    }

    // Opaque, masked and alpha-to-coverage boxes, each behind a box that writes no prepass: masked
    // with alpha below its cutoff, blended, and depthPass.prepass false.
    const x = AT.occluded;
    const backs = [
        materials.add(StandardMaterial({ baseColor: [1, 0, 0, 1] })),
        materials.add(StandardMaterial({ baseColor: [0, 1, 0, 1] }), {
            alphaMode: AlphaMode.Mask(0.5),
        }),
        materials.add(StandardMaterial({ baseColor: [0, 0, 1, 1] }), {
            alphaMode: AlphaMode.AlphaToCoverage,
        }),
    ];
    for (let i = 0; i < backs.length; i++)
        eids.occluded.push(box(world, [x + (i - 1) * 1.5, 0, 0], backs[i]!));
    const fronts = [
        materials.add(StandardMaterial({ baseColor: [1, 1, 1, 0.2] }), {
            alphaMode: AlphaMode.Mask(0.5),
        }),
        materials.add(StandardMaterial({ baseColor: [1, 1, 1, 0.5] }), {
            alphaMode: AlphaMode.Blend,
        }),
        world.resource(Unprepassed).add({ color: d.vec4f(1) }),
    ];
    for (let i = 0; i < fronts.length; i++) box(world, [x + (i - 1) * 1.5, 0, 1.5], fronts[i]!);
    cameras.occluded = camera(world, x, 0, BaseColorPrepass);
}

// A peer PhaseRenderer drawing depth and linear base color (0.25, 0.5, 1) over the left half of the
// view, in front of standard's box, under each base-color target layout.
const peerVertex = tgpu.vertexFn({
    in: { vidx: d.builtin.vertexIndex },
    out: { pos: d.builtin.position },
})(/* wgsl */ `{
    let corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(0, -1), vec2f(0, 1), vec2f(-1, -1), vec2f(0, 1), vec2f(-1, 1));
    var out: Out;
    out.pos = vec4f(corners[in.vidx], 0.9, 1);
    return out;
}`);
const peerBaseColor = tgpu.fragmentFn({ in: {}, out: { baseColor: d.vec4f } })(/* wgsl */ `{
    var out: Out;
    out.baseColor = vec4f(0.25, 0.5, 1, 1);
    return out;
}`);
const peerAll = tgpu.fragmentFn({
    in: {},
    out: {
        color: d.location(0, d.vec4f),
        baseColor: d.location(1, d.vec4f),
        entity: d.location(2, d.vec4u),
    },
})(/* wgsl */ `{
    var out: Out;
    out.color = vec4f(0.5, 0.5, 1, 1);
    out.baseColor = vec4f(0.25, 0.5, 1, 1);
    out.entity = vec4u(0xffffffffu, 0u, 0u, 0u);
    return out;
}`);
const peerCameras = { baseColor: 0, all: 0 };
const PeerPipelines = {
    create(world: World) {
        const depthStencil = {
            format: DEPTH_FORMAT,
            depthWriteEnabled: true,
            depthCompare: "greater" as const,
        };
        const baseColor = world.gpu.root
            .createRenderPipeline({
                vertex: peerVertex,
                fragment: peerBaseColor,
                targets: { baseColor: { format: BASE_COLOR_FORMAT } },
                depthStencil,
            })
            .$name("peer-prepass-base-color");
        const all = world.gpu.root
            .createRenderPipeline({
                vertex: peerVertex,
                fragment: peerAll,
                targets: {
                    color: { format: NORMAL_FORMAT },
                    baseColor: { format: BASE_COLOR_FORMAT },
                    entity: { format: ENTITY_FORMAT },
                },
                depthStencil,
            })
            .$name("peer-prepass-all");
        precompile(world, "peer-prepass", () => [baseColor, all]);
        return { baseColor, all };
    },
};
const PeerPlugin: Plugin = {
    name: "PeerBaseColorPrepass",
    dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
    initialize(world) {
        box(world, [0, 0, 0], world.resource(Materials).add(StandardMaterial()), [3, 3, 1]);
        peerCameras.baseColor = camera(world, 0, 0, BaseColorPrepass);
        peerCameras.all = camera(world, 0, 0, NormalPrepass, BaseColorPrepass, EntityPrepass);
        world.resource(RenderPhases).push({
            prepass(world, _eid, view, pass) {
                if (!view.baseColor) return;
                const pipelines = world.resource(PeerPipelines);
                const pipeline = view.entities ? pipelines.all : pipelines.baseColor;
                pass.setPipeline(world.gpu.root.unwrap(pipeline));
                pass.draw(6);
            },
        });
    },
    warm(world) {
        world.resource(PeerPipelines);
    },
};

const subjects = gpuApps(import.meta.path, [
    {
        defaults: false,
        plugins: [
            StandardRenderingPlugin,
            MeshRenderPlugin,
            MaterialPlugin(Positional),
            MaterialPlugin(Unlit),
            MaterialPlugin(Calls),
            MaterialPlugin(Unprepassed),
            {
                name: "BaseColorScene",
                dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
                initialize: scene,
                warm(world) {
                    world.resource(SampleReader);
                },
            },
        ],
    },
    { defaults: false, plugins: [StandardRenderingPlugin, MeshRenderPlugin, PeerPlugin] },
]);

async function baseColors(world: World, camera: number): Promise<Uint8Array> {
    const target = world.resource(viewTargetsKey).baseColor.get(camera);
    expect(target).toBeDefined();
    return new Uint8Array((await probeTexture(world, target!.texture)).bytes);
}
const at = (texels: Uint8Array, x: number, y = 16) =>
    Array.from(texels.subarray((y * SIDE + x) * 4, (y * SIDE + x) * 4 + 4));
// sRGB encoding of a decoded byte may round to its neighbor.
function near(actual: number[], expected: number[]) {
    expect(actual.map((v, i) => Math.abs(v - expected[i]!) <= 1)).toEqual([true, true, true, true]);
}
async function stepChecked(world: World) {
    world.gpu.device.pushErrorScope("validation");
    world.step(1 / 60);
    expect(await world.gpu.device.popErrorScope()).toBeNull();
}

for (const label of ["texture", "all"] as const)
    test(`BaseColorPrepass reads a textured StandardMaterial's image per pixel (${label})`, async () => {
        const { world } = subjects()[0];
        await stepChecked(world);
        const texels = await baseColors(world, cameras[label]);
        near(at(texels, 9), LEFT);
        near(at(texels, 22), RIGHT);
        expect(at(texels, 0, 0)).toEqual(EMPTY);
        expect(world.resource(Views).get(cameras[label])!.baseColor).not.toBeNull();
    });

test("a base color request between normals and entities keeps both their targets", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const targets = world.resource(viewTargetsKey);
    const normal = new DataView(
        (await probeTexture(world, targets.normal.get(cameras.all)!.texture)).bytes,
    ).getUint32((16 * SIDE + 16) * 4, true);
    expect((((normal >>> 20) & 1023) / 1023) * 2 - 1).toBeGreaterThan(0.99);
    const entities = new Uint32Array(
        (await probeTexture(world, targets.entities.get(cameras.all)!.texture)).bytes,
    );
    expect(entities[16 * SIDE + 16]).toBe(eids.quad);
});

test("a custom material's base color follows its world position within one entity", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const texels = await baseColors(world, cameras.position);
    near(at(texels, 10), [255, HALF, 0, 255]);
    near(at(texels, 22), [0, HALF, 255, 255]);
    expect(at(texels, 0, 0)).toEqual(EMPTY);
});

test("a material reaching no lighting writes its returned color", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    near(at(await baseColors(world, cameras.unlit), 16), [QUARTER, 255, QUARTER, 255]);
});

test("the last lighting call the prepass executes sets the base color", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const texels = await baseColors(world, cameras.calls[CALLS.repeated]!);
    expect([at(texels, 10), at(texels, 22)]).toEqual([
        [0, 0, 255, 255],
        [0, 0, 255, 255],
    ]);
});

test("a prepass path executing no lighting call writes its returned color beside one that does", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const texels = await baseColors(world, cameras.calls[CALLS.conditional]!);
    expect([at(texels, 10), at(texels, 22)]).toEqual([
        [255, 0, 0, 255],
        [0, 255, 0, 255],
    ]);
});

test("color computed from a lighting result is not the base color", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    expect(at(await baseColors(world, cameras.calls[CALLS.postLighting]!), 16)).toEqual([
        255, 0, 0, 255,
    ]);
});

test("a branch on a lighting result follows the prepass's zero lighting", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    expect(at(await baseColors(world, cameras.calls[CALLS.litBranch]!), 16)).toEqual([
        255, 0, 0, 255,
    ]);
});

test("draws writing no prepass leave the opaque, masked and alpha-to-coverage base colors behind them", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const texels = await baseColors(world, cameras.occluded);
    expect([6, 16, 26].map((x) => at(texels, x))).toEqual([
        [255, 0, 0, 255],
        [0, 255, 0, 255],
        [0, 0, 255, 255],
    ]);
});

// Reads every sample of a multisampled BASE_COLOR_FORMAT target by textureLoad, as linear rgba.
const SampleReader = {
    create(world: World) {
        const module = world.gpu.device.createShaderModule({
            code: /* wgsl */ `
@group(0) @binding(0) var image: texture_multisampled_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
    for (var s = 0u; s < 4u; s++) {
        out[(id.y * ${SIDE}u + id.x) * 4u + s] = textureLoad(image, id.xy, s);
    }
}`,
        });
        return world.gpu.device.createComputePipeline({
            label: "base-color-sample-reader",
            layout: "auto",
            compute: { module, entryPoint: "main" },
        });
    },
};
// [pixel][sample][channel] of a 4-sample target.
async function samples(world: World, texture: GPUTexture): Promise<number[][][]> {
    const device = world.gpu.device;
    const count = 4;
    const pipeline = world.resource(SampleReader);
    const bytes = SIDE * SIDE * count * 16;
    const out = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const read = device.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
            { binding: 0, resource: texture.createView() },
            { binding: 1, resource: { buffer: out } },
        ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(SIDE, SIDE);
    pass.end();
    encoder.copyBufferToBuffer(out, 0, read, 0, bytes);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(read.getMappedRange().slice(0));
    read.destroy();
    out.destroy();
    return Array.from({ length: SIDE * SIDE }, (_, p) =>
        Array.from({ length: count }, (_, s) =>
            Array.from(values.subarray((p * count + s) * 4, (p * count + s) * 4 + 4)),
        ),
    );
}
const linear = (byte: number) => {
    const c = byte / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};

test("an antialiased camera's base color samples hold their own surface or nothing, unresolved", async () => {
    const { world } = subjects()[0];
    await stepChecked(world);
    const targets = world.resource(viewTargetsKey);
    const texture = targets.baseColor.get(cameras.multisampled)!.texture;
    expect(texture.sampleCount).toBe(4);
    expect(targets.depth.get(cameras.multisampled)!.sampleCount).toBe(4);
    const pixels = await samples(world, texture);
    // Each sample holds the quad at alpha 1 or is empty.
    const kinds = pixels.map((pixel) =>
        pixel.map((sample) =>
            sample.every((v) => v === 0) ? "empty" : sample[3] === 1 ? "quad" : "alpha",
        ),
    );
    expect(new Set<string>(kinds.flat())).toEqual(new Set(["quad", "empty"]));
    // Samples at the quad's edges differ within one pixel.
    expect(kinds.filter((pixel) => new Set(pixel).size > 1).length).toBeGreaterThan(0);
    // Inside the image's left half every sample loads its linear rgb.
    const left = LEFT.slice(0, 3).map(linear);
    for (const sample of pixels[16 * SIDE + 9]!)
        expect(sample.map((v, i) => (i < 3 ? Math.abs(v - left[i]!) < 0.01 : v))).toEqual([
            true,
            true,
            true,
            1,
        ]);
    expect(kinds[0]).toEqual(["empty", "empty", "empty", "empty"]);
});

test("a camera without BaseColorPrepass allocates and publishes no base color target", () => {
    const { world } = subjects()[0];
    const device = world.gpu.device;
    const createTexture = device.createTexture.bind(device);
    const labels: string[] = [];
    device.createTexture = (descriptor) => {
        labels.push(descriptor.label ?? "");
        return createTexture(descriptor);
    };
    let fresh = 0;
    try {
        fresh = camera(world, AT.texture, 0, NormalPrepass);
        world.step(1 / 60);
    } finally {
        device.createTexture = createTexture;
    }
    expect(labels).toContain(`standard-normal-${fresh}`);
    expect(labels.filter((label) => label.startsWith("standard-base-color"))).toEqual([]);
    const targets = world.resource(viewTargetsKey);
    for (const eid of [fresh, cameras.normals]) {
        expect(targets.baseColor.has(eid)).toBe(false);
        expect(world.resource(Views).get(eid)!.baseColor).toBeNull();
    }
    expect(targets.depth.get(fresh)!.colorAttachments).toHaveLength(1);
    expect(targets.depth.get(fresh)!.baseColorAttachment).toBeNull();
    world.destroy(fresh);
    world.step(1 / 60);

    // Once no camera holds a base color target, no camera's frame touches the base color map. The
    // combined camera drops all three requests, so no unwarmed normal-and-entity variant compiles.
    const requesting = [...world.query([BaseColorPrepass])];
    for (const eid of requesting) world.remove(eid, BaseColorPrepass);
    world.remove(cameras.all, NormalPrepass);
    world.remove(cameras.all, EntityPrepass);
    world.step(1 / 60);
    expect(targets.baseColor.size).toBe(0);
    const touches = (["get", "has", "delete", "set"] as const).map((method) =>
        spyOn(targets.baseColor, method),
    );
    try {
        world.step(1 / 60);
        expect(touches.map((spy) => spy.mock.calls.length)).toEqual([0, 0, 0, 0]);
    } finally {
        for (const spy of touches) spy.mockRestore();
        for (const eid of requesting) world.add(eid, BaseColorPrepass);
        world.add(cameras.all, NormalPrepass);
        world.add(cameras.all, EntityPrepass);
    }
    world.step(1 / 60);
});

test("removing BaseColorPrepass retires its target", () => {
    const { world } = subjects()[0];
    world.remove(cameras.texture, BaseColorPrepass);
    world.step(1 / 60);
    expect(world.resource(viewTargetsKey).baseColor.has(cameras.texture)).toBe(false);
    expect(world.resource(Views).get(cameras.texture)!.baseColor).toBeNull();
    world.add(cameras.texture, BaseColorPrepass);
    world.step(1 / 60);
});

for (const label of ["baseColor", "all"] as const)
    test(`a peer prepass draw writes its base color over what it occludes (${label})`, async () => {
        const { world } = subjects()[1];
        await stepChecked(world);
        const texels = await baseColors(world, peerCameras[label]);
        near(at(texels, 10), [QUARTER, HALF, 255, 255]);
        expect(at(texels, 22)).toEqual([255, 255, 255, 255]);
    });
