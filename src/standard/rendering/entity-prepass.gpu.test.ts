import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    Camera,
    DEPTH_FORMAT,
    ENTITY_FORMAT,
    EntityPrepass,
    NORMAL_FORMAT,
    NormalPrepass,
    RenderPhases,
    Views,
} from "../../core/rendering";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import { type Plugin, precompile, probeTexture, type World } from "../../engine";
import { StandardRenderer } from "./forward";
import {
    AlphaMode,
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
const NO_ENTITY = 0xffffffff;
// A vertex function with a varying takes the generated varying vertex entry, not the TGSL one.
const TintedParameters = d.struct({ color: d.vec4f });
const Tinted = materialType({
    name: "EntityTinted",
    parameters: TintedParameters,
    defaults: { color: d.vec4f(1) },
    depthPass: { prepass: true },
    varyings: { tint: d.vec4f },
    vertex: (input) => {
        "use gpu";
        return { world: input.world, worldNormal: input.worldNormal, tint: input.parameters.color };
    },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.tint);
    },
});
const Unprepassed = materialType({
    name: "EntityUnprepassed",
    parameters: TintedParameters,
    defaults: { color: d.vec4f(1) },
    depthPass: { prepass: false },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.parameters.color);
    },
});
// Row 16, left to right: opaque, masked, vertex-function; columns hold each box's projected center.
// In front of them at z 1.5: a masked box whose alpha is below its cutoff, a blended box and a
// depthPass.prepass false box, none of which may hide the box behind. Row 25: alpha-to-coverage.
const meshes: number[] = [];
const columns = [6, 16, 26];
let coverage = 0;
const cameras = { entities: 0, both: 0, normals: 0, multisampled: 0 };
function camera(world: World, antialias: number, ...requests: (typeof EntityPrepass)[]) {
    const eid = world.create();
    world.add(eid, Transform, { translation: [0, 0, 5, 0] });
    world.add(eid, Camera, { antialias });
    world.add(eid, StandardRenderer);
    for (const request of requests) world.add(eid, request);
    attachTexture(world, eid, { width: SIDE, height: SIDE });
    return eid;
}
function scene(world: World) {
    const materials = world.resource(Materials);
    const subjects = [
        materials.add(StandardMaterial()),
        materials.add(StandardMaterial(), { alphaMode: AlphaMode.Mask(0.5) }),
        world.resource(Tinted).add({ color: d.vec4f(1) }),
    ];
    const box = (translation: [number, number, number], material: (typeof subjects)[number]) => {
        const eid = world.create();
        world.add(eid, Transform, { translation: [...translation, 0] });
        world.add(eid, MeshInstance);
        world.add(eid, MeshMaterial, material);
        return eid;
    };
    for (let i = 0; i < subjects.length; i++) meshes.push(box([(i - 1) * 1.5, 0, 0], subjects[i]!));
    const fronts = [
        materials.add(StandardMaterial({ baseColor: [1, 1, 1, 0.2] }), {
            alphaMode: AlphaMode.Mask(0.5),
        }),
        materials.add(StandardMaterial({ baseColor: [1, 1, 1, 0.5] }), {
            alphaMode: AlphaMode.Blend,
        }),
        world.resource(Unprepassed).add({ color: d.vec4f(1) }),
    ];
    for (let i = 0; i < fronts.length; i++) box([(i - 1) * 1.5, 0, 1.5], fronts[i]!);
    coverage = box(
        [0, -1.5, 0],
        materials.add(StandardMaterial(), { alphaMode: AlphaMode.AlphaToCoverage }),
    );
    cameras.entities = camera(world, 0, EntityPrepass);
    cameras.both = camera(world, 0, EntityPrepass, NormalPrepass);
    cameras.normals = camera(world, 0, NormalPrepass);
    cameras.multisampled = camera(world, 1);
}
// A peer PhaseRenderer drawing depth with no entity over the left half of the view, in front of
// standard's box, under each entity-enabled target layout.
const peerVertex = tgpu.vertexFn({
    in: { vidx: d.builtin.vertexIndex },
    out: { pos: d.builtin.position },
})(/* wgsl */ `{
    let corners = array<vec2f, 6>(vec2f(-1, -1), vec2f(0, -1), vec2f(0, 1), vec2f(-1, -1), vec2f(0, 1), vec2f(-1, 1));
    var out: Out;
    out.pos = vec4f(corners[in.vidx], 0.9, 1);
    return out;
}`);
const peerEntity = tgpu.fragmentFn({ in: {}, out: { entity: d.vec4u } })(/* wgsl */ `{
    var out: Out;
    out.entity = vec4u(0xffffffffu, 0u, 0u, 0u);
    return out;
}`);
const peerBoth = tgpu.fragmentFn({
    in: {},
    out: { color: d.location(0, d.vec4f), entity: d.location(1, d.vec4u) },
})(/* wgsl */ `{
    var out: Out;
    out.color = vec4f(0.5, 0.5, 1, 1);
    out.entity = vec4u(0xffffffffu, 0u, 0u, 0u);
    return out;
}`);
const peerCameras = { entities: 0, both: 0 };
let peerBox = 0;
const PeerPipelines = {
    create(world: World) {
        const depthStencil = {
            format: DEPTH_FORMAT,
            depthWriteEnabled: true,
            depthCompare: "greater" as const,
        };
        const entity = world.gpu.root
            .createRenderPipeline({
                vertex: peerVertex,
                fragment: peerEntity,
                targets: { entity: { format: ENTITY_FORMAT } },
                depthStencil,
            })
            .$name("peer-prepass-entities");
        const both = world.gpu.root
            .createRenderPipeline({
                vertex: peerVertex,
                fragment: peerBoth,
                targets: {
                    color: { format: NORMAL_FORMAT },
                    entity: { format: ENTITY_FORMAT },
                },
                depthStencil,
            })
            .$name("peer-prepass-both");
        precompile(world, "peer-prepass", () => [entity, both]);
        return { entity, both };
    },
};
const PeerPlugin: Plugin = {
    name: "PeerPrepass",
    dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
    initialize(world) {
        peerBox = world.create();
        world.add(peerBox, Transform, { scale: [3, 3, 1, 0] });
        world.add(peerBox, MeshInstance);
        world.add(peerBox, MeshMaterial, world.resource(Materials).add(StandardMaterial()));
        peerCameras.entities = camera(world, 0, EntityPrepass);
        peerCameras.both = camera(world, 0, EntityPrepass, NormalPrepass);
        world.resource(RenderPhases).push({
            prepass(world, _eid, view, pass) {
                if (!view.entities) return;
                const pipelines = world.resource(PeerPipelines);
                const pipeline = view.normal ? pipelines.both : pipelines.entity;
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
            MaterialPlugin(Tinted),
            MaterialPlugin(Unprepassed),
            {
                name: "EntityScene",
                dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
                initialize: scene,
            },
        ],
    },
    { defaults: false, plugins: [StandardRenderingPlugin, MeshRenderPlugin, PeerPlugin] },
]);
async function entities(world: World, camera: number): Promise<Uint32Array> {
    const target = world.resource(viewTargetsKey).entities.get(camera);
    expect(target).toBeDefined();
    return new Uint32Array((await probeTexture(world, target!.texture)).bytes);
}
const at = (texels: Uint32Array, x: number, y = 16) => texels[y * SIDE + x];

for (const label of ["entities", "both"] as const)
    test(`EntityPrepass reads each box as its entity and the clear as no entity (${label})`, async () => {
        const { world } = subjects()[0];
        world.gpu.device.pushErrorScope("validation");
        world.step(1 / 60);
        expect(await world.gpu.device.popErrorScope()).toBeNull();
        const texels = await entities(world, cameras[label]);
        expect(columns.map((x) => at(texels, x))).toEqual(meshes);
        expect(at(texels, 16, 25)).toBe(coverage);
        expect(at(texels, 0, 0)).toBe(NO_ENTITY);
        expect(new Set(texels)).toEqual(new Set([...meshes, coverage, NO_ENTITY]));
        expect(world.resource(Views).get(cameras[label])!.entities).not.toBeNull();
    });

test("an entity request beside normals keeps the normal target first", async () => {
    const { world } = subjects()[0];
    world.step(1 / 60);
    const normal = world.resource(viewTargetsKey).normal.get(cameras.both)!;
    const packed = new DataView((await probeTexture(world, normal.texture)).bytes).getUint32(
        (16 * SIDE + 16) * 4,
        true,
    );
    const z = (((packed >>> 20) & 1023) / 1023) * 2 - 1;
    expect(z).toBeGreaterThan(0.99);
});

test("a camera without EntityPrepass allocates and publishes no entity target", () => {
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
        fresh = camera(world, 0, NormalPrepass);
        world.step(1 / 60);
    } finally {
        device.createTexture = createTexture;
    }
    expect(labels).toContain(`standard-normal-${fresh}`);
    expect(labels.filter((label) => label.startsWith("standard-entities"))).toEqual([]);
    const targets = world.resource(viewTargetsKey);
    for (const eid of [fresh, cameras.normals, cameras.multisampled]) {
        expect(targets.entities.has(eid)).toBe(false);
        expect(world.resource(Views).get(eid)!.entities).toBeNull();
    }
    expect(targets.depth.get(fresh)!.colorAttachments).toHaveLength(1);
    expect(targets.depth.get(fresh)!.entityAttachment).toBeNull();
    world.destroy(fresh);
    world.step(1 / 60);

    // Once no camera holds an entity target, no camera's frame touches the entity map.
    for (const eid of [cameras.entities, cameras.both]) world.remove(eid, EntityPrepass);
    world.step(1 / 60);
    expect(targets.entities.size).toBe(0);
    const touches = (["get", "has", "delete", "set"] as const).map((method) =>
        spyOn(targets.entities, method),
    );
    try {
        world.step(1 / 60);
        expect(touches.map((spy) => spy.mock.calls.length)).toEqual([0, 0, 0, 0]);
    } finally {
        for (const spy of touches) spy.mockRestore();
        for (const eid of [cameras.entities, cameras.both]) world.add(eid, EntityPrepass);
    }
    world.step(1 / 60);
});

test("removing EntityPrepass retires its target", () => {
    const { world } = subjects()[0];
    world.remove(cameras.entities, EntityPrepass);
    world.step(1 / 60);
    expect(world.resource(viewTargetsKey).entities.has(cameras.entities)).toBe(false);
    expect(world.resource(Views).get(cameras.entities)!.entities).toBeNull();
    world.add(cameras.entities, EntityPrepass);
    world.step(1 / 60);
});

test("EntityPrepass on an antialiased camera is refused", () => {
    const { world } = subjects()[0];
    world.add(cameras.multisampled, EntityPrepass);
    try {
        expect(() => world.step(1 / 60)).toThrow("requires Camera.antialias 0");
    } finally {
        world.remove(cameras.multisampled, EntityPrepass);
    }
    world.step(1 / 60);
});

test("a recycled eid's first frame clears its old footprint and names its new one", async () => {
    const { world } = subjects()[0];
    const old = meshes[0]!;
    const material = world.get(old, MeshMaterial)!;
    world.destroy(old);
    const eid = world.create();
    expect(eid).toBe(old);
    world.add(eid, Transform, { translation: [-1.5, 1.5, 0, 0] });
    world.add(eid, MeshInstance);
    world.add(eid, MeshMaterial, material);
    world.step(1 / 60);
    const texels = await entities(world, cameras.entities);
    expect(at(texels, 6)).toBe(NO_ENTITY);
    expect(at(texels, 6, 8)).toBe(eid);
});

for (const label of ["entities", "both"] as const)
    test(`a peer prepass draw with no entity hides the entity it occludes (${label})`, async () => {
        const { world } = subjects()[1];
        world.gpu.device.pushErrorScope("validation");
        world.step(1 / 60);
        expect(await world.gpu.device.popErrorScope()).toBeNull();
        const texels = await entities(world, peerCameras[label]);
        expect(at(texels, 10)).toBe(NO_ENTITY);
        expect(at(texels, 22)).toBe(peerBox);
    });
