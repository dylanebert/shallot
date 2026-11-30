import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import { attachTexture, Camera, EntityPrepass, NormalPrepass, Views } from "../../core/rendering";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import { probeTexture, type World } from "../../engine";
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
// Left to right: opaque, masked, vertex-function; columns hold each box's projected center.
const meshes: number[] = [];
const columns = [6, 16, 26];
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
    for (let i = 0; i < subjects.length; i++) {
        const eid = world.create();
        world.add(eid, Transform, { translation: [(i - 1) * 1.5, 0, 0, 0] });
        world.add(eid, MeshInstance);
        world.add(eid, MeshMaterial, subjects[i]!);
        meshes.push(eid);
    }
    cameras.entities = camera(world, 0, EntityPrepass);
    cameras.both = camera(world, 0, EntityPrepass, NormalPrepass);
    cameras.normals = camera(world, 0, NormalPrepass);
    cameras.multisampled = camera(world, 1);
}
const subjects = gpuApps(import.meta.path, [
    {
        defaults: false,
        plugins: [
            StandardRenderingPlugin,
            MeshRenderPlugin,
            MaterialPlugin(Tinted),
            {
                name: "EntityScene",
                dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
                initialize: scene,
            },
        ],
    },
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
        expect(at(texels, 0, 0)).toBe(NO_ENTITY);
        expect(new Set(texels)).toEqual(new Set([...meshes, NO_ENTITY]));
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
    world.destroy(fresh);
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
