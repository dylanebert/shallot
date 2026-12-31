import { expect, setDefaultTimeout, test } from "bun:test";

import { TIMEOUT } from "@dylanebert/shallot/testing";

setDefaultTimeout(TIMEOUT.gpu);

import * as d from "typegpu/data";
import { createTestGpuApp, gpuApps } from "../../../scripts/gpu.fixture";
import { expectWarning } from "../../../scripts/test-console";
import { MeshInstance } from "../../core/mesh";
import {
    AmbientLight,
    attachTexture,
    BeginFrameSystem,
    Camera,
    captureTexture,
    DirectionalLight,
    detachView,
    PointLight,
    PrepareViewsSystem,
    SpotLight,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { lookAtRotation, type World } from "../../engine";
import { probeBuffer, rawDevice } from "../../engine/runtime";
import { pointShadowCasters } from "./atlas";
import { preparePipelines, StandardRenderer } from "./forward";
import { StandardRenderingPlugin } from "./index";
import { Materials, MeshMaterial, StandardMaterial } from "./material";
import { AlphaMode } from "./material-type";
import { MeshRenderPlugin } from "./mesh-render";
import { DrawIndexedIndirect, Draws } from "./registry";
import {
    cascadeComboEids,
    cascadeCount,
    cascadeFaceVP,
    PointShadows,
    pointComboEids,
    pointFaceVP,
} from "./shadows";

const rendering = { defaults: false, plugins: [StandardRenderingPlugin, MeshRenderPlugin] };
const subjects = gpuApps(
    import.meta.path,
    Array.from({ length: 10 }, () => rendering),
);

// a cube on a floor under a shadowed sun with default cascade fields, drawn by a 32×32 camera
function renderedScene(world: World): { camera: number; sun: number } {
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 3, 8, 0] });
    world.add(camera, Camera);
    world.add(camera, StandardRenderer);
    attachTexture(world, camera, { width: 32, height: 32 });
    const material = world.resource(Materials).add(StandardMaterial());
    const floor = world.create();
    world.add(floor, Transform, { translation: [0, -0.5, 0, 0], scale: [40, 0.2, 40, 0] });
    world.add(floor, MeshInstance);
    world.add(floor, MeshMaterial, material);
    const cube = world.create();
    world.add(cube, Transform, { translation: [0, 0.5, 0, 0] });
    world.add(cube, MeshInstance);
    world.add(cube, MeshMaterial, material);
    const sun = world.create();
    world.add(sun, Transform, { rotation: lookAtRotation(0, 0, 0, -0.4, -1, -0.55) });
    world.add(sun, DirectionalLight);
    world.storage(DirectionalLight).shadowMapsEnabled.set(sun, 1);
    return { camera, sun };
}

// one frame; returns the validation error, if any
async function frame(world: World): Promise<string | null> {
    world.gpu.device.pushErrorScope("validation");
    world.step(0);
    return (await world.gpu.device.popErrorScope())?.message ?? null;
}

test("spawning an entity a frame under a casting sun and point light reallocates each re-gather list and its bind groups only as the high-water mark doubles, not every frame", async () => {
    const { world } = subjects()[0];
    renderedScene(world);
    const point = world.create();
    world.add(point, Transform, { translation: [2, 2, 3, 0] });
    world.add(point, PointLight, { intensity: 315225.92, range: 10 });
    world.storage(PointLight).shadowMapsEnabled.set(point, 1);
    expect(await frame(world)).toBeNull();

    const device = world.gpu.device;
    const createBuffer = device.createBuffer.bind(device);
    const createBindGroup = device.createBindGroup.bind(device);
    const lists = { "standard-cascade-regather-eids": 0, "standard-point-regather-eids": 0 };
    let groups = 0;
    let firstFrameGroups = 0;
    device.createBuffer = (descriptor) => {
        const label = descriptor.label as keyof typeof lists;
        if (label in lists) lists[label]++;
        return createBuffer(descriptor);
    };
    device.createBindGroup = (descriptor) => {
        groups++;
        return createBindGroup(descriptor);
    };
    const start = world.entityHighWater;
    device.pushErrorScope("validation");
    try {
        for (let frame = 0; frame < 100; frame++) {
            world.create();
            world.step(0);
            if (frame === 0) firstFrameGroups = groups;
        }
    } finally {
        device.createBuffer = createBuffer;
        device.createBindGroup = createBindGroup;
    }
    expect((await device.popErrorScope())?.message ?? null).toBeNull();

    // one growth per doubling of the high-water mark across the run, plus the first spawn's
    const growths = Math.ceil(Math.log2(world.entityHighWater / start)) + 1;
    expect(lists["standard-cascade-regather-eids"]).toBeGreaterThan(0);
    expect(lists["standard-point-regather-eids"]).toBeGreaterThan(0);
    expect(lists["standard-cascade-regather-eids"]).toBeLessThanOrEqual(growths);
    expect(lists["standard-point-regather-eids"]).toBeLessThanOrEqual(growths);
    expect(groups).toBeLessThanOrEqual(growths * firstFrameGroups);
});

// a point and a spot light casting beside the cube, both shadowing
function localLights(
    world: World,
    point: [number, number, number],
    spot: [number, number, number],
): { point: number; spot: number } {
    const pointEid = world.create();
    world.add(pointEid, Transform, { translation: point });
    world.add(pointEid, PointLight, { intensity: 315225.92, range: 10 });
    world.storage(PointLight).shadowMapsEnabled.set(pointEid, 1);
    const spotEid = world.create();
    world.add(spotEid, Transform, {
        translation: [-2, 3, 2, 0],
        rotation: lookAtRotation(-2, 3, 2, spot[0], spot[1], spot[2]),
    });
    world.add(spotEid, SpotLight, { intensity: 315225.92, range: 12 });
    world.storage(SpotLight).shadowMapsEnabled.set(spotEid, 1);
    return { point: pointEid, spot: spotEid };
}

test("the first frame after a casting sun turns matches a fresh frame of the turned sun", async () => {
    const [changed, fresh] = subjects().slice(1, 3);
    const scene = renderedScene(changed.world);
    expect(await frame(changed.world)).toBeNull();
    changed.world
        .storage(Transform)
        .rotation.set(scene.sun, ...lookAtRotation(0, 0, 0, 0.6, -1, 0.3));
    changed.world.step(0);

    const reference = renderedScene(fresh.world);
    fresh.world
        .storage(Transform)
        .rotation.set(reference.sun, ...lookAtRotation(0, 0, 0, 0.6, -1, 0.3));
    expect(await frame(fresh.world)).toBeNull();
    expect((await captureTexture(changed.world, scene.camera)).rgba).toEqual(
        (await captureTexture(fresh.world, reference.camera)).rgba,
    );
});

test("the first frame after a casting point light moves and a casting spot light turns matches a fresh frame of both", async () => {
    const [changed, fresh] = subjects().slice(3, 5);
    const scene = renderedScene(changed.world);
    changed.world.storage(DirectionalLight).shadowMapsEnabled.set(scene.sun, 0);
    const lights = localLights(changed.world, [2, 2, 3], [0, 0, 0]);
    expect(await frame(changed.world)).toBeNull();
    changed.world.storage(Transform).translation.set(lights.point, -2, 2, 3, 0);
    changed.world
        .storage(Transform)
        .rotation.set(lights.spot, ...lookAtRotation(-2, 3, 2, 2, 0, -1));
    changed.world.step(0);

    const reference = renderedScene(fresh.world);
    fresh.world.storage(DirectionalLight).shadowMapsEnabled.set(reference.sun, 0);
    localLights(fresh.world, [-2, 2, 3], [2, 0, -1]);
    expect(await frame(fresh.world)).toBeNull();
    expect((await captureTexture(changed.world, scene.camera)).rgba).toEqual(
        (await captureTexture(fresh.world, reference.camera)).rgba,
    );
});

test("a point shadow goes with the last mesh that cast it, though its receiver casts none", async () => {
    const { world } = subjects()[5]!;
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 0, 6] });
    world.add(camera, Camera);
    world.add(camera, StandardRenderer);
    world.add(camera, AmbientLight, { brightness: 0 });
    attachTexture(world, camera, { width: 32, height: 32 });
    const wall = world.create();
    world.add(wall, Transform, { translation: [0, 0, -1], scale: [20, 20, 0.2] });
    world.add(wall, MeshInstance);
    const glass = StandardMaterial({ baseColor: [1, 1, 1, 0.9] });
    const blend = world.resource(Materials).add(glass, { alphaMode: AlphaMode.Blend });
    world.add(wall, MeshMaterial, blend);
    const cube = world.create();
    world.add(cube, Transform, { translation: [0, 0, 1] });
    world.add(cube, MeshInstance);
    const light = world.create();
    world.add(light, Transform, { translation: [0.6, 0.6, 3] });
    world.add(light, PointLight, { intensity: 788064.8, range: 20, shadowMapsEnabled: 1 });
    await preparePipelines(world);
    /** A wall pixel in the cube's shadow, and one beside it. */
    const wallPixels = async () => {
        world.step(0);
        const { rgba } = await captureTexture(world, camera);
        return [rgba[(22 * 32 + 12) * 4]!, rgba[(22 * 32 + 28) * 4]!];
    };
    const [shadowed, beside] = await wallPixels();
    expect(shadowed!).toBeLessThan(beside! / 2);
    world.remove(cube, MeshInstance);
    const uncovered = await wallPixels();
    world.storage(PointLight).shadowMapsEnabled.set(light, 0);
    expect(uncovered).toEqual(await wallPixels());
});

test("a caster outranks a brighter light by the margin only while the last submitted draw cast it", async () => {
    const { world } = subjects()[6]!;
    world.resource(PointShadows).casters = 1;
    const camera = world.create();
    world.add(camera, Transform);
    world.add(camera, Camera);
    world.add(camera, StandardRenderer);
    attachTexture(world, camera, { width: 8, height: 8 });
    const [first, second] = [100, 120].map((intensity) => {
        const eid = world.create();
        world.add(eid, Transform, { translation: [0, 0, 3] });
        world.add(eid, PointLight, { intensity, range: 10, shadowMapsEnabled: 1 });
        return eid;
    }) as [number, number];
    const mesh = world.create();
    world.add(mesh, Transform);
    world.add(mesh, MeshInstance);
    const light = world.storage(PointLight);
    let dropped = false;
    world.addSystem({
        group: "draw",
        last: true,
        update() {
            if (dropped) throw new Error("dropped");
        },
    });
    const caster = async () => {
        world.step(0);
        const { bytes } = await probeBuffer(world, pointShadowCasters(world)!, { size: 16 });
        return new Float32Array(bytes)[3];
    };
    for (let i = 0; i < 2; i++) expectWarning(/2 shadowed point lights exceed the 1 caster cap/);
    light.shadowMapsEnabled.set(second, 0);
    expect(await caster()).toBe(first);
    light.shadowMapsEnabled.set(second, 1);
    expect(await caster()).toBe(first);

    light.intensity.set(second, 500);
    dropped = true;
    expect(() => world.step(0)).toThrow("dropped");
    dropped = false;
    light.intensity.set(second, 120);
    expect(await caster()).toBe(first);

    for (const eid of [first, second]) light.shadowMapsEnabled.set(eid, 0);
    expect(await caster()).toBe(-1);
    for (const eid of [first, second]) light.shadowMapsEnabled.set(eid, 1);
    expect(await caster()).toBe(second);
});

test("no cascade is fit once the only standard camera goes inactive", () => {
    const { world } = subjects()[7]!;
    const { camera } = renderedScene(world);
    world.step(0);
    expect(cascadeCount(world)).toBe(4);
    world.storage(Camera).active.set(camera, 0);
    world.step(0);
    expect(cascadeCount(world)).toBe(0);
});

test("each pass that lights and shadows a frame is timed, and a second source of casters shadows the sun but not a point light", async () => {
    const { world } = subjects()[8]!;
    renderedScene(world);
    const light = world.create();
    world.add(light, Transform, { translation: [2, 2, 3] });
    world.add(light, PointLight, { range: 10, shadowMapsEnabled: 1 });
    // A blended mesh casts nothing, so its draw takes no place among the casters.
    const glass = world.create();
    world.add(glass, Transform);
    world.add(glass, MeshInstance);
    const blend = world.resource(Materials).add(StandardMaterial(), { alphaMode: AlphaMode.Blend });
    world.add(glass, MeshMaterial, blend);
    await preparePipelines(world);
    let timed: string[] = [];
    let drawn: Record<string, number> = {};
    world.gpu.span = (name) => void timed.push(name);
    world.gpu.indirect = (name, count) => {
        drawn[name] = count;
    };
    const casters = async () => {
        timed = [];
        drawn = {};
        expect(await frame(world)).toBeNull();
        return [drawn["standard:pointshadow"], drawn["standard:cascadeshadow"]];
    };
    expect(await casters()).toEqual([1, 1]);
    expect(timed.filter((name) => /^(cluster|light):|shadow|regather/.test(name)).sort()).toEqual([
        "cluster:aabbs",
        "light:allocate-global",
        "light:allocate-local",
        "light:compact",
        "light:count",
        "light:populate",
        "light:z-slice",
        "standard:cascaderegather",
        "standard:cascadeshadow",
        "standard:pointregather",
        "standard:pointshadow",
    ]);

    await casters();
    expect(timed).not.toContain("cluster:aabbs");

    const draws = world.resource(Draws);
    const [draw] = [...draws].filter(({ alphaPipelineKey }) => alphaPipelineKey === 0);
    const indirect = world.gpu.root
        .createBuffer(d.arrayOf(DrawIndexedIndirect, d.sizeOf(draw!.args.indirect.dataType) / 20))
        .$usage("indirect", "storage");
    for (let episode = 0; episode < 2; episode++) {
        for (const name of ["second", "third"])
            draws.register({ ...draw!, name, args: { ...draw!.args, indirect } });
        expectWarning(/^standard: 2 point-shadow caster\(s\) dropped/);
        for (let i = 0; i < 2; i++) {
            expect(await casters()).toEqual([1, 3]);
            // Each source is gathered by itself.
            expect(timed.filter((name) => name === "standard:cascaderegather")).toHaveLength(2);
        }
        for (const name of ["second", "third"]) draws.delete(name);
        expect(await casters()).toEqual([1, 1]);
    }
});

test("a shadow camera without a view leaves the others their own tiles", async () => {
    const { world } = subjects()[9]!;
    renderedScene(world);
    const light = world.create();
    world.add(light, Transform, { translation: [2, 2, 3] });
    world.add(light, PointLight, { range: 10, shadowMapsEnabled: 1 });
    world.addSystem({
        name: "lose-views",
        group: "draw",
        first: true,
        after: [PrepareViewsSystem],
        before: [BeginFrameSystem],
        update() {
            detachView(world, pointComboEids(world)[0]!);
            detachView(world, cascadeComboEids(world)[1]!);
        },
    });
    const { queue } = world.gpu.device;
    const write = queue.writeBuffer.bind(queue);
    const wrote = new Map<string, number[]>();
    queue.writeBuffer = ((
        buffer: GPUBuffer,
        at: number,
        data: Float32Array,
        from = 0,
        size?: number,
    ) => {
        write(buffer, at, data as Float32Array<ArrayBuffer>, from, size);
        if (ArrayBuffer.isView(data)) wrote.set(buffer.label, [...data.subarray(from, size)]);
    }) as GPUQueue["writeBuffer"];
    expectWarning(/^standard: 1 combo view\(s\) missing/);
    for (let i = 0; i < 2; i++) expect(await frame(world)).toBeNull();
    const rows = (of: ArrayLike<number>, width: number, kept: number[]) =>
        kept.flatMap((row) => Array.from(of).slice(row * width, (row + 1) * width));
    const [faces, cascades] = [
        [1, 2, 3, 4, 5],
        [0, 2, 3],
    ] as const;
    expect(wrote.get("standard-point-facevp")).toEqual(rows(pointFaceVP(world), 16, [...faces]));
    expect(wrote.get("standard-point-combometa")).toEqual(
        faces.flatMap((face) => [0, face, 2048, 0]),
    );
    expect(wrote.get("standard-cascade-vp")).toEqual(rows(cascadeFaceVP(world), 16, [...cascades]));
    expect(wrote.get("standard-cascade-meta")).toEqual(cascades.flatMap((i) => [i, 0, 4096, 0]));
});

test("a disposed world leaves none of the buffers and textures it drew with", async () => {
    const { device } = subjects()[0]!.world.gpu;
    const live = new Set<string>();
    const native = rawDevice(device);
    const { createBuffer, createTexture } = native;
    const watch = <T extends GPUBuffer | GPUTexture>(resource: T): T => {
        const name = `${live.size} ${resource.label}`;
        live.add(name);
        const destroy = resource.destroy.bind(resource);
        resource.destroy = () => {
            live.delete(name);
            destroy();
        };
        return resource;
    };
    native.createBuffer = (descriptor) => watch(createBuffer.call(native, descriptor));
    native.createTexture = (descriptor) => watch(createTexture.call(native, descriptor));
    try {
        const app = await createTestGpuApp({ ...rendering, device: native });
        renderedScene(app.world);
        localLights(app.world, [2, 2, 3], [0, 0, 0]);
        app.world.step(0);
        expect(live.size).toBeGreaterThan(20);
        await native.queue.onSubmittedWorkDone();
        app.dispose();
        expect([...live]).toEqual([]);
    } finally {
        Object.assign(native, { createBuffer, createTexture });
    }
});
