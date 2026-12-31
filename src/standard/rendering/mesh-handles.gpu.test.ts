import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { Meshes, MeshInstance } from "../../core/mesh";
import { attachTexture, Camera, captureTexture } from "../../core/rendering";
import { Transform } from "../../core/transform";
import {
    Draws,
    MaterialPlugin,
    Materials,
    MeshMaterial,
    MeshRenderPlugin,
    materialType,
    StandardMaterial,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);

const plain = (name: string) =>
    materialType({
        name,
        parameters: d.struct({ value: d.f32 }),
        defaults: { value: 0 },
        fragment: () => {
            "use gpu";
            return d.vec4f(1);
        },
    });
const Plain = plain("Plain");
const Late = plain("Late");
const rendering = { defaults: false, plugins: [MeshRenderPlugin, StandardRenderingPlugin] };
const subjects = gpuApps(import.meta.path, [
    rendering,
    { defaults: false, plugins: [MeshRenderPlugin, MaterialPlugin(Plain)] },
]);

function quad(halfExtent: number): { vertices: Float32Array; indices: Uint32Array } {
    const vertices = new Float32Array([
        -halfExtent,
        -halfExtent,
        0,
        0,
        0,
        0,
        1,
        0,
        halfExtent,
        -halfExtent,
        0,
        1,
        0,
        0,
        1,
        0,
        halfExtent,
        halfExtent,
        0,
        1,
        0,
        0,
        1,
        1,
        -halfExtent,
        halfExtent,
        0,
        0,
        0,
        0,
        1,
        1,
    ]);
    return { vertices, indices: new Uint32Array([0, 1, 2, 0, 2, 3]) };
}

test("registering a mesh after warm writes the draw-args records once per view slot, and growing only the instance rows rewrites none", async () => {
    const { world } = subjects()[0];
    const cameras = [-50, 50].map((x) => {
        const camera = world.create();
        world.add(camera, Transform, { translation: [x, 0, 5, 0] });
        world.add(camera, Camera);
        world.add(camera, StandardRenderer);
        attachTexture(world, camera, { width: 64, height: 64 });
        return camera;
    });
    const material = world.resource(Materials).add(StandardMaterial({ emissive: [1, 1, 1] }));
    for (let i = 0; i < 20; i++) world.resource(Meshes).add({ name: `warm-${i}`, ...quad(0.1) });
    world.step(0);
    world.step(0);

    const queue = world.gpu.device.queue;
    const writeBuffer = queue.writeBuffer.bind(queue);
    let writes = 0;
    queue.writeBuffer = ((buffer: GPUBuffer, ...rest: unknown[]) => {
        if (buffer.label === "shallot-draw-args") writes++;
        return (writeBuffer as (...args: unknown[]) => void)(buffer, ...rest);
    }) as GPUQueue["writeBuffer"];
    try {
        // a mesh joins the pair dimension: every record moves, but one write per view slot carries them
        const mesh = world.resource(Meshes).add({ name: "late", ...quad(0.9) });
        const eid = world.create();
        world.add(eid, Transform, { translation: [-50, 0, 0, 0] });
        world.add(eid, MeshInstance, { mesh });
        world.add(eid, MeshMaterial, material);
        world.step(0);
        world.step(0);
        expect(writes).toBeGreaterThan(0);
        expect(writes).toBeLessThanOrEqual(cameras.length);
        expect(await coveredPixels(world, cameras[0]!)).toBeGreaterThan(100);

        // spawning past the instance table's capacity replaces the instance lists, not the draw args
        writes = 0;
        for (let i = 0; i < 300; i++) {
            const extra = world.create();
            world.add(extra, Transform, { translation: [50, 0, -100, 0] });
            world.add(extra, MeshInstance, { mesh });
            world.add(extra, MeshMaterial, material);
        }
        world.step(0);
        world.step(0);
        expect(writes).toBe(0);
        expect(await coveredPixels(world, cameras[0]!)).toBeGreaterThan(100);
    } finally {
        queue.writeBuffer = writeBuffer;
    }
});

test("an instance whose material type is not registered draws nothing, from its first frame or once it changes", () => {
    const { world } = subjects()[1]!;
    world.resource(Meshes).add({ name: "late", ...quad(0.1) });
    const eid = world.create();
    world.add(eid, Transform);
    world.add(eid, MeshInstance);
    world.step(0);
    expect(world.resource(Draws).size).toBe(0);
    world.add(eid, MeshMaterial, world.resource(Plain).add({ value: 0 }));
    world.step(0);
    expect(world.resource(Draws).size).toBe(1);
    // A type first used once the World runs registers then.
    world.storage(MeshMaterial).type.set(eid, world.resource(Late).add({ value: 0 }).type);
    world.step(0);
    expect([...world.resource(Draws)].map(({ material }) => material.type)).toEqual([
        world.storage(MeshMaterial).type.get(eid),
    ]);
    world.storage(MeshMaterial).type.set(eid, 99);
    world.step(0);
    expect(world.resource(Draws).size).toBe(0);
});

async function coveredPixels(world: ReturnType<typeof subjects>[0]["world"], camera: number) {
    const { rgba } = await captureTexture(world, camera);
    let covered = 0;
    for (let i = 0; i < rgba.length; i += 4) {
        if (rgba[i]! > 64 || rgba[i + 1]! > 64 || rgba[i + 2]! > 64) covered++;
    }
    return covered;
}
