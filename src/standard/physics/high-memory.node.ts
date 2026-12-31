import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Body, BodyType, Hulls, PhysicsMeshes, Shape, ShapeKind } from "../../core/physics";
import { Transform } from "../../core/transform";
import { createApp } from "../../engine/app";
import { getContactData, PhysicsWorldDefinition, StandardPhysicsPlugin } from ".";
import { artifact, kernel } from "./kernel/kernel";

setDefaultTimeout(TIMEOUT.node);

/** Falling boxes' heights after a few ticks, and the lowest's contact with the ground, with the shared
 * memory first grown to `floor` bytes. */
async function heights(floor: number) {
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin],
        setup(world) {
            Object.assign(world.resource(PhysicsWorldDefinition), {
                workerCount: 1,
                maximumMemory: 2 ** 32,
            });
        },
    });
    try {
        const world = app.world;
        expect(artifact(world)).toBe("shared");
        const memory = kernel(world).memory;
        if (memory.buffer.byteLength < floor)
            memory.grow((floor - memory.buffer.byteLength) / 65536);
        const geometry = world.resource(Hulls).add({ name: "box", halfExtents: [0.5, 0.5, 0.5] });
        const mesh = world.resource(PhysicsMeshes).add({
            name: "grid",
            // Too large an image for the memory below 2 GiB to hold.
            grid: { xCount: 200, zCount: 200, cellWidth: 1, materialCount: 1, identifyEdges: true },
        });
        const patch = world.create();
        world.add(patch, Transform, { translation: [-20, 0, 0] });
        world.add(patch, Body);
        world.add(patch, Shape, { kind: ShapeKind.Mesh, geometry: mesh });
        const ball = world.create();
        world.add(ball, Transform, { translation: [-20.25, 0.45, 0.25] });
        world.add(ball, Body, { type: BodyType.Dynamic });
        world.add(ball, Shape, { kind: ShapeKind.Sphere, radius: 0.5 });
        const ground = world.create();
        world.add(ground, Transform, { translation: [64, 1, 0], scale: [140, 1, 4] });
        world.add(ground, Body);
        world.add(ground, Shape);
        const bodies: number[] = [];
        for (let i = 0; i < 4000; i++) {
            const eid = world.create();
            world.add(eid, Transform, {
                translation: [(i % 64) * 2, 2 + Math.floor(i / 64) * 2, 0],
            });
            world.add(eid, Body, { type: BodyType.Dynamic });
            world.add(eid, Shape, { geometry });
            bodies.push(eid);
        }
        for (let i = 0; i < 10; i++) world.tick();
        return {
            y: bodies.map((eid) => world.get(eid, Transform)!.translation[1]),
            contact: structuredClone(getContactData(world, ground, bodies[0]!)),
            onMesh: structuredClone(getContactData(world, patch, ball)),
            bytes: memory.buffer.byteLength,
        };
    } finally {
        app.dispose();
    }
}

test("the shared kernel reads columns it allocates above 2 GiB", async () => {
    const low = await heights(0);
    // Memory grown past 2 GiB first, so every allocation the scene grows lands above it, at
    // addresses its exports return as negative int32.
    const high = await heights(2 ** 31);
    expect(high.bytes).toBeGreaterThan(2 ** 31);
    expect(high.y).toEqual(low.y);
    expect(high.y.at(-1)).toBeLessThan(2 + Math.floor(3999 / 64) * 2);
    expect(high.contact).toEqual(low.contact);
    expect(high.onMesh).toEqual(low.onMesh);
    expect(high.onMesh?.manifolds[0]?.points[0]?.totalNormalImpulse).toBeGreaterThan(0);
    expect(high.contact?.manifolds[0]?.points[0]?.totalNormalImpulse).toBeGreaterThan(0);
});
