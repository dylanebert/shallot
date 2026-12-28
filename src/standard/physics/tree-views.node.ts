import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Body, Shape, ShapeKind, SphericalJoint } from "../../core/physics";
import { Transform } from "../../core/transform";
import { World } from "../../engine";
import { createApp } from "../../engine/app";
import {
    castRayClosest,
    overlapAABB,
    type PhysicsQueryHit,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
} from ".";
import { restore, snapshot } from "./api/snapshot";
import { BodyType, defaultFilter } from "./common/types";
import { type Kernel, kernel, kernelState } from "./kernel/kernel";
import { createSphereShape, setShapeFilter } from "./shapes/shape";
import {
    createTestBody,
    createTestWorld,
    destroyTestWorld,
    stepTestWorld,
    testShapeDef,
} from "./testing";
import { bodyDisable, bodyEnable, bodySetTransform, bodySetType } from "./world/body";
import type { WorldState } from "./world/world";

setDefaultTimeout(TIMEOUT.node);

// The kernel writes every node of every tree when it is asked for their layout.
test("ticks, structural changes and queries never copy the broad-phase trees", async () => {
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = 1;
        },
    });
    try {
        const world = app.world;
        const real = kernel(world);
        let copies = 0;
        const counted = Object.create(real, {
            broadLayoutPtr: {
                value: () => {
                    copies++;
                    return real.broadLayoutPtr();
                },
            },
        }) as Kernel;
        kernelState(world).instance = counted;
        expect(kernel(world)).toBe(counted);

        const ball = (x: number, y: number, type: number, sensor = 0): number => {
            const eid = world.create();
            world.add(eid, Transform, { translation: [x, y, 0] });
            world.add(eid, Body, { type });
            world.add(eid, Shape, {
                kind: ShapeKind.Sphere,
                radius: 0.5,
                isSensor: sensor,
                enableSensorEvents: 1,
            });
            return eid;
        };
        for (let x = 0; x < 8; x++) ball(x, 0, BodyType.Static);
        const resting = ball(0, 0.95, BodyType.Dynamic);
        const a = ball(2, 0.95, BodyType.Dynamic);
        const b = ball(3.2, 0.95, BodyType.Dynamic);
        const joint = world.create();
        world.add(joint, SphericalJoint, { a, b, localAnchorA: [1.2, 0, 0] });
        ball(0, 1, BodyType.Static, 1);
        const subject = ball(5, 0.95, BodyType.Dynamic);

        const body = world.storage(Body);
        const shape = world.storage(Shape);
        let spawned = 0;
        const changes: Record<string, () => void> = {
            "no change": () => {},
            "type to static": () => body.type.set(subject, BodyType.Static),
            "type to dynamic": () => body.type.set(subject, BodyType.Dynamic),
            disable: () => body.isEnabled.set(subject, 0),
            enable: () => body.isEnabled.set(subject, 1),
            filter: () => shape.filterCategoryLow.set(subject, 2),
            teleport: () => world.storage(Transform).translation.set(subject, 6, 0.95, 0),
            scale: () => world.storage(Transform).scale.set(subject, 0.5, 0.5, 0.5),
            spawn: () => {
                spawned = ball(7, 0.95, BodyType.Dynamic);
            },
            "remove joint": () => world.destroy(joint),
            destroy: () => world.destroy(spawned),
        };
        const origin = { x: 0, y: 5, z: 0 };
        const hit: PhysicsQueryHit = {
            shape: 0,
            body: 0,
            point: { x: 0, y: 0, z: 0 },
            normal: { x: 0, y: 0, z: 0 },
            fraction: 0,
        } as PhysicsQueryHit;
        const counts: Record<string, number> = {};
        for (const [name, change] of Object.entries(changes)) {
            copies = 0;
            change();
            for (let i = 0; i < 3; i++) {
                world.tick();
                expect(castRayClosest(world, origin, { x: 0, y: -10, z: 0 }, hit)).toBe(true);
                let overlaps = 0;
                overlapAABB(
                    world,
                    { lowerBound: { x: -1, y: -1, z: -1 }, upperBound: { x: 9, y: 3, z: 1 } },
                    () => ++overlaps > 0,
                );
                expect(overlaps).toBeGreaterThan(8);
            }
            counts[name] = copies;
        }

        // A stepped World's first snapshot derives views nothing has read yet; no later snapshot or restore does.
        const first = world.snapshot();
        copies = 0;
        for (let i = 0; i < 3; i++) {
            world.restore(first);
            world.snapshot();
            world.tick();
            world.snapshot();
        }
        counts["snapshot and restore"] = copies;
        expect(world.get(resting, Transform)!.translation[1]).toBeGreaterThan(0.8);
        expect(counts).toEqual(Object.fromEntries(Object.keys(counts).map((name) => [name, 0])));
    } finally {
        app.dispose();
    }
});

const FILTER = { ...defaultFilter(), categoryBits: 2n };
const IDENTITY = { v: { x: 0, y: 0, z: 0 }, s: 1 };

function scene(owner: World, count = 3): { state: WorldState; bodies: number[]; shape: number } {
    const state = createTestWorld({ enableSleep: false }, owner);
    let shape = 0;
    const bodies = Array.from({ length: count }, (_, i) => {
        const body = createTestBody(state, {
            type: BodyType.Dynamic,
            position: { x: 4 * i, y: 0, z: 0 },
        });
        shape = createSphereShape(state, body, testShapeDef(), {
            center: { x: 0, y: 0, z: 0 },
            radius: 0.5,
        })!;
        return body;
    });
    stepTestWorld(state, 1 / 60);
    return { state, bodies, shape };
}

/** What a reader sees: each tree's state words and nodes. */
function read(state: WorldState): number[][] {
    return state.broadPhase.trees.map((tree) => [...tree.state.slice(0, 4), ...tree.ni]);
}
/** The same after deriving the views from the kernel's trees unconditionally. */
function current(state: WorldState): number[][] {
    state.broadPhase.store.refreshViews();
    return read(state);
}

const changes: Record<string, (scene: ReturnType<typeof createScene>) => void> = {
    "a step": ({ state }) => stepTestWorld(state, 1 / 60),
    "a type change": ({ state, bodies }) => bodySetType(state, bodies[0]!, BodyType.Static),
    "an enable": ({ state, bodies }) => bodyEnable(state, bodies[0]!),
    "a filter change": ({ state, shape }) => setShapeFilter(state, shape, FILTER),
};
function createScene(owner: World, change: string) {
    const made = scene(owner);
    // Warm each tree's capacity, so the change itself allocates nothing.
    for (const type of [BodyType.Static, BodyType.Dynamic])
        for (const body of made.bodies) bodySetType(made.state, body, type);
    if (change === "a step")
        bodySetTransform(made.state, made.bodies[0]!, { x: -9, y: 3, z: 0 }, IDENTITY);
    if (change === "an enable") bodyDisable(made.state, made.bodies[0]!);
    return made;
}

for (const [name, change] of Object.entries(changes)) {
    test(`a tree read after ${name} returns the current trees`, () => {
        const owner = new World();
        const made = createScene(owner, name);
        try {
            const before = current(made.state);
            change(made);
            const seen = read(made.state);
            expect(seen).toEqual(current(made.state));
            expect(seen).not.toEqual(before);
        } finally {
            destroyTestWorld(made.state);
            owner.dispose();
        }
    });
}

test("a tree read after a change and a memory growth returns the current trees", () => {
    const owner = new World();
    const made = createScene(owner, "");
    try {
        const before = current(made.state);
        changes["a type change"]!(made);
        kernel(owner).memory.grow(16);
        const seen = read(made.state);
        expect(made.state.broadPhase.trees[0]!.ni.buffer).toBe(kernel(owner).memory.buffer);
        expect(seen).toEqual(current(made.state));
        expect(seen).not.toEqual(before);
    } finally {
        destroyTestWorld(made.state);
        owner.dispose();
    }
});

test("a tree read after a snapshot restore returns the restored trees", () => {
    const owner = new World();
    const made = createScene(owner, "");
    try {
        const saved = snapshot(made.state);
        const expected = current(made.state);
        changes["a type change"]!(made);
        const changed = read(made.state);
        restore(made.state, saved);
        const seen = read(made.state);
        expect(seen).toEqual(current(made.state));
        expect(seen).toEqual(expected);
        expect(seen).not.toEqual(changed);
    } finally {
        destroyTestWorld(made.state);
        owner.dispose();
    }
});

test("a tree read with a second World active returns its own current trees and keeps that World active", () => {
    const owner = new World();
    const made = createScene(owner, "");
    const sibling = scene(owner, 5);
    try {
        const before = current(made.state);
        const other = current(sibling.state);
        changes["a type change"]!(made);
        const k = kernel(owner);
        k.bodySetActiveWorld(sibling.state.worldId);
        const seen = read(made.state);
        expect(k.activeWorld()).toBe(sibling.state.worldId);
        expect(seen).toEqual(current(made.state));
        expect(seen).not.toEqual(before);
        expect(read(sibling.state)).toEqual(other);
    } finally {
        destroyTestWorld(sibling.state);
        destroyTestWorld(made.state);
        owner.dispose();
    }
});
