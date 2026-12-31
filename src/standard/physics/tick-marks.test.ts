import { expect, spyOn, test } from "bun:test";
import { Body, BodyType, Shape, ShapeKind, WeldJoint } from "../../core/physics";
import { GlobalTransform, Transform } from "../../core/transform";
import type { System } from "../../engine";
import { createApp } from "../../engine/app";
import { StandardPhysicsPlugin } from ".";
import { defaultSurfaceMaterial } from "./common/types";
import { BodyField, bodyField } from "./kernel/bodyrecords";
import { WJ_LINEAR_HERTZ } from "./kernel/joint-layout";
import * as joints from "./kernel/jointcolumns";
import { KernelAllocationError } from "./kernel/kernel";
import {
    physicsBodyIndex,
    physicsState,
    StepPhysicsSystem,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
} from "./runtime";
import * as shapes from "./shapes/shape";
import { getShapeMaterial, readShapeSphere } from "./shapes/shape";
import * as welds from "./solver/weldJoint";
import * as bodies from "./world/body";

for (const kind of ["scale", "teleport", "body"] as const)
    test(`a ${kind} write after the physics step survives CPU tick mark clearing and reaches the kernel`, async () => {
        let eid = -1;
        let pending = false;
        const writer: System = {
            name: "late-writer",
            group: "fixed",
            after: [StepPhysicsSystem],
            update(world) {
                if (!pending) return;
                pending = false;
                if (kind === "scale") world.storage(Transform).scale.set(eid, 3, 3, 3);
                else if (kind === "teleport")
                    world.storage(Transform).translation.set(eid, 5, 0, 0);
                else world.storage(Body).gravityScale.set(eid, 1);
            },
        };
        const app = await createApp({
            defaults: false,
            plugins: [StandardPhysicsPlugin, { name: "LateWriter", systems: [writer] }],
        });
        try {
            const world = app.world;
            eid = world.create();
            world.add(eid, Transform);
            world.add(eid, Body, { type: BodyType.Dynamic, gravityScale: 0 });
            world.add(eid, Shape, { kind: ShapeKind.Sphere, radius: 0.5 });
            world.tick();
            pending = true;
            world.tick();
            for (const entry of world.storageEntries())
                for (const field of entry.fields.values())
                    expect(field.dirty.every((word) => word === 0)).toBe(true);
            world.tick();
            const state = physicsState(world)!;
            if (kind === "scale") {
                const id = bodyField(state, physicsBodyIndex(world, eid), BodyField.headShapeId);
                expect(readShapeSphere(state, id).radius).toBe(1.5);
            } else if (kind === "teleport") {
                expect(world.storage(GlobalTransform).translation.x.get(eid)).toBeCloseTo(5);
            } else expect(world.storage(GlobalTransform).translation.y.get(eid)).toBeLessThan(0);
        } finally {
            app.dispose();
        }
    });

test("a Shape write after the physics step of the tick that creates it reaches the kernel the next tick", async () => {
    let eid = -1;
    let written = false;
    const writer: System = {
        name: "same-tick-writer",
        group: "fixed",
        after: [StepPhysicsSystem],
        update(world) {
            if (written) return;
            written = true;
            // The spawn's friction mark is still set: only the write's change tick tells it apart.
            world.storage(Shape).friction.set(eid, 0.875);
        },
    };
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, { name: "SameTickWriter", systems: [writer] }],
    });
    try {
        const world = app.world;
        eid = world.create();
        world.add(eid, Transform);
        world.add(eid, Body, { type: BodyType.Dynamic });
        world.add(eid, Shape, { kind: ShapeKind.Sphere, radius: 0.5, friction: 0.25 });
        world.tick();
        const state = physicsState(world)!;
        const id = bodyField(state, physicsBodyIndex(world, eid), BodyField.headShapeId);
        const material = { ...defaultSurfaceMaterial() };
        expect(getShapeMaterial(state, id, material).friction).toBe(0.25);
        world.tick();
        expect(getShapeMaterial(state, id, material).friction).toBe(0.875);
    } finally {
        app.dispose();
    }
});

test("after restoring an earlier image, its pending mark and a later write each reach the kernel", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const world = app.world;
        const eid = world.create();
        world.add(eid, Transform);
        world.add(eid, Body, { type: BodyType.Dynamic });
        world.add(eid, Shape, { kind: ShapeKind.Sphere, radius: 0.5, friction: 0.25 });
        world.tick();
        const friction = world.storage(Shape).friction;
        friction.set(eid, 0.5);
        const saved = world.snapshot();
        // Captures advance their last tick past everything the image holds.
        for (let i = 0; i < 3; i++) {
            friction.set(eid, 0.625 + i / 8);
            world.tick();
        }
        world.restore(saved);
        world.tick();
        const state = physicsState(world)!;
        const id = bodyField(state, physicsBodyIndex(world, eid), BodyField.headShapeId);
        const material = { ...defaultSurfaceMaterial() };
        expect(getShapeMaterial(state, id, material).friction).toBe(0.5);
        friction.set(eid, 0.125);
        world.tick();
        expect(getShapeMaterial(state, id, material).friction).toBe(0.125);
    } finally {
        app.dispose();
    }
});

test("a joint edit after the body sync applies in the same tick as a new Body", async () => {
    let edit = () => {};
    const writer: System = {
        name: "between",
        group: "fixed",
        after: [SyncPhysicsSystem],
        before: [SyncPhysicsConstraintsSystem],
        update: () => edit(),
    };
    const app = await createApp({
        defaults: false,
        plugins: [
            StandardPhysicsPlugin,
            { name: "Between", systems: [writer], recovery: "stateless" },
        ],
    });
    try {
        const world = app.world;
        const spawn = () => {
            const eid = world.create();
            world.add(eid, Body);
            return eid;
        };
        const joint = world.create();
        world.add(joint, WeldJoint, { a: spawn(), b: spawn() });
        world.tick();
        const read = () => joints.readJointFloat(physicsState(world)!, 0, WJ_LINEAR_HERTZ);
        for (const added of [false, true]) {
            if (added) spawn();
            const hertz = added ? 5 : 3;
            edit = () => world.storage(WeldJoint).linearHertz.set(joint, hertz);
            world.tick();
            expect(read()).toBe(hertz);
        }
    } finally {
        await app.dispose();
    }
});

test("edits apply in one order in a World and in its replay, whichever frame latched each", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    const world = app.world;
    const calls: string[] = [];
    const spies = [
        spyOn(shapes, "setShapeSphere"),
        spyOn(bodies, "bodySetProperty"),
        spyOn(bodies, "bodySetTransform"),
        spyOn(joints, "writeJointFloat"),
        spyOn(welds, "createWeldJoint"),
    ];
    for (const spy of spies) {
        const run = spy.getMockImplementation() as (...args: unknown[]) => unknown;
        const name = spy.getMockName();
        spy.mockImplementation(((...args: unknown[]) => {
            calls.push(`${name} ${args[1]}`);
            return run(...args);
        }) as never);
    }
    try {
        const pair = [0, 1].map((i) => {
            const eid = world.create();
            world.add(eid, Transform, { translation: [i * 10, 0, 0] });
            world.add(eid, Body, { type: BodyType.Dynamic, gravityScale: 0 });
            world.add(eid, Shape, { kind: ShapeKind.Sphere });
            return eid;
        });
        for (const eid of pair) world.add(eid, WeldJoint, { a: pair[0], b: pair[1] });
        const late = world.create();
        world.add(late, WeldJoint, { a: pair[0], b: pair[1] });
        const [bare, held] = [world.create(), world.create()];
        for (const eid of [bare, held]) world.add(eid, Body);
        world.add(held, WeldJoint, { a: bare, b: held });
        world.tick();
        const saved = world.snapshot();
        const edit = (replaced: boolean) => {
            calls.length = 0;
            // The later entity's edits are latched by a frame of their own.
            for (const eid of pair.toReversed()) {
                world.storage(Shape).radius.set(eid, 0.75);
                world.storage(Body).linearDamping.set(eid, 0.5);
                world.storage(Transform).translation.y.set(eid, 3);
                world.storage(WeldJoint).linearHertz.set(eid, 4);
                world.step(0);
            }
            // No frame latches this one, though after a restore one has latched every joint.
            world.storage(WeldJoint).linearHertz.set(late, 4);
            // A Body replaced in the same tick queues its joint again, behind them all.
            if (replaced) {
                world.remove(bare, Body);
                world.add(bare, Body);
            }
            world.tick();
            return [...calls];
        };
        for (const replaced of [false, true]) {
            world.restore(saved);
            world.tick();
            const first = edit(replaced);
            if (!replaced) expect(first).toHaveLength(9);
            world.restore(saved);
            expect(edit(replaced)).toEqual(first);
        }
    } finally {
        for (const spy of spies) spy.mockRestore();
        await app.dispose();
    }
});

test("a kernel out of memory stops the tick instead of warning of a refused Shape", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    const create = spyOn(shapes, "createSphereShape").mockImplementation(() => {
        throw new KernelAllocationError("out of memory");
    });
    try {
        const eid = app.world.create();
        app.world.add(eid, Body);
        app.world.add(eid, Shape, { kind: ShapeKind.Sphere });
        expect(() => app.world.tick()).toThrow("out of memory");
    } finally {
        create.mockRestore();
        await app.dispose();
    }
});
