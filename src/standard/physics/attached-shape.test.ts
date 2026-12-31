import { expect, test } from "bun:test";
import { expectWarning } from "../../../scripts/test-console";
import { Body, BodyType, Compounds, Shape, ShapeKind, Sleeping } from "../../core/physics";
import { GlobalTransform, Transform, TransformRuntime } from "../../core/transform";
import { createApp } from "../../engine/app";
import { PhysicsWorldDefinition, StandardPhysicsPlugin, setAwake, setTargetTransform } from ".";
import { StepPhysicsSystem, SyncPhysicsSystem, setTransform } from "./runtime";

for (const change of ["sensor", "geometry"] as const) {
    test(`same-body ${change} recreation preserves attached placement history`, async () => {
        const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
        try {
            const w = app.world;
            const body = w.create();
            w.add(body, Transform, { translation: [0, 10, 0] });
            w.add(body, Body, { type: BodyType.Dynamic });
            const shape = w.create();
            w.add(shape, Shape, { body });
            w.tick();
            const previousY = w.storage(GlobalTransform).translation.y.get(body);
            w.resource(TransformRuntime).discontinuities.fill(0);
            if (change === "sensor") w.storage(Shape).isSensor.set(shape, 1);
            else w.storage(Shape).kind.set(shape, ShapeKind.Sphere);
            w.tick();
            expect(w.storage(GlobalTransform).translation.y.get(body)).toBeLessThan(previousY);
            expect(w.get(shape, GlobalTransform)).toEqual(w.get(body, GlobalTransform));
            const discontinuities = w.resource(TransformRuntime).discontinuities;
            expect(discontinuities[body >>> 5] & (1 << (body & 31))).toBe(0);
            expect(discontinuities[shape >>> 5] & (1 << (shape & 31))).toBe(0);
        } finally {
            await app.dispose();
        }
    });
}

test("an existing shape snaps on attachment, rebinding and return to authored placement", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const w = app.world;
        const bodies = [10, 20].map((x) => {
            const eid = w.create();
            w.add(eid, Transform, { translation: [x, 0, 0] });
            w.add(eid, Body);
            return eid;
        });
        const shape = w.create();
        w.add(shape, Transform, { translation: [99, 0, 0] });
        w.tick(); // Establish the previous placement before any attachment.
        const discontinuities = () => w.resource(TransformRuntime).discontinuities;
        const snaps = (x: number) => {
            expect(w.storage(GlobalTransform).translation.x.get(shape)).toBe(x);
            expect(discontinuities()[shape >>> 5] & (1 << (shape & 31))).not.toBe(0);
        };
        discontinuities().fill(0);
        w.add(shape, Shape, { body: bodies[0] });
        w.tick();
        snaps(10);
        discontinuities().fill(0);
        w.storage(Shape).body.set(shape, bodies[1]);
        w.tick();
        snaps(20);
        discontinuities().fill(0);
        w.remove(shape, Shape);
        w.tick();
        snaps(99);
    } finally {
        await app.dispose();
    }
});

test("attached shapes publish their body's placement and discontinuities, and detach to authored placement", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const w = app.world;
        const body = w.create();
        w.add(body, Transform, { translation: [3, 10, 4], scale: [2, 3, 4] });
        w.add(body, Body, { type: BodyType.Dynamic });
        const shape = w.create();
        w.add(shape, Shape, { body });
        const equal = () => {
            expect(w.has(shape, GlobalTransform)).toBe(true);
            expect(w.get(shape, GlobalTransform)).toEqual(w.get(body, GlobalTransform));
        };
        w.tick();
        equal();
        w.add(shape, Transform, { translation: [99, 98, 97], scale: [5, 6, 7] });
        for (let i = 0; i < 3; i++) {
            w.tick();
            equal();
        }
        w.resource(TransformRuntime).discontinuities.fill(0);
        setTransform(w, body, [7, 20, 9], [0, 0, 0, 1]);
        w.tick();
        equal();
        expect(
            w.resource(TransformRuntime).discontinuities[shape >>> 5] & (1 << (shape & 31)),
        ).not.toBe(0);
        w.remove(shape, Shape);
        w.tick();
        expect(w.get(shape, GlobalTransform)?.translation).toEqual([99, 98, 97]);
        expect(w.get(shape, GlobalTransform)?.scale).toEqual([5, 6, 7]);
        w.add(shape, Shape, { body });
        w.tick();
        equal();
        w.destroy(body);
        expectWarning(/body reference is no longer valid/);
        w.tick();
        expect(w.get(shape, GlobalTransform)?.translation).toEqual([99, 98, 97]);
        expect(w.get(shape, GlobalTransform)?.scale).toEqual([5, 6, 7]);
    } finally {
        await app.dispose();
    }
});

test("an entity with a body of its own shows the body its Shape is attached to, then its own again", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const w = app.world;
        w.resource(PhysicsWorldDefinition).gravity = { x: 0, y: 0, z: 0 };
        const spawn = (x: number) => {
            const eid = w.create();
            w.add(eid, Transform, { translation: [x, 0, 0] });
            w.add(eid, Body, { type: BodyType.Dynamic });
            return eid;
        };
        const [host, own] = [spawn(10), spawn(20)];
        w.add(own, Shape, { body: host });
        w.tick();
        const shown = () => [w.get(own, GlobalTransform)!.translation[0], w.has(own, Sleeping)];
        setAwake(w, own, false);
        w.tick();
        expect(shown()).toEqual([10, false]);
        w.storage(Shape).body.set(own, 0);
        w.tick();
        expect(shown()).toEqual([20, true]);
        w.storage(Shape).body.set(own, host);
        setAwake(w, host, false);
        setAwake(w, own, true);
        w.tick();
        w.tick();
        expect(shown()).toEqual([10, w.has(host, Sleeping)]);
        // Returned to its own body, a target published after the tick is not derived away.
        w.storage(Shape).body.set(own, 0);
        w.tick();
        const target = () => {
            setTargetTransform(w, own, [30, 0, 0], [0, 0, 0, 1]);
            w.storage(Transform).translation.x.set(own, 20);
            w.step(0);
            return w.get(own, GlobalTransform)!.translation[0];
        };
        expect(target()).toBe(30);
        // Nor when a Shape on its own body goes.
        w.remove(own, Shape);
        expect(target()).toBe(30);
        w.tick();
        w.add(own, Shape, { body: host });
        w.tick();
        expect(shown()).toEqual([10, w.has(host, Sleeping)]);
        // Losing its own body changes neither, in a frame before the next tick or after it.
        w.remove(own, Body);
        w.step(0);
        expect(shown()).toEqual([10, w.has(host, Sleeping)]);
        w.tick();
        w.step(0);
        expect(shown()).toEqual([10, w.has(host, Sleeping)]);
    } finally {
        await app.dispose();
    }
});

test("a Shape whose replacement is refused returns to its own placement", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const w = app.world;
        const geometry = w.resource(Compounds).add({
            name: "ball",
            spheres: [{ center: [0, 0, 0], radius: 1 }],
        });
        const body = w.create();
        w.add(body, Transform, { translation: [10, 0, 0] });
        w.add(body, Body);
        const shape = w.create();
        w.add(shape, Transform, { translation: [20, 0, 0] });
        w.add(shape, Shape, { body, kind: ShapeKind.Compound, geometry });
        w.tick();
        const x = () => w.storage(GlobalTransform).translation.x.get(shape);
        expect(x()).toBe(10);
        w.storage(Transform).scale.set(body, 1, 2, 1);
        expectWarning(/child requires uniform body Transform.scale/);
        w.tick();
        expect(x()).toBe(20);
    } finally {
        await app.dispose();
    }
});

test("an entity reusing an attached Shape's eid is placed by its own Transform at once, and in a restored image", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const w = app.world;
        const body = w.create();
        w.add(body, Body);
        const shape = w.create();
        w.add(shape, Shape, { body });
        w.tick();
        w.destroy(shape);
        expect(w.create()).toBe(shape);
        w.add(shape, Transform, { translation: [5, 0, 0] });
        const x = () => {
            w.step(0);
            return w.storage(GlobalTransform).translation.x.get(shape);
        };
        expect(x()).toBe(5);
        const saved = w.snapshot();
        w.tick();
        w.restore(saved);
        w.storage(Transform).translation.x.set(shape, 6);
        expect(x()).toBe(6);
    } finally {
        await app.dispose();
    }
});

test("a restored body with its own Shape derives a scale written before the next tick", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const w = app.world;
        const eid = w.create();
        w.add(eid, Body);
        w.add(eid, Shape);
        w.tick();
        w.restore(w.snapshot());
        w.storage(Transform).scale.set(eid, 2, 2, 2);
        w.step(0);
        expect(w.get(eid, GlobalTransform)!.scale).toEqual([2, 2, 2]);
    } finally {
        await app.dispose();
    }
});

test("a Shape keeps its placement between its attachment and the step", async () => {
    let seen = 0;
    const app = await createApp({
        defaults: false,
        plugins: [
            StandardPhysicsPlugin,
            {
                name: "Between",
                recovery: "stateless",
                systems: [
                    {
                        name: "between",
                        group: "fixed",
                        after: [SyncPhysicsSystem],
                        before: [StepPhysicsSystem],
                        update: (world) => {
                            seen = world.storage(GlobalTransform).translation.x.get(shape);
                        },
                    },
                ],
            },
        ],
    });
    const w = app.world;
    const body = w.create();
    w.add(body, Transform, { translation: [10, 0, 0] });
    w.add(body, Body);
    const shape = w.create();
    w.add(shape, Transform, { translation: [20, 0, 0] });
    try {
        w.tick();
        w.add(shape, Shape, { body });
        w.tick();
        expect(seen).toBe(20);
        expect(w.storage(GlobalTransform).translation.x.get(shape)).toBe(10);
    } finally {
        await app.dispose();
    }
});
