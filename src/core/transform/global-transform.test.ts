import { expect, spyOn, test } from "bun:test";
import { createApp } from "../../engine";
import { component, f32 } from "../../engine/ecs/component";
import { World } from "../../engine/ecs/world";
import {
    deriveTransforms,
    GlobalTransform,
    GlobalTransformTickEndSystem,
    GlobalTransformTickStartSystem,
    PrepareGlobalTransformSystem,
    Transform,
    TransformPlugin,
} from "./index";

test("TransformPlugin installs processing on a bare World for frames and exact ticks", () => {
    const world = new World();
    for (const entry of TransformPlugin.components ?? []) world.registry.register(entry);
    world.registerRecovery(
        TransformPlugin.name,
        typeof TransformPlugin.recovery === "function"
            ? TransformPlugin.recovery(world)
            : TransformPlugin.recovery,
    );
    for (const system of TransformPlugin.systems ?? [])
        world.addSystem(system, TransformPlugin.name);
    const eid = world.create();
    world.add(eid, Transform);
    const source = world.storage(Transform).translation;
    const global = world.storage(GlobalTransform).translation;
    source.x.set(eid, 3);
    world.step(0);
    expect(global.x.get(eid)).toBe(3);
    source.x.set(eid, 7);
    world.tick();
    expect(global.x.get(eid)).toBe(7);
    expect(() => world.snapshot()).not.toThrow();
    world.dispose();
});

test("restoring a pending Transform derives its GlobalTransform on the next step", () => {
    const world = new World();
    for (const entry of TransformPlugin.components ?? []) world.registry.register(entry);
    world.registerRecovery(
        TransformPlugin.name,
        typeof TransformPlugin.recovery === "function"
            ? TransformPlugin.recovery(world)
            : TransformPlugin.recovery,
    );
    for (const system of TransformPlugin.systems ?? [])
        world.addSystem(system, TransformPlugin.name);

    const eid = world.create();
    world.add(eid, Transform, { translation: [5, 0, 0, 0] });
    const image = world.snapshot();
    world.step(0);
    world.step(0);
    world.restore(image);
    world.step(0);

    expect(world.storage(GlobalTransform).translation.x.get(eid)).toBe(5);
    world.dispose();
});

test("derivation repairs a destination edit while the source mark is retained", () => {
    const world = new World();
    world.registry.register(Transform);
    const eid = world.create();
    world.add(eid, Transform, { translation: [2, 0, 0] });
    deriveTransforms(world);
    const global = world.storage(GlobalTransform).translation;

    global.x.set(eid, 8);
    deriveTransforms(world);
    expect(global.x.get(eid)).toBe(2);
    world.dispose();
});

test("derivation publishes changed lanes without revisiting them on an unchanged run", () => {
    const world = new World();
    world.registry.register(Transform);
    const eid = world.create();
    world.add(eid, Transform, { translation: [2, 0, 0] });
    const field = world.fieldStorage(GlobalTransform, "translation");
    const since = world.incrementChangeTick();
    const has = spyOn(world, "has");
    try {
        deriveTransforms(world);
        expect(field.changeTicks[eid >>> 5]).toBeGreaterThan(since);
        expect(has).toHaveBeenCalledTimes(1);
        has.mockClear();

        deriveTransforms(world);
        expect(has).not.toHaveBeenCalled();
    } finally {
        has.mockRestore();
        world.dispose();
    }
});

test("required GlobalTransform is inserted when missing and remains after its requirer is removed", () => {
    const Producer = component(
        "PlacementProducer",
        { value: f32 },
        { requires: [GlobalTransform] },
    );
    const world = new World();
    world.registry.register(Producer);
    const eid = world.create();
    world.add(eid, Producer);
    expect(world.has(eid, GlobalTransform)).toBe(true);
    world.storage(GlobalTransform).translation.set(eid, 7, 8, 9, 0);
    world.remove(eid, Producer);
    world.add(eid, Producer);
    expect(world.storage(GlobalTransform).translation.x.get(eid)).toBe(7);
    world.remove(eid, Producer);
    world.step(0);
    expect(world.has(eid, GlobalTransform)).toBe(true);
    world.dispose();
});

test("TransformPlugin boundaries bracket exact ticks and gather after every simulation system", async () => {
    let eid = -1;
    let start = 0;
    const app = await createApp({
        defaults: false,
        plugins: [
            TransformPlugin,
            {
                name: "FirstPlacementReader",
                systems: [
                    {
                        group: "fixed",
                        first: true,
                        update: (world) => {
                            start = world.storage(GlobalTransform).translation.x.get(eid);
                        },
                    },
                ],
            },
        ],
    });
    const world = app.world;
    try {
        for (const system of [
            GlobalTransformTickStartSystem,
            GlobalTransformTickEndSystem,
            PrepareGlobalTransformSystem,
        ])
            expect(world.hasSystem(system)).toBe(true);
        eid = world.create();
        world.add(eid, Transform);
        const source = world.storage(Transform).translation;
        const global = world.storage(GlobalTransform).translation;
        world.addSystem({
            group: "fixed",
            last: true,
            update: () => source.x.set(eid, 7),
        });
        world.addSystem({
            group: "fixed",
            terminal: true,
            update: () => source.x.set(eid, source.x.get(eid) + 2),
        });
        source.x.set(eid, 3);
        world.tick();
        expect(start).toBe(3);
        expect(global.x.get(eid)).toBe(9);
        world.addSystem({ group: "simulation", last: true, update: () => source.x.set(eid, 11) });
        let drawn = 0;
        world.addSystem({
            group: "draw",
            update: () => {
                drawn = global.x.get(eid);
            },
        });
        world.step(0);
        expect(drawn).toBe(11);
    } finally {
        app.dispose();
    }
});
