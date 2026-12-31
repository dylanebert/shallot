import { expect, test } from "bun:test";
import { GlobalTransform, Time, Transform } from "@dylanebert/shallot";
import { Body, Shape, ShapeKind } from "@dylanebert/shallot/physics";
import { StandardPhysicsPlugin } from "@dylanebert/shallot/standard/physics";
import { expectWarning } from "../../../scripts/test-console";
import { createApp } from "../../engine";
import { physicsBodyIndex, physicsState } from "./runtime";
import { worldCounters } from "./world/world";

test("recycled Shape geometry retries preserve restored bindings", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const world = app.world;
        const eid = world.create();
        world.add(eid, Body);
        world.add(eid, Shape, { kind: ShapeKind.Hull, geometry: 999, scale: [1, 1, 1, 0] });
        expectWarning(
            new RegExp(`^\\[physics\\] Shape ${eid} was not attached:.*missing hull 999`),
        );
        world.step(Time.FIXED_DT);
        world.step(Time.FIXED_DT);
        expect(worldCounters(physicsState(world)!).bodyCount).toBe(1);
        expect(worldCounters(physicsState(world)!).shapeCount).toBe(0);
        const failed = world.snapshot();
        world.destroy(eid);
        expect(world.create()).toBe(eid);
        world.add(eid, Body);
        world.restore(failed);
        world.step(Time.FIXED_DT);
        world.destroy(eid);
        expect(world.create()).toBe(eid);
        world.add(eid, Body);
        world.step(Time.FIXED_DT);
        const solver = physicsState(world)!;
        expect(physicsBodyIndex(world, eid)).toBeGreaterThanOrEqual(0);
        const live = world.snapshot();
        world.destroy(eid);
        expect(world.create()).toBe(eid);
        world.add(eid, Transform, { translation: [0, 7, 0] });
        world.add(eid, Body);
        world.restore(live);
        expect(physicsBodyIndex(world, eid)).toBeGreaterThanOrEqual(0);
        world.step(Time.FIXED_DT);
        expect(world.storage(GlobalTransform).translation.y.get(eid)).toBe(0);
        expect(worldCounters(solver).bodyCount).toBe(1);
    } finally {
        await app.dispose();
    }
});
