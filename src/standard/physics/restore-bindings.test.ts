import { expect, test } from "bun:test";
import { Transform, type WorldSnapshot } from "@dylanebert/shallot";
import { Body, BodyType } from "@dylanebert/shallot/physics";
import {
    hashPhysics,
    StandardPhysicsPlugin,
    setTargetTransform,
} from "@dylanebert/shallot/standard/physics";
import { createApp } from "../../engine";
import { snapshot } from "./api/snapshot";
import { physicsState } from "./runtime";

test("kinematic targets replay the same physics hashes after world recovery", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    const world = app.world;
    try {
        const platform = world.create();
        world.add(platform, Body, { type: BodyType.Kinematic });
        const bob = world.create();
        world.add(bob, Transform, { translation: [0.2, 1, 0] });
        world.add(bob, Body);
        const place = (tick: number) =>
            setTargetTransform(world, platform, [tick * 0.05, 0, 0], [0, 0, 0, 1]);
        for (let tick = 0; tick < 5; tick++) {
            place(tick);
            world.tick();
        }
        const saved = world.snapshot();
        const advance = () => {
            const hashes: bigint[] = [];
            for (let tick = 5; tick < 9; tick++) {
                place(tick);
                world.tick();
                hashes.push(hashPhysics(world));
            }
            return hashes;
        };
        const expected = advance();
        world.restore(saved);
        expect(advance()).toEqual(expected);
    } finally {
        await app.dispose();
    }
});

test("world recovery refuses a solver-only image before changing simulation", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const world = app.world;
        const eid = world.create();
        world.add(eid, Body);
        world.tick();
        const solverOnly = snapshot(physicsState(world)!);
        world.tick();
        const hash = hashPhysics(world);
        expect(() => world.restore(solverOnly as unknown as WorldSnapshot)).toThrow(
            "invalid snapshot",
        );
        expect(hashPhysics(world)).toBe(hash);
    } finally {
        await app.dispose();
    }
});
