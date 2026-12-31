import { expect, test } from "bun:test";
import { type Component, Time } from "@dylanebert/shallot";
import * as core from "@dylanebert/shallot/physics";
import { StandardPhysicsPlugin } from "@dylanebert/shallot/standard/physics";
import { expectWarning } from "../../../scripts/test-console";
import { createApp } from "../../engine";
import { WJ_ANGULAR_HERTZ } from "./kernel/joint-layout";
import { readJointFloat } from "./kernel/jointcolumns";
import { physicsState } from "./runtime";
import { jointIds } from "./solver/joint.fixture";

test("values asserted against by Box3D create warn once and skip, while positive infinite weld hertz is accepted", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    const world = app.world;
    try {
        const a = world.create();
        const b = world.create();
        world.add(a, core.Body);
        world.add(b, core.Body);
        world.step(Time.FIXED_DT);
        const cases = [
            ["Filter", { localAnchorA: [Infinity, 0, 0, 0] }, "localFrameA"],
            ["Motor", { localRotationB: [0, 0, 0, 0] }, "localFrameB"],
            ["Distance", { length: 0 }, "length"],
            ["Distance", { length: Infinity }, "length"],
            [
                "Distance",
                { lowerSpringForce: 2, upperSpringForce: 1 },
                "lowerSpringForce/upperSpringForce",
            ],
            ["Parallel", { hertz: -1 }, "hertz"],
            ["Parallel", { dampingRatio: Infinity }, "dampingRatio"],
            ["Parallel", { maxTorque: NaN }, "maxTorque"],
            [
                "Prismatic",
                { lowerTranslation: 1, upperTranslation: 0 },
                "lowerTranslation/upperTranslation",
            ],
            ["Spherical", { coneAngle: Math.PI }, "coneAngle"],
            ["Spherical", { targetRotation: [0, 0, 0, 1.00001] }, "targetRotation"],
            ["Weld", { angularHertz: NaN }, "angularHertz"],
            ["Weld", { angularDampingRatio: -1 }, "angularDampingRatio"],
            ["Weld", { linearHertz: -1 }, "linearHertz"],
            ["Weld", { linearDampingRatio: -1 }, "linearDampingRatio"],
            [
                "Wheel",
                { lowerSuspensionLimit: 1, upperSuspensionLimit: 0 },
                "lowerSuspensionLimit/upperSuspensionLimit",
            ],
        ] as const;
        for (const [kind, values, field] of cases) {
            const component = (core as unknown as Record<string, Component>)[`${kind}Joint`];
            const eid = world.create();
            world.add(eid, component, { a, b, ...values });
            expectWarning(new RegExp(`${kind}Joint ${eid} has invalid ${field} — skipped`));
            world.step(Time.FIXED_DT);
            world.step(Time.FIXED_DT);
            expect(jointIds(physicsState(world)!)).toHaveLength(0);
            world.destroy(eid);
            world.step(Time.FIXED_DT);
        }
        const infinite = world.create();
        world.add(infinite, core.WeldJoint, { a, b, angularHertz: Infinity });
        world.step(Time.FIXED_DT);
        expect(jointIds(physicsState(world)!)).toHaveLength(1);
        world.destroy(infinite);
        world.step(Time.FIXED_DT);

        const eid = world.create();
        world.add(eid, core.WeldJoint, { a, b, angularHertz: 2 });
        world.step(Time.FIXED_DT);
        expect(jointIds(physicsState(world)!)).toHaveLength(1);
        world.storage(core.WeldJoint).angularHertz.set(eid, NaN);
        expectWarning(new RegExp(`WeldJoint ${eid} ignored invalid angularHertz`));
        world.step(Time.FIXED_DT);
        world.storage(core.WeldJoint).angularHertz.set(eid, NaN);
        world.step(Time.FIXED_DT);
        const ids = jointIds(physicsState(world)!);
        expect(ids).toHaveLength(1);
        expect(readJointFloat(physicsState(world)!, ids[0]!, WJ_ANGULAR_HERTZ)).toBe(2);
    } finally {
        await app.dispose();
    }
});
