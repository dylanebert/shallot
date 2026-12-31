import { expect, test } from "bun:test";
import { snapshot } from "../api/snapshot";
import { expectEveryArgument } from "../arguments.fixture";
import type { Vec3 } from "../common/records";
import { BodyType } from "../common/types";
import { createTestBody, createTestWorld, destroyTestWorld } from "../testing";
import type { WorldState } from "../world/world";
import { createDistanceJoint, defaultDistanceJointDef } from "./distanceJoint";
import {
    createFilterJoint,
    defaultJointDef,
    destroyJointInternal,
    type JointDef,
    setJointCollideConnected,
} from "./joint";
import { createMotorJoint, defaultMotorJointDef } from "./motorJoint";
import { createMoverJoint, defaultMoverJointDef } from "./moverJoint";
import { createParallelJoint, defaultParallelJointDef } from "./parallelJoint";
import { createPogoJoint, defaultPogoJointDef } from "./pogoJoint";
import { createPrismaticJoint, defaultPrismaticJointDef } from "./prismaticJoint";
import { createRevoluteJoint, defaultRevoluteJointDef } from "./revoluteJoint";
import { createSphericalJoint, defaultSphericalJointDef } from "./sphericalJoint";
import { createWeldJoint, defaultWeldJointDef } from "./weldJoint";
import { createWheelJoint, defaultWheelJointDef } from "./wheelJoint";

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });

/** Everything a world of four dynamic bodies holds after `act`. */
function after(act: (world: WorldState) => void): unknown {
    const world = createTestWorld();
    try {
        for (let i = 0; i < 4; i++)
            createTestBody(world, { type: BodyType.Dynamic, position: v(i, 0, 0) });
        act(world);
        return snapshot(world);
    } finally {
        destroyTestWorld(world);
    }
}
const base = (): JointDef => ({ ...defaultJointDef(), bodyIdA: 0, bodyIdB: 1 });
const otherBase: JointDef = {
    bodyIdA: 2,
    bodyIdB: 3,
    localFrameA: { p: v(1, 2, 3), q: { v: v(0.1, 0.2, 0.3), s: 0.9 } },
    localFrameB: { p: v(4, 5, 6), q: { v: v(0.3, 0.1, 0.2), s: 0.8 } },
    forceThreshold: 7,
    torqueThreshold: 8,
    constraintHertz: 9,
    constraintDampingRatio: 10,
    drawScale: 11,
    collideConnected: true,
    userData: null,
};

/** A different value for each field of a definition: small numbers, turned flags, and unit rotations kept nonzero. */
function changed(def: { base: JointDef }): { base: JointDef } {
    let next = 0.1;
    const change = (value: unknown): unknown => {
        if (typeof value === "number") return (next += 0.05);
        if (typeof value === "boolean") return !value;
        return Object.fromEntries(
            Object.entries(value as object).map(([key, item]) => [key, change(item)]),
        );
    };
    const { base: _, ...fields } = def;
    return { base: otherBase, ...(change(fields) as object) };
}

const kinds = {
    distance: [createDistanceJoint, defaultDistanceJointDef],
    motor: [createMotorJoint, defaultMotorJointDef],
    mover: [createMoverJoint, defaultMoverJointDef],
    parallel: [createParallelJoint, defaultParallelJointDef],
    pogo: [createPogoJoint, defaultPogoJointDef],
    prismatic: [createPrismaticJoint, defaultPrismaticJointDef],
    revolute: [createRevoluteJoint, defaultRevoluteJointDef],
    spherical: [createSphericalJoint, defaultSphericalJointDef],
    weld: [createWeldJoint, defaultWeldJointDef],
    wheel: [createWheelJoint, defaultWheelJointDef],
} as unknown as Record<
    string,
    [
        (world: WorldState, def: { base: JointDef }) => unknown,
        (base: JointDef) => { base: JointDef },
    ]
>;
for (const [kind, [create, defaults]] of Object.entries(kinds))
    test(`a ${kind} joint definition's every field reaches the world`, () => {
        const def = defaults(base());
        expectEveryArgument(
            (values: typeof def) => after((world) => void create(world, values)),
            [def],
            { other: [changed(def)] },
        );
    });

test("a filter joint's bodies, frames and thresholds reach the world", () => {
    expectEveryArgument(
        (def: JointDef) => after((world) => void createFilterJoint(world, def)),
        [base()],
        { other: [otherBase] },
    );
});

test("a joint keeps its caller's value until it is destroyed, and reads both destroy and collide flags", () => {
    after((world) => {
        const userData = { mine: true };
        const { joint } = createWeldJoint(world, defaultWeldJointDef({ ...base(), userData }));
        const filter = createFilterJoint(world, { ...base(), userData }).joint;
        expect([world.jointUserData[joint], world.jointUserData[filter]]).toEqual([
            userData,
            userData,
        ]);
        expect(world.jointUserData[joint]).toBe(userData);
        destroyJointInternal(world, joint, true);
        expect(world.jointUserData[joint]).toBeNull();
        expect(world.jointUserData[filter]).toBe(userData);
    });
    expectEveryArgument(
        (collide: boolean) =>
            after((world) => {
                const { joint } = createFilterJoint(world, base());
                setJointCollideConnected(world, joint, collide);
            }),
        [true],
    );
});
