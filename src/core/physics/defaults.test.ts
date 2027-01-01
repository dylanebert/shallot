import { afterAll, beforeAll, expect, test } from "bun:test";
import { type App, type Component, createApp, type FieldType } from "../../engine";
import { defaultBodyDef, defaultShapeDef } from "../../standard/physics/common/types";
import { defaultDistanceJointDef } from "../../standard/physics/solver/distanceJoint";
import { defaultJointDef } from "../../standard/physics/solver/joint";
import { defaultMotorJointDef } from "../../standard/physics/solver/motorJoint";
import { defaultMoverJointDef } from "../../standard/physics/solver/moverJoint";
import { defaultParallelJointDef } from "../../standard/physics/solver/parallelJoint";
import { defaultPogoJointDef } from "../../standard/physics/solver/pogoJoint";
import { defaultPrismaticJointDef } from "../../standard/physics/solver/prismaticJoint";
import { defaultRevoluteJointDef } from "../../standard/physics/solver/revoluteJoint";
import { defaultSphericalJointDef } from "../../standard/physics/solver/sphericalJoint";
import { defaultWeldJointDef } from "../../standard/physics/solver/weldJoint";
import { defaultWheelJointDef } from "../../standard/physics/solver/wheelJoint";
import { GlobalTransform, Transform } from "../transform";
import * as physics from "./index";

let app: App;
beforeAll(async () => {
    app = await createApp({ defaults: false, plugins: [physics.PhysicsPlugin] });
});
afterAll(() => app.dispose());

/** What a fresh component holds, by field. */
function held(component: Component): Record<string, number | number[]> {
    const { world } = app;
    const eid = world.create();
    world.add(eid, component);
    const storage = world.storage(component) as unknown as Record<
        string,
        { get(eid: number): number; read(eid: number, out: Float32Array): Float32Array }
    >;
    const values = Object.fromEntries(
        Object.entries(component).map(([name, type]) => [
            name,
            (type as FieldType).lanes === 1
                ? storage[name]!.get(eid)
                : [...storage[name]!.read(eid, new Float32Array(4))],
        ]),
    );
    world.destroy(eid);
    return values;
}

type Vec3 = { x: number; y: number; z: number };
/** A Box3D definition's defaults by component field: its frames, filter and base material are spread into it. */
function authored(definition: object): Record<string, number | number[]> {
    const fields: Record<string, number | number[]> = {};
    const halves = (name: string, bits: bigint) => {
        fields[`${name}Low`] = Number(bits & 0xffffffffn);
        fields[`${name}High`] = Number(bits >> 32n);
    };
    for (const [name, value] of Object.entries(definition)) {
        if (/^(userData|bodyId.|position|rotation)$/.test(name)) continue;
        if (name === "baseMaterial" || name === "base") Object.assign(fields, authored(value));
        else if (name === "filter") {
            halves("filterCategory", value.categoryBits);
            halves("filterMask", value.maskBits);
            fields.filterGroupIndex = value.groupIndex;
        } else if (name === "motionLocks")
            fields[name] = Object.values(value).reduce<number>(
                (bits, locked, i) => bits | (Number(locked) << i),
                0,
            );
        else if (name.startsWith("localFrame")) {
            const { p, q } = value as { p: Vec3; q: { v: Vec3; s: number } };
            fields[`localAnchor${name.at(-1)}`] = [p.x, p.y, p.z, 0];
            fields[`localRotation${name.at(-1)}`] = [q.v.x, q.v.y, q.v.z, q.s];
        } else if (typeof value === "bigint") halves(name, value);
        else if (Array.isArray(value)) fields[name] = [...value, 0];
        else if (typeof value === "object")
            fields[name] = value.v
                ? [value.v.x, value.v.y, value.v.z, value.s]
                : [value.x, value.y, value.z, 0];
        else fields[name] = Number(value);
    }
    return fields;
}

const joint = (definition: (base: ReturnType<typeof defaultJointDef>) => object) => ({
    ...authored(definition(defaultJointDef())),
    a: 0,
    b: 0,
});

test("each component a game adds holds exactly Box3D's default definition, and nothing it does not name", () => {
    for (const [name, want] of [
        ["Body", authored(defaultBodyDef())],
        [
            "Shape",
            {
                ...authored(defaultShapeDef()),
                // Box3D takes a shape's geometry beside its definition: a 1 m cube on its own entity.
                body: 0,
                kind: physics.ShapeKind.Hull,
                geometry: physics.UNIT_CUBE_ID,
                sphereCenter: [0, 0, 0, 0],
                capsuleCenter1: [0, -0.5, 0, 0],
                capsuleCenter2: [0, 0.5, 0, 0],
                radius: 0.5,
                scale: [1, 1, 1, 0],
                hullPosition: [0, 0, 0, 0],
                hullRotation: [0, 0, 0, 1],
                enableHullTransform: 0,
                materialSet: -1,
            },
        ],
        ["DistanceJoint", joint(defaultDistanceJointDef)],
        ["FilterJoint", joint((base) => base)],
        ["MotorJoint", joint(defaultMotorJointDef)],
        ["MoverJoint", joint(defaultMoverJointDef)],
        ["ParallelJoint", joint(defaultParallelJointDef)],
        ["PogoJoint", joint(defaultPogoJointDef)],
        ["PrismaticJoint", joint(defaultPrismaticJointDef)],
        ["RevoluteJoint", joint(defaultRevoluteJointDef)],
        ["SphericalJoint", joint(defaultSphericalJointDef)],
        ["WeldJoint", joint(defaultWeldJointDef)],
        ["WheelJoint", joint(defaultWheelJointDef)],
    ] as const) {
        const component = (physics as unknown as Record<string, Component>)[name]!;
        // Integers stay exact: a u32 mask is not an f32.
        const stored = (value: number) => (Number.isInteger(value) ? value : Math.fround(value));
        const rounded = Object.entries(want as Record<string, number | number[]>).map(
            ([field, value]) => [field, Array.isArray(value) ? value.map(stored) : stored(value)],
        );
        expect(held(component), name).toEqual(Object.fromEntries(rounded));
    }
});

test("PhysicsPlugin alone gives a body placement and the unit cube, and its bits are Box3D's", () => {
    const { world } = app;
    const body = world.create();
    world.add(body, physics.Body);
    expect([Transform, GlobalTransform].map((component) => world.has(body, component))).toEqual([
        true,
        true,
    ]);
    world.step(0);
    const cube = world.resource(physics.Hulls).get(physics.UNIT_CUBE_ID)!;
    const corners = new Set<string>();
    for (let i = 0; i < 24; i += 3) corners.add(`${cube.points!.slice(i, i + 3)}`);
    expect([...corners].sort()).toEqual(
        [-0.5, 0.5].flatMap((x) =>
            [-0.5, 0.5].flatMap((y) => [-0.5, 0.5].map((z) => `${[x, y, z]}`)),
        ),
    );
    expect(physics.BodyType).toEqual({ Static: 0, Kinematic: 1, Dynamic: 2 });
    expect(Object.values(physics.BodyMotionLock)).toEqual([1, 2, 4, 8, 16, 32]);
});
