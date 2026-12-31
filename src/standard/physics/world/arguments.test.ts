import { expect, test } from "bun:test";
import { snapshot } from "../api/snapshot";
import { expectEveryArgument } from "../arguments.fixture";
import type { Vec3 } from "../common/records";
import {
    type BodyDef,
    BodyType,
    defaultBodyDef,
    defaultShapeDef,
    defaultWorldDef,
    type Filter,
    type ShapeDef,
    type SurfaceMaterial,
} from "../common/types";
import { EventKind, eventCount } from "../kernel/eventbuffers";
import { makeBoxHull } from "../shapes/build-hull";
import { createGridMesh } from "../shapes/mesh";
import {
    createCapsuleShape,
    createHullShape,
    createMeshShape,
    createSphereShape,
    getShapeGeometryScale,
    getShapeMaterials,
    setShapeCapsule,
    setShapeDensity,
    setShapeFilter,
    setShapeFriction,
    setShapeMesh,
    setShapeMeshMaterial,
    setShapeRestitution,
    setShapeSphere,
    setShapeSurfaceMaterial,
} from "../shapes/shape";
import {
    createTestBody,
    createTestWorld,
    destroyTestWorld,
    stepTestWorld,
    testShapeDef,
} from "../testing";
import {
    BodyProperty,
    bodyApplyAngularImpulse,
    bodyApplyForce,
    bodyApplyForceToCenter,
    bodyApplyLinearImpulse,
    bodyApplyLinearImpulseToCenter,
    bodyApplyTorque,
    bodySetAngularVelocity,
    bodySetLinearVelocity,
    bodySetProperty,
    bodySetTargetTransform,
    bodySetTransform,
    createBody,
    setMassData,
} from "./body";
import { hashWorldState } from "./hash";
import {
    createWorld,
    destroyWorld,
    getWorld,
    type WorldState,
    worldEnableRestitutionPropagation,
    worldSetContactRecycleDistance,
    worldSetContactTuning,
    worldSetGravity,
    worldSetHitEventThreshold,
    worldSetIsotropicInertiaTolerance,
    worldSetMaximumLinearSpeed,
    worldSetRestitutionIterations,
    worldSetRestitutionThreshold,
} from "./world";

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });

/** Everything a world's snapshot holds, after `act` on a fresh one. */
function after(act: (world: WorldState) => void): unknown {
    const world = createTestWorld({ gravity: v(0, 0, 0) });
    try {
        act(world);
        return snapshot(world);
    } finally {
        destroyTestWorld(world);
    }
}
/** The same for one dynamic body with an off-center sphere. */
function afterBody(act: (world: WorldState, body: number, shape: number) => void): unknown {
    return after((world) => {
        const body = createTestBody(world, { type: BodyType.Dynamic });
        const shape = createSphereShape(world, body, testShapeDef(), {
            center: v(0.1, 0.2, 0.3),
            radius: 0.5,
        })!;
        act(world, body, shape);
    });
}

test("a body definition's every field reaches the world", () => {
    const def: BodyDef = {
        ...defaultBodyDef(),
        type: BodyType.Dynamic,
        position: v(1, 2, 3),
        rotation: { v: v(0.1, 0.2, 0.3), s: 0.9 },
        linearVelocity: v(1, 2, 3),
        angularVelocity: v(4, 5, 6),
        linearDamping: 0.1,
        angularDamping: 0.2,
    };
    const { userData: _, ...fields } = def;
    const run = (values: typeof fields) => after((world) => void createBody(world, values));
    expectEveryArgument(run, [fields], {
        other: [
            {
                type: BodyType.Kinematic,
                position: v(4, 5, 6),
                rotation: { v: v(0.2, 0.3, 0.1), s: 0.8 },
                linearVelocity: v(2, 3, 4),
                angularVelocity: v(5, 6, 7),
                linearDamping: 0.3,
                angularDamping: 0.4,
                gravityScale: 0.5,
                sleepThreshold: 0.25,
                safetyFactor: 0.25,
                motionLocks: {
                    linearX: true,
                    linearY: true,
                    linearZ: true,
                    angularX: true,
                    angularY: true,
                    angularZ: true,
                },
                enableSleep: false,
                isAwake: false,
                isBullet: true,
                isEnabled: false,
                allowFastRotation: true,
                enableContactRecycling: false,
            },
        ],
    });
});

test("a body call's every argument reaches the world", () => {
    type Vector = (world: WorldState, body: number, value: Vec3) => void;
    for (const call of [bodySetLinearVelocity, bodySetAngularVelocity] as Vector[])
        expectEveryArgument(
            (value: Vec3) => afterBody((world, body) => call(world, body, value)),
            [v(1, 2, 3)],
        );
    type Push = (world: WorldState, body: number, value: Vec3, wake: boolean) => void;
    for (const call of [
        bodyApplyForceToCenter,
        bodyApplyTorque,
        bodyApplyLinearImpulseToCenter,
        bodyApplyAngularImpulse,
    ] as Push[])
        expectEveryArgument(
            (value: Vec3, wake: boolean) =>
                afterBody((world, body) => {
                    bodySetProperty(world, body, BodyProperty.isAwake, 0);
                    call(world, body, value, wake);
                }),
            [v(1, 2, 3), true],
        );
    type PushAt = (world: WorldState, body: number, value: Vec3, at: Vec3, wake: boolean) => void;
    for (const call of [bodyApplyForce, bodyApplyLinearImpulse] as PushAt[])
        expectEveryArgument(
            (value: Vec3, at: Vec3, wake: boolean) =>
                afterBody((world, body) => {
                    bodySetProperty(world, body, BodyProperty.isAwake, 0);
                    call(world, body, value, at, wake);
                }),
            [v(1, 2, 3), v(3, -1, 2), true],
        );
    const pose = { p: v(1, 2, 3), q: { v: v(0.1, 0.2, 0.3), s: 0.9 } };
    expectEveryArgument(
        (to: typeof pose) => afterBody((world, body) => bodySetTransform(world, body, to.p, to.q)),
        [pose],
    );
    expectEveryArgument(
        (to: typeof pose, seconds: number, wake: boolean) =>
            afterBody((world, body) => {
                bodySetProperty(world, body, BodyProperty.isAwake, 0);
                bodySetTargetTransform(world, body, to, seconds, wake);
            }),
        [pose, 0.5, true],
        // A target's scalar part only picks the shorter way around.
        { other: [{ p: v(2, 3, 4), q: { v: v(0.2, 0.3, 0.4), s: -0.9 } }, 0.25, false] },
    );
    expectEveryArgument(
        (mass: number, center: Vec3, inertia: { cx: Vec3; cy: Vec3; cz: Vec3 }) =>
            afterBody((world, body) => setMassData(world, body, { mass, center, inertia })),
        [2, v(1, 2, 3), { cx: v(5, 0.1, 0.2), cy: v(0.1, 6, 0.3), cz: v(0.2, 0.3, 7) }],
    );
    for (const [name, property] of Object.entries(BodyProperty)) {
        // Each flag starts at the opposite of one of these.
        const [zero, one] = [0, 1].map((value) =>
            afterBody((world, body) => bodySetProperty(world, body, property, value)),
        );
        expect(zero, name).not.toEqual(one);
    }
});

const material = (seed: number): SurfaceMaterial => ({
    friction: 0.1 * seed,
    restitution: 0.05 * seed,
    rollingResistance: 0.02 * seed,
    tangentVelocity: [seed, seed + 1, seed + 2],
    userMaterialId: 0x100000002n * BigInt(seed),
    customColor: 0x10203 * seed,
});

test("a shape definition's every field reaches the world", () => {
    const {
        userData: _,
        materials: __,
        ...fields
    } = {
        ...defaultShapeDef(),
        baseMaterial: material(1),
        filter: { categoryBits: 0x100000002n, maskBits: 0x300000004n, groupIndex: 5 },
    };
    const other: ShapeDef = {
        baseMaterial: material(2),
        density: 2,
        explosionScale: 3,
        filter: { categoryBits: 0x500000006n, maskBits: 0x700000008n, groupIndex: -9 },
        enableCustomFiltering: !fields.enableCustomFiltering,
        isSensor: !fields.isSensor,
        enableSensorEvents: !fields.enableSensorEvents,
        enableContactEvents: !fields.enableContactEvents,
        enableHitEvents: !fields.enableHitEvents,
        enablePreSolveEvents: !fields.enablePreSolveEvents,
        enableSpeculativeContact: !fields.enableSpeculativeContact,
        invokeContactCreation: !fields.invokeContactCreation,
        updateBodyMass: !fields.updateBodyMass,
    };
    const run = (values: typeof fields) =>
        after((world) => {
            // A static body's shape marks its proxy moved only when it may create contacts.
            const fixed = createTestBody(world);
            const moving = createTestBody(world, { type: BodyType.Dynamic });
            for (const body of [fixed, moving])
                createSphereShape(world, body, values, { center: v(0, 0, 0), radius: 0.5 });
        });
    expectEveryArgument(run, [fields], { other: [other as typeof fields] });
    // Both halves of the wide masks, which the first change moves together.
    for (const bits of [0x100000000n, 1n])
        for (const name of ["categoryBits", "maskBits"] as const) {
            const filter = { ...fields.filter, [name]: fields.filter[name] ^ bits };
            expect(run({ ...fields, filter }), `${name} ${bits}`).not.toEqual(run(fields));
        }
});

test("each shape's geometry reaches the world", () => {
    const def = testShapeDef();
    const placed = (create: (world: WorldState, body: number) => void) =>
        after((world) => create(world, createTestBody(world)));
    expectEveryArgument(
        (sphere: { center: Vec3; radius: number }) =>
            placed((world, body) => createSphereShape(world, body, def, sphere)),
        [{ center: v(1, 2, 3), radius: 0.5 }],
    );
    expectEveryArgument(
        (capsule: { center1: Vec3; center2: Vec3; radius: number }) =>
            placed((world, body) => createCapsuleShape(world, body, def, capsule)),
        [{ center1: v(1, 2, 3), center2: v(4, 5, 7), radius: 0.5 }],
    );
    const mesh = createGridMesh(2, 2, 1, 0, true);
    const scaleOf = (scale: Vec3) => {
        let read: Vec3 | undefined;
        after((world) => {
            const shape = createMeshShape(world, createTestBody(world), def, mesh, scale)!;
            read = getShapeGeometryScale(world, shape);
        });
        return read;
    };
    expect(scaleOf(v(1, 2, 3))).toEqual(v(1, 2, 3));
});

test("a shape call's every argument reaches the world", () => {
    expectEveryArgument(
        (sphere: { center: Vec3; radius: number }) =>
            afterBody((world, _, shape) => setShapeSphere(world, shape, sphere)),
        [{ center: v(1, 2, 3), radius: 0.75 }],
    );
    expectEveryArgument(
        (capsule: { center1: Vec3; center2: Vec3; radius: number }) =>
            afterBody((world, _, shape) => setShapeCapsule(world, shape, capsule)),
        [{ center1: v(1, 2, 3), center2: v(4, 5, 7), radius: 0.75 }],
    );
    const mesh = createGridMesh(2, 2, 1, 0, true);
    after((world) => {
        const body = createTestBody(world);
        const def = testShapeDef({ materials: [material(3), material(4)] });
        const shape = createMeshShape(world, body, def, mesh, v(1, 1, 1))!;
        setShapeMesh(world, shape, mesh, v(2, 3, 4));
        expect(getShapeGeometryScale(world, shape)).toEqual(v(2, 3, 4));
        const rounded = ({ tangentVelocity: t, ...m }: SurfaceMaterial): SurfaceMaterial => ({
            ...m,
            friction: Math.fround(m.friction),
            restitution: Math.fround(m.restitution),
            rollingResistance: Math.fround(m.rollingResistance),
            tangentVelocity: t,
        });
        expect(getShapeMaterials(world, shape)).toEqual([material(3), material(4)].map(rounded));
        setShapeMeshMaterial(world, shape, material(1), 1);
        expect(getShapeMaterials(world, shape)).toEqual([material(3), material(1)].map(rounded));
        for (const index of [-1, 2, 0.5])
            expect(() => setShapeMeshMaterial(world, shape, material(1), index)).toThrow(
                new RangeError("physics: mesh material index is out of range"),
            );
    });
    expectEveryArgument(
        (density: number, updateBodyMass: boolean) =>
            afterBody((world, _, shape) => setShapeDensity(world, shape, density, updateBodyMass)),
        [2, true],
    );
    expectEveryArgument(
        (friction: number, restitution: number) =>
            afterBody((world, _, shape) => {
                setShapeFriction(world, shape, friction);
                setShapeRestitution(world, shape, restitution);
            }),
        [0.25, 0.5],
    );
    expectEveryArgument(
        (surface: SurfaceMaterial) =>
            afterBody((world, _, shape) => setShapeSurfaceMaterial(world, shape, surface)),
        [material(1)],
        { other: [material(2)] },
    );
    const filter: Filter = { categoryBits: 0x100000002n, maskBits: 0x300000004n, groupIndex: 5 };
    expectEveryArgument(
        (value: Filter) => afterBody((world, _, shape) => setShapeFilter(world, shape, value)),
        [filter],
        { other: [{ categoryBits: 0x500000006n, maskBits: 0x700000008n, groupIndex: -9 }] },
    );
});

test("a world definition's every field, and each setter's argument, reaches the world", () => {
    const {
        userData: _,
        frictionCallback: __,
        restitutionCallback: ___,
        capacity: ____,
        ...fields
    } = defaultWorldDef();
    const other: typeof fields = {
        gravity: v(1, 2, 3),
        restitutionThreshold: 2,
        restitutionIterations: 3,
        enableRestitutionPropagation: true,
        hitEventThreshold: 4,
        contactHertz: 5,
        contactDampingRatio: 6,
        contactSpeed: 7,
        maximumLinearSpeed: 8,
        isotropicInertiaTolerance: 0.5,
        enableSleep: false,
        enableContinuous: false,
    };
    expectEveryArgument(
        (def: typeof fields) => {
            const world = getWorld(createWorld(undefined, def))!;
            try {
                return snapshot(world);
            } finally {
                destroyWorld(world);
            }
        },
        [fields],
        { other: [other] },
    );
    expectEveryArgument(
        (
            gravity: Vec3,
            tuning: [number, number, number],
            settings: Record<string, number>,
            flag: boolean,
        ) =>
            after((world) => {
                worldSetGravity(world, gravity);
                worldSetContactTuning(world, ...tuning);
                worldSetHitEventThreshold(world, settings.hit!);
                worldSetRestitutionThreshold(world, settings.restitution!);
                worldSetRestitutionIterations(world, settings.iterations!);
                worldSetContactRecycleDistance(world, settings.recycle!);
                worldSetIsotropicInertiaTolerance(world, settings.tolerance!);
                worldSetMaximumLinearSpeed(world, settings.speed!);
                worldEnableRestitutionPropagation(world, flag);
            }),
        [
            v(1, 2, 3),
            [4, 5, 6],
            { hit: 7, restitution: 8, iterations: 9, recycle: 10, tolerance: 0.5, speed: 11 },
            true,
        ],
        {
            other: [
                v(2, 3, 4),
                [5, 6, 7],
                { hit: 8, restitution: 9, iterations: 10, recycle: 11, tolerance: 0.25, speed: 12 },
                false,
            ],
        },
    );
});

test("a step hands the solver every setting", () => {
    // Bodies that land, bounce, slide, fly past the speed limit and come to rest within two seconds.
    const trace = (change: (world: WorldState) => void) => {
        const world = createTestWorld();
        try {
            createHullShape(world, createTestBody(world), testShapeDef(), makeBoxHull(20, 0.5, 20));
            for (const [x, y, speed, restitution] of [
                [0, 1.1, 0, 0],
                [3, 4, -30, 0.5],
                [3, 5.1, -30, 0],
                [6, 1.2, -4, 0.8],
                [9, 60, -399, 0],
            ] as const) {
                const body = createTestBody(world, {
                    type: BodyType.Dynamic,
                    position: v(x, y, 0),
                    linearVelocity: v(0.1, speed, 0),
                });
                const def = testShapeDef({ enableHitEvents: true });
                def.baseMaterial.restitution = restitution;
                createHullShape(world, body, def, makeBoxHull(0.5, 0.5, 0.5));
            }
            change(world);
            return Array.from({ length: 120 }, () => {
                stepTestWorld(world, 1 / 60);
                return [hashWorldState(world), eventCount(world, EventKind.ContactHit)];
            });
        } finally {
            destroyTestWorld(world);
        }
    };
    const base = trace(() => {});
    expect(trace(() => {})).toEqual(base);
    const settings = {
        gravity: v(0, -9, 0),
        contactHertz: 20,
        contactDampingRatio: 5,
        contactSpeed: 1,
        maxLinearSpeed: 50,
        restitutionThreshold: 20,
        restitutionIterations: 0,
        enableRestitutionPropagation: true,
        hitEventThreshold: 20,
        contactRecycleDistance: 0,
        enableWarmStarting: false,
        enableContinuous: false,
        enableSleep: false,
    } satisfies Partial<WorldState>;
    for (const [name, value] of Object.entries(settings))
        expect(
            trace((world) => void Object.assign(world, { [name]: value })),
            name,
        ).not.toEqual(base);
});
