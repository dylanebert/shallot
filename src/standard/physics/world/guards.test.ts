import { expect, test } from "bun:test";
import type { EntityRef } from "../../../engine";
import { makeJointId, makeShapeId } from "../api/config";
import { restore, snapshot } from "../api/snapshot";
import { contactIsValid } from "../collision/contact";
import { readContactMaterial } from "../collision/manifoldstore";
import type { EntityId } from "../common/ids";
import type { Vec3 } from "../common/records";
import { BodyType, defaultSurfaceMaterial } from "../common/types";
import { makeBoxHull } from "../shapes/build-hull";
import { createGridMesh } from "../shapes/mesh";
import {
    createMeshShape,
    createSphereShape,
    setShapeCapsule,
    setShapeHull,
    setShapeMesh,
    setShapeSphere,
    shapeIsValid,
} from "../shapes/shape";
import { createFilterJoint, defaultJointDef, jointIsValid } from "../solver/joint";
import {
    createTestBody,
    createTestWorld,
    destroyTestWorld,
    stepTestWorld,
    testShapeDef,
} from "../testing";
import {
    BodyProperty,
    bodyDisable,
    bodyEnable,
    bodyIsAwake,
    bodyIsValid,
    bodySetAwake,
    bodySetProperty,
    makeBodyId,
    setMassData,
} from "./body";
import {
    bindShapeEntity,
    pruneShapeEntities,
    retireShapeEntity,
    shapeEntityAt,
} from "./shape-entities";
import {
    getWorld,
    MAX_WORLDS,
    type WorldState,
    worldEnableRestitutionPropagation,
    worldEnableSleeping,
    worldSetContactRecycleDistance,
    worldSetContactTuning,
    worldSetCustomFilterCallback,
    worldSetGravity,
    worldSetHitEventThreshold,
    worldSetIsotropicInertiaTolerance,
    worldSetMaximumLinearSpeed,
    worldSetPreSolveCallback,
    worldSetRestitutionIterations,
    worldSetRestitutionThreshold,
} from "./world";

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const inertia = { cx: v(1, 0, 0), cy: v(0, 1, 0), cz: v(0, 0, 1) };

/** Two touching dynamic spheres with a joint, stepped so that they have a contact. */
function scene(): WorldState {
    const world = createTestWorld({ gravity: v(0, 0, 0) });
    for (const x of [0, 0.9])
        createSphereShape(
            world,
            createTestBody(world, { type: BodyType.Dynamic, position: v(x, 0, 0) }),
            testShapeDef(),
            { center: v(0, 0, 0), radius: 0.5 },
        );
    createFilterJoint(world, {
        ...defaultJointDef(),
        bodyIdA: 0,
        bodyIdB: 1,
        collideConnected: true,
    });
    stepTestWorld(world, 1 / 60);
    return world;
}

/** A destroyed world's own fields, without the views and the worlds it can no longer reach. */
const snapshotFields = ({
    bodyStore,
    shapeStore,
    manifoldStore,
    queryColumns,
    ...fields
}: WorldState) => fields;
const plain = (_: string, value: unknown) =>
    typeof value === "bigint" || typeof value === "function" ? String(value) : value;

const setters: Record<string, (world: WorldState) => void> = {
    gravity: (w) => worldSetGravity(w, v(1, 2, 3)),
    "hit threshold": (w) => worldSetHitEventThreshold(w, 9),
    "restitution threshold": (w) => worldSetRestitutionThreshold(w, 9),
    "restitution iterations": (w) => worldSetRestitutionIterations(w, 9),
    "restitution propagation": (w) => worldEnableRestitutionPropagation(w, true),
    "contact tuning": (w) => worldSetContactTuning(w, 9, 9, 9),
    "recycle distance": (w) => worldSetContactRecycleDistance(w, 9),
    "inertia tolerance": (w) => worldSetIsotropicInertiaTolerance(w, 0.9),
    "maximum speed": (w) => worldSetMaximumLinearSpeed(w, 9),
    "custom filter": (w) => worldSetCustomFilterCallback(w, () => true),
    "pre-solve": (w) => worldSetPreSolveCallback(w, () => true),
    sleeping: (w) => worldEnableSleeping(w, false),
};
const bodySetters: typeof setters = {
    property: (w) => bodySetProperty(w, 0, BodyProperty.linearDamping, 9),
    disable: (w) => bodyDisable(w, 0),
    mass: (w) => setMassData(w, 0, { mass: 9, center: v(0, 0, 0), inertia }),
};

test("a locked world ignores each setter that an unlocked one takes", () => {
    for (const [name, set] of Object.entries({ ...setters, ...bodySetters })) {
        const world = scene();
        try {
            const before = snapshot(world);
            world.locked = true;
            set(world);
            world.locked = false;
            expect(snapshot(world), name).toEqual(before);
            set(world);
            expect(snapshot(world), name).not.toEqual(before);
        } finally {
            destroyTestWorld(world);
        }
    }
    const world = scene();
    bodyDisable(world, 0);
    const disabled = snapshot(world);
    world.locked = true;
    bodyEnable(world, 0);
    destroyTestWorld(world);
    world.locked = false;
    expect(snapshot(world)).toEqual(disabled);
    destroyTestWorld(world);
});

test("a destroyed world ignores each setter, and leaves its slot's next world alone", () => {
    const old = scene();
    destroyTestWorld(old);
    const next = scene();
    try {
        expect(next.worldId).toBe(old.worldId);
        const settings = () => JSON.stringify([snapshot(next), snapshotFields(old)], plain);
        const before = settings();
        for (const [name, set] of Object.entries(setters)) {
            set(old);
            expect(settings(), name).toBe(before);
        }
        destroyTestWorld(old);
        expect(settings()).toBe(before);
    } finally {
        destroyTestWorld(next);
    }
});

test("clearing a world's own callback keeps the gate its ECS callback needs", () => {
    for (const [set, ecs] of [
        [worldSetCustomFilterCallback, "worldCustomFilterCallback"],
        [worldSetPreSolveCallback, "worldPreSolveCallback"],
    ] as const) {
        const world = createTestWorld({ gravity: v(0, 0, 0) });
        try {
            for (const x of [0, 0.9]) {
                const shape = createSphereShape(
                    world,
                    createTestBody(world, { type: BodyType.Dynamic, position: v(x, 0, 0) }),
                    testShapeDef({ enableCustomFiltering: true, enablePreSolveEvents: true }),
                    { center: v(0, 0, 0), radius: 0.5 },
                )!;
                const { generation } = makeShapeId(world, shape);
                bindShapeEntity(
                    world.shapeEntities,
                    shape,
                    generation,
                    (shape + 1) as EntityRef,
                    (shape + 5) as EntityRef,
                );
            }
            const seen: unknown[] = [];
            const callback = (_: unknown, a: EntityRef, b: EntityRef) => seen.push([a, b]) > 0;
            Object.assign(world, { [ecs]: callback });
            set(world, null);
            stepTestWorld(world, 1 / 60);
            expect(seen, ecs).toEqual([[1, 2]]);
        } finally {
            destroyTestWorld(world);
        }
    }
});

test("an id is valid for its live record alone, and never in a destroyed world", () => {
    const world = scene();
    const ids: [(world: WorldState, id: EntityId) => boolean, EntityId][] = [
        [bodyIsValid, makeBodyId(world, 1)],
        [shapeIsValid, makeShapeId(world, 1)],
        [jointIsValid, makeJointId(world, 0)],
        [contactIsValid, { index1: 1, world0: world.worldId, generation: 1 }],
    ];
    for (const [valid, id] of ids) {
        const at = (change: Partial<EntityId>) => valid(world, { ...id, ...change });
        expect(at({}), valid.name).toBe(true);
        expect(at({ generation: id.generation + 1 }), valid.name).toBe(false);
        expect(
            [0, -1, 1000, 1e6].map((index1) => at({ index1, generation: 0 })),
            valid.name,
        ).toEqual([false, false, false, false]);
    }
    destroyTestWorld(world);
    const next = scene();
    try {
        for (const [valid, id] of ids) {
            expect(valid(next, id), valid.name).toBe(true);
            expect(valid(world, id), valid.name).toBe(false);
        }
    } finally {
        destroyTestWorld(next);
    }
});

test("a world id names its live world alone, and the registry refuses one world too many", () => {
    const def = { gravity: v(0, 0, 0) };
    const made: WorldState[] = [];
    try {
        expect(() => {
            for (let i = 0; i <= MAX_WORLDS; i++) made.push(createTestWorld(def));
        }).toThrow(new Error(`physics: B3_MAX_WORLDS of ${MAX_WORLDS} exceeded`));
        const world = made.pop()!;
        const id = { index1: world.worldId + 1, generation: world.generation };
        expect(getWorld(id)).toBe(world);
        for (const index1 of [0, -1, MAX_WORLDS + 1])
            expect(getWorld({ index1, generation: 0 })).toBeUndefined();
        destroyTestWorld(world);
        expect(getWorld(id)).toBeUndefined();
        const next = createTestWorld(def);
        made.push(next);
        expect(next.worldId).toBe(world.worldId);
        expect(next.generation).toBe((world.generation + 1) & 0xffff);
        expect(getWorld(id)).toBeUndefined();
    } finally {
        for (const world of made) destroyTestWorld(world);
    }
});

test("only turning sleep off wakes the sleeping", () => {
    const world = scene();
    try {
        const lone = createTestBody(world, { type: BodyType.Dynamic, position: v(9, 0, 0) });
        for (const enabled of [true, false, true]) {
            bodySetAwake(world, lone, false);
            worldEnableSleeping(world, enabled);
            expect([bodyIsAwake(world, lone), world.enableSleep]).toEqual([!enabled, enabled]);
        }
    } finally {
        destroyTestWorld(world);
    }
});

test("a shape that takes other geometry releases the mesh it held", () => {
    const world = createTestWorld();
    try {
        const body = createTestBody(world);
        const mesh = () => createGridMesh(2, 2, 1, 0, true);
        const replace: ((shape: number) => void)[] = [
            (shape) => setShapeSphere(world, shape, { center: v(0, 0, 0), radius: 1 }),
            (shape) =>
                setShapeCapsule(world, shape, {
                    center1: v(0, 0, 0),
                    center2: v(1, 0, 0),
                    radius: 1,
                }),
            (shape) => setShapeHull(world, shape, makeBoxHull(1, 1, 1)),
        ];
        for (const change of replace) {
            const shape = createMeshShape(world, body, testShapeDef(), mesh(), v(1, 1, 1))!;
            expect(world.geometryIdentityValues.size).toBe(1);
            change(shape);
            expect(world.geometryIdentityValues.size).toBe(0);
        }
        const shape = createMeshShape(world, body, testShapeDef(), mesh(), v(1, 1, 1))!;
        const next = mesh();
        setShapeMesh(world, shape, next, v(1, 1, 1));
        expect([...world.geometryIdentityValues.values()]).toEqual([next]);
        expect([...world.geometryIdentityValues.values()][0]).toBe(next);
    } finally {
        destroyTestWorld(world);
    }
});

test("a restored world names the shapes its unread events do", () => {
    const world = createTestWorld();
    try {
        const [shape, body] = [3, 4] as unknown as [EntityRef, EntityRef];
        bindShapeEntity(world.shapeEntities, 0, 2, shape, body);
        retireShapeEntity(world.shapeEntities, 0, 2);
        const saved = snapshot(world);
        pruneShapeEntities(world.shapeEntities);
        const out = { shape: 0 as EntityRef, body: 0 as EntityRef };
        expect(shapeEntityAt(world.shapeEntities, 0, 2, out)).toBe(false);
        restore(world, saved);
        expect(shapeEntityAt(world.shapeEntities, 0, 2, out)).toBe(true);
        expect(out).toEqual({ shape, body });
    } finally {
        destroyTestWorld(world);
    }
});

test("restore refuses what is not a snapshot", () => {
    const world = createTestWorld();
    try {
        const saved = snapshot(world);
        for (const bad of [
            null,
            undefined,
            5,
            {},
            { ...saved, bytes: [] },
            { ...saved, state: null },
        ])
            expect(() => restore(world, bad as never)).toThrow(
                new Error("physics: invalid world snapshot"),
            );
    } finally {
        destroyTestWorld(world);
    }
});

test("each mix rule a world sets is called, and the kernel's own mixes what is left", () => {
    const material = (friction: number, restitution: number, userMaterialId: bigint) => ({
        ...defaultSurfaceMaterial(),
        friction,
        restitution,
        userMaterialId,
    });
    const run = (rules: ("friction" | "restitution")[], ecs: boolean) => {
        const calls: unknown[] = [];
        const rule = (name: string) =>
            ecs
                ? (_: unknown, a: number, idA: bigint, b: number, idB: bigint) => {
                      calls.push([name, a, idA, b, idB]);
                      return 0.125;
                  }
                : (a: number, idA: bigint, b: number, idB: bigint) => {
                      calls.push([name, a, idA, b, idB]);
                      return 0.125;
                  };
        const world = createTestWorld({ gravity: v(0, 0, 0) });
        try {
            for (const [x, baseMaterial] of [
                [0, material(0.25, 0.5, 7n)],
                [0.9, material(1, 0.75, 8n)],
            ] as const)
                createSphereShape(
                    world,
                    createTestBody(world, { type: BodyType.Dynamic, position: v(x, 0, 0) }),
                    testShapeDef({ baseMaterial }),
                    { center: v(0, 0, 0), radius: 0.5 },
                );
            for (const name of rules)
                Object.assign(
                    world,
                    ecs
                        ? {
                              [name === "friction"
                                  ? "worldFrictionCallback"
                                  : "worldRestitutionCallback"]: rule(name),
                          }
                        : { [`${name}Callback`]: rule(name) },
                );
            stepTestWorld(world, 1 / 60);
            const { friction, restitution } = readContactMaterial(world.manifoldStore.dirF, 0);
            return { calls, friction, restitution };
        } finally {
            destroyTestWorld(world);
        }
    };
    // Box3D's own rules are the geometric mean and the larger.
    const own = { friction: 0.5, restitution: 0.75 };
    expect(run([], false)).toEqual({ calls: [], ...own });
    for (const ecs of [false, true]) {
        const friction = ["friction", 0.25, 7n, 1, 8n];
        const restitution = ["restitution", 0.5, 7n, 0.75, 8n];
        expect(run(["friction"], ecs)).toEqual({ ...own, calls: [friction], friction: 0.125 });
        expect(run(["restitution"], ecs)).toEqual({
            ...own,
            calls: [restitution],
            restitution: 0.125,
        });
        expect(run(["friction", "restitution"], ecs)).toEqual({
            calls: [friction, restitution],
            friction: 0.125,
            restitution: 0.125,
        });
    }
});
