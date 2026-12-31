import { expect, test } from "bun:test";
import { restore, snapshot } from "../api/snapshot";
import { ContactField, contactField, setContactField } from "../collision/contact";
import { contactHit, readContactManifolds, readContactMaterial } from "../collision/manifoldstore";
import type { Mat3, Vec3 } from "../common/records";
import { BodyType, defaultSurfaceMaterial } from "../common/types";
import { createSphereShape } from "../shapes/shape";
import { createFilterJoint, defaultJointDef } from "../solver/joint";
import {
    createTestBody,
    createTestWorld,
    destroyTestWorld,
    stepTestWorld,
    testShapeDef,
} from "../testing";
import { getBodySim } from "../world/body";
import { WorldCountersBuffer } from "../world/counters";
import { createStepProfile, readStepProfile } from "../world/profile";
import type { WorldState } from "../world/world";
import {
    readSimCenter,
    readSimInvInertiaLocal,
    readSimInvInertiaWorld,
    readSimInvMass,
    readSimLocalCenter,
    readSimTransform,
    readStateAngularVelocity,
    readStateLinearVelocity,
    simFlags,
    simOffset,
} from "./bodycolumns";
import { BODY_RECORD_STRIDE, BodyField, bodyField, bodyInertia, setBodyField } from "./bodyrecords";
import { SIM_STRIDE } from "./columns";
import {
    DIR_BLOCK,
    DIR_COUNT,
    DIR_FLAGS,
    DIR_STRIDE,
    M_POINT_COUNT,
    M_POINTS,
    MANIFOLD_STRIDE,
    P_PERSISTED,
    POINT_STRIDE,
} from "./contact-layout";
import {
    JOINT_RECORD_WORDS,
    JointField,
    jointField,
    jointViews,
    setJointField,
} from "./jointrecords";
import { type Kernel, kernel } from "./kernel";
import { readFatAabb, readShapeAabb, SHAPE_STRIDE } from "./shapecolumns";
import { ShapeField, setShapeField, shapeField, shapeScalar } from "./shaperecords";

const vec = (): Vec3 => ({ x: 0, y: 0, z: 0 });
const mat = (): Mat3 => ({ cx: vec(), cy: vec(), cz: vec() });
/** `count` consecutive numbers from `first`, as the vector or matrix that reads them. */
const v = (first: number): Vec3 => ({ x: first, y: first + 1, z: first + 2 });
const m = (first: number): Mat3 => ({ cx: v(first), cy: v(first + 3), cz: v(first + 6) });
const box = (first: number) => ({ lowerBound: v(first), upperBound: v(first + 3) });
const emptyBox = () => ({ lowerBound: vec(), upperBound: vec() });

/** Two touching bodies joined by a filter that lets them collide, so each record kind exists twice. */
function scene(run: (world: WorldState) => void): void {
    const world = createTestWorld({ gravity: vec() });
    try {
        for (const x of [0, 0.9])
            createSphereShape(
                world,
                createTestBody(world, { type: BodyType.Dynamic, position: { x, y: 0, z: 0 } }),
                testShapeDef(),
                { center: vec(), radius: 0.5 },
            );
        for (let i = 0; i < 2; i++)
            createFilterJoint(world, {
                ...defaultJointDef(),
                bodyIdA: 0,
                bodyIdB: 1,
                collideConnected: true,
            });
        stepTestWorld(world, 1 / 60);
        const saved = snapshot(world);
        try {
            run(world);
        } finally {
            // Destroying the world walks its records, which hold numbers no solver wrote.
            restore(world, saved);
        }
    } finally {
        destroyTestWorld(world);
    }
}

// Each record is filled with its own word numbers, so a reader that takes the wrong word shows which.
test("each body, state and sim read takes its own words", () => {
    scene((world) => {
        const store = world.bodyStore;
        for (const body of [0, 1]) {
            const sim = getBodySim(world, body);
            const at = 100 * body;
            store.memoryF.set(
                Array.from({ length: SIM_STRIDE }, (_, i) => at + i),
                simOffset(world, sim),
            );
            store.stateF.set(
                [1, 2, 3, 4, 5, 6].map((i) => at + i),
                body * 14,
            );
        }
        for (const body of [0, 1]) {
            const sim = getBodySim(world, body);
            const at = 100 * body;
            expect(readSimTransform(world, sim, { p: vec(), q: { v: vec(), s: 0 } })).toEqual({
                p: v(at),
                q: { v: v(at + 3), s: at + 6 },
            });
            expect(readSimCenter(world, sim, vec())).toEqual(v(at + 7));
            expect(readSimLocalCenter(world, sim, vec())).toEqual(v(at + 17));
            expect(readSimInvMass(world, sim)).toBe(at + 26);
            expect(bodyInertia(world, body, mat())).toEqual(m(at + 27));
            expect(readSimInvInertiaLocal(world, sim, mat())).toEqual(m(at + 36));
            expect(readSimInvInertiaWorld(world, sim, mat())).toEqual(m(at + 45));
            expect(new Float32Array(new Uint32Array([simFlags(world, sim)]).buffer)[0]).toBe(
                at + 62,
            );
            expect(readStateLinearVelocity(world, body, vec())).toEqual(v(at + 1));
            expect(readStateAngularVelocity(world, body, vec())).toEqual(v(at + 4));
        }
    });
});

test("each body, shape, joint and contact field reads back what is written to it alone", () => {
    scene((world) => {
        /** Writes a distinct value to every field of both records, then reads them all. */
        const roundTrip = (
            fields: Record<string, number>,
            write: (id: number, field: number, value: number) => void,
            read: (id: number, field: number) => number,
            value = (id: number, i: number) => 1 + 40 * id + i,
        ) => {
            const entries = Object.entries(fields);
            const cells = [0, 1].flatMap((id) =>
                entries.map(([name, field], i) => ({ id, name, field, value: value(id, i) })),
            );
            for (const cell of cells) write(cell.id, cell.field, cell.value);
            expect(cells.map((cell) => ({ ...cell, value: read(cell.id, cell.field) }))).toEqual(
                cells,
            );
        };
        const { userData, ...bodyFields } = BodyField;
        roundTrip(
            bodyFields,
            (id, field, value) => setBodyField(world, id, field as BodyField, value),
            (id, field) => bodyField(world, id, field as BodyField),
        );
        const caller = {};
        setBodyField(world, 1, userData, caller);
        expect(bodyField(world, 1, userData)).toBe(caller);
        const { localCentroid, density, explosionScale, aabbMargin, ...shapeWords } = ShapeField;
        roundTrip(
            shapeWords,
            (id, field, value) => setShapeField(world, id, field, value),
            (id, field) => shapeField(world, id, field),
        );
        roundTrip(
            { density, explosionScale, aabbMargin, x: localCentroid, y: 17, z: 18 },
            (id, field, value) => setShapeField(world, id, field, value),
            (id, field) => shapeScalar(world, id, field),
            (id, i) => 0.5 + 10 * id + i,
        );
        const { collideConnected, ...jointFields } = JointField;
        roundTrip(
            jointFields,
            (id, field, value) => setJointField(world, id, field, value),
            (id, field) => jointField(world, id, field),
        );
        for (const value of [0, 1]) {
            setJointField(world, 1, collideConnected, value);
            expect(jointField(world, 1, collideConnected)).toBe(value);
            expect(jointField(world, 1, JointField.generation)).toBeGreaterThan(1);
        }
        const one = Object.fromEntries(
            Object.entries(ContactField).filter(([, field]) => field < DIR_STRIDE),
        );
        for (const [i, field] of Object.values(one).entries())
            setContactField(world, 0, field, 100 + i);
        expect(Object.values(one).map((field) => contactField(world, 0, field))).toEqual(
            Object.keys(one).map((_, i) => 100 + i),
        );
    });
});

test("signed links read -1, and packed generations stay in their sixteen bits", () => {
    scene((world) => {
        setBodyField(world, 0, BodyField.headContactKey, -1);
        setBodyField(world, 0, BodyField.flags, 0x80000000);
        setBodyField(world, 0, BodyField.generation, 0x12345);
        setShapeField(world, 0, ShapeField.nextShapeId, -1);
        setShapeField(world, 0, ShapeField.flags, 0x5a);
        setShapeField(world, 0, ShapeField.generation, 0x12345);
        setJointField(world, 0, JointField.nextKeyA, -1);
        setJointField(world, 0, JointField.collideConnected, 1);
        setJointField(world, 0, JointField.generation, 0x12345);
        setContactField(world, 0, ContactField.setIndex, -1);
        setContactField(world, 0, ContactField.generation, 0xffffffff);
        expect([
            bodyField(world, 0, BodyField.headContactKey),
            bodyField(world, 0, BodyField.flags),
            bodyField(world, 0, BodyField.generation),
            shapeField(world, 0, ShapeField.nextShapeId),
            shapeField(world, 0, ShapeField.flags),
            shapeField(world, 0, ShapeField.generation),
            jointField(world, 0, JointField.nextKeyA),
            jointField(world, 0, JointField.collideConnected),
            jointField(world, 0, JointField.generation),
            contactField(world, 0, ContactField.setIndex),
            contactField(world, 0, ContactField.generation),
        ]).toEqual([-1, 0x80000000, 0x2345, -1, 0x5a, 0x2345, -1, 1, 0x2345, -1, 0xffffffff]);
        // A generation written whole would spill into the flags beside it.
        const record = kernel(undefined).jointRecordPtr() >>> 2;
        expect(jointViews(kernel(undefined)).words[record + 14]).toBe(0x12345);
        expect(world.bodyStore.recordU[BODY_RECORD_STRIDE - 2]! >>> 16).toBe(0);
        expect(JOINT_RECORD_WORDS).toBe(15);
    });
});

test("each shape bound, material and manifold read takes its own words", () => {
    scene((world) => {
        const { shapeF, fatF } = world.shapeStore;
        for (const shape of [0, 1]) {
            shapeF.set(
                [1, 2, 3, 4, 5, 6].map((i) => i + 10 * shape),
                shape * SHAPE_STRIDE + 10,
            );
            fatF.set(
                [1, 2, 3, 4, 5, 6].map((i) => i + 50 + 10 * shape),
                shape * 6,
            );
        }
        expect(readShapeAabb(world, 1, emptyBox())).toEqual(box(11));
        expect(readFatAabb(world, 1, emptyBox())).toEqual(box(61));
        const store = world.shapeStore;
        const at = (kernel(undefined).shapeMaterialPtr(world.worldId, 1) >>> 0) / 4;
        store.materialF.set([1, 2, 3, 4, 5, 6], at);
        store.materialU.set([7, 0x80000000, 9], at + 6);
        expect(store.readMaterialAt(1, 0, defaultSurfaceMaterial())).toEqual({
            friction: 1,
            restitution: 2,
            rollingResistance: 3,
            tangentVelocity: [4, 5, 6],
            userMaterialId: 0x8000000000000007n,
            customColor: 9,
        });

        const manifolds = world.manifoldStore;
        const count = manifolds.dirU[DIR_COUNT]!;
        expect(count).toBe(1);
        const base = manifolds.dirU[DIR_BLOCK]! >>> 2;
        const kept = manifolds.poolU[base + M_POINT_COUNT]!;
        expect(kept).toBe(1);
        manifolds.poolF.set(
            Array.from({ length: MANIFOLD_STRIDE }, (_, i) => i),
            base,
        );
        manifolds.poolU[base + M_POINT_COUNT] = 2;
        manifolds.poolU[base + M_POINTS + POINT_STRIDE + P_PERSISTED] = 1;
        const [manifold] = readContactManifolds(world, 0);
        const words = (value: unknown): number[] =>
            typeof value === "number"
                ? [value]
                : typeof value === "object" && value !== null
                  ? Object.values(value).flatMap(words)
                  : [];
        // Every number the manifold reports is the word it came from, so all differ.
        const { points, pointCount, ...rest } = manifold!;
        expect(pointCount).toBe(2);
        expect(points.map(({ persisted }) => persisted)).toEqual([false, true]);
        const float = (bits: number) => new Float32Array(new Uint32Array([bits]).buffer)[0]!;
        const seen = [
            ...words(rest),
            ...points.flatMap(({ featureId, triangleIndex, persisted: _, ...point }) => [
                ...words(point),
                float(featureId),
                float(triangleIndex),
            ]),
        ];
        expect(new Set(seen).size).toBe(seen.length);
        expect(seen.every((word) => word < MANIFOLD_STRIDE)).toBe(true);
        for (const vector of [
            rest.normal,
            rest.frictionImpulse,
            rest.rollingImpulse,
            points[1]!.anchorA,
            points[1]!.anchorB,
        ])
            expect(vector).toEqual(v(vector.x));

        const mixed = readContactMaterial(
            new Float32Array(Array.from({ length: 2 * DIR_STRIDE }, (_, i) => i)),
            1,
        );
        const material = words(mixed);
        expect(new Set(material).size).toBe(6);
        expect(material.every((word) => word >= DIR_STRIDE)).toBe(true);
        expect(mixed.tangentVelocity).toEqual(v(mixed.tangentVelocity.x));
        const flags = new Uint32Array(2 * DIR_STRIDE);
        flags[DIR_STRIDE + DIR_FLAGS] = 2;
        expect([contactHit(flags, 0), contactHit(flags, 1)]).toEqual([false, true]);
    });
});

test("each profile and counter field takes its own word, and bytes past 2 GiB stay positive", () => {
    const memory = new WebAssembly.Memory({ initial: 1 });
    const pointer = 4096;
    const k = {
        memory,
        worldCounters: () => pointer,
    } as unknown as Kernel;
    const words = new Int32Array(memory.buffer, pointer, 50);
    words.set(Array.from({ length: 50 }, (_, i) => i + 1));
    const buffer = new WorldCountersBuffer();
    const counters = buffer.read(k, 0);
    expect(Object.values(counters).flat()).toEqual(Array.from({ length: 50 }, (_, i) => i + 1));
    words[11] = -1;
    expect(buffer.read(k, 0).byteCount).toBe(0xffffffff);
    memory.grow(1);
    new Int32Array(memory.buffer, pointer, 1)[0] = 77;
    expect(buffer.read(k, 0).bodyCount).toBe(77);

    const world = createTestWorld();
    try {
        const start = kernel(undefined).stepProfilePtr(world.worldId) >>> 2;
        const names = Object.keys(createStepProfile());
        jointViews(kernel(undefined)).floats.set(
            names.map((_, i) => i + 1),
            start,
        );
        readStepProfile(world);
        expect(Object.entries(world.profile)).toEqual(names.map((name, i) => [name, i + 1]));
    } finally {
        destroyTestWorld(world);
    }
});
