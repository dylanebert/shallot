import { expect, test } from "bun:test";
import { World } from "../../../engine";
import { makeJointId, makeShapeId } from "../api/config";
import { type PhysicsSnapshot, restore, snapshot } from "../api/snapshot";
import type { EntityId } from "../common/ids";
import type { Vec3 } from "../common/records";
import { BodyType, defaultSurfaceMaterial, ShapeType } from "../common/types";
import { BodyField, bodyField } from "../kernel/bodyrecords";
import { hullDatabaseIndex } from "../kernel/geocolumns";
import { kernel } from "../kernel/kernel";
import { ShapeField, shapeField } from "../kernel/shaperecords";
import { randomFrom } from "../random.fixture";
import { makeBoxHull } from "../shapes/build-hull";
import { createCompound } from "../shapes/compound";
import { createGrid } from "../shapes/heightfield";
import { createGridMesh } from "../shapes/mesh";
import {
    createCapsuleShape,
    createCompoundShape,
    createHeightFieldShape,
    createHullShape,
    createMeshShape,
    createSphereShape,
    destroyShape,
    getShapeMaterials,
    setShapeCapsule,
    setShapeHull,
    setShapeMesh,
    setShapeSphere,
    shapeIsValid,
} from "../shapes/shape";
import {
    createFilterJoint,
    defaultJointDef,
    destroyJointInternal,
    jointIsValid,
} from "../solver/joint";
import {
    createTestBody,
    createTestWorld,
    destroyTestWorld,
    stepTestWorld,
    testShapeDef,
} from "../testing";
import { bodyIsValid, destroyBody, makeBodyId } from "./body";
import { hashWorldState } from "./hash";
import { type WorldState, worldCounters } from "./world";

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const one = v(1, 1, 1);
// Callers share geometry across shapes, so each kind has two.
const meshes = [createGridMesh(2, 2, 1, 2, true), createGridMesh(3, 2, 1, 1, false)];
const fields = [createGrid(3, 3, one, false), createGrid(4, 3, one, false)];
const hulls = [makeBoxHull(0.5, 0.5, 0.5), makeBoxHull(0.4, 0.5, 0.6), makeBoxHull(0.5, 0.5, 0.5)];
const compounds = [1, 2].map(
    (radius) =>
        createCompound({
            spheres: [
                { sphere: { center: v(0, 0, 0), radius }, material: defaultSurfaceMaterial() },
            ],
        })!,
);

type ShapeModel = {
    id: EntityId;
    body: number;
    geometry: object | null;
    user: object;
    material: bigint | null;
};
type Model = {
    bodies: Map<number, { id: EntityId; user: object; fixed: boolean }>;
    shapes: Map<number, ShapeModel>;
    joints: Map<number, { id: EntityId; bodies: number[]; user: object }>;
};
type Subject = { world: WorldState; model: Model };
const copy = (model: Model): Model => ({
    bodies: new Map(model.bodies),
    shapes: new Map(Array.from(model.shapes, ([slot, shape]) => [slot, { ...shape }])),
    joints: new Map(model.joints),
});
const at = (world: WorldState, id: EntityId) => ({ ...id, world0: world.worldId });

function check({ world, model }: Subject, dead: EntityId[][]): void {
    const { bodies, shapes, joints } = model;
    expect(worldCounters(world)).toMatchObject({
        bodyCount: bodies.size,
        shapeCount: shapes.size,
        jointCount: joints.size,
    });
    for (const [slot, { id, user }] of bodies) {
        expect(bodyIsValid(world, at(world, id))).toBe(true);
        expect(world.bodyUserData[slot]).toBe(user);
        const owned = [...shapes].filter(([, shape]) => shape.body === slot);
        expect(bodyField(world, slot, BodyField.shapeCount)).toBe(owned.length);
    }
    for (const [slot, { id, user, body, material }] of shapes) {
        expect(shapeIsValid(world, at(world, id))).toBe(true);
        expect(world.shapeUserData[slot]).toBe(user);
        expect(shapeField(world, slot, ShapeField.bodyId)).toBe(body);
        if (material !== null)
            expect(getShapeMaterials(world, slot)[0]!.userMaterialId).toBe(material);
    }
    for (const [slot, { id, user }] of joints) {
        expect(jointIsValid(world, at(world, id))).toBe(true);
        expect(world.jointUserData[slot]).toBe(user);
    }
    // A slot nothing lives in keeps no caller's value.
    const held = (values: unknown[], live: Map<number, unknown>) =>
        values.flatMap((value, slot) => (value == null || live.has(slot) ? [] : [slot]));
    expect(held(world.bodyUserData, bodies)).toEqual([]);
    expect(held(world.shapeUserData, shapes)).toEqual([]);
    expect(held(world.jointUserData, joints)).toEqual([]);
    const shared = new Set([...shapes.values()].map(({ geometry }) => geometry));
    const identities = new Set([...meshes, ...fields, ...compounds].filter((g) => shared.has(g)));
    expect(new Set(world.geometryIdentityValues.values())).toEqual(identities);
    expect(world.geometryIdentityValues.size).toBe(identities.size);
    const k = kernel(world.ecsState);
    expect(k.geometryDatabaseCount(world.worldId)).toBe(identities.size);
    // The first and last hulls hold the same bytes, so they share one copy.
    const boxes = [...shapes.values()].map(({ geometry }) => hulls.indexOf(geometry as never) % 2);
    for (const kind of [0, 1]) {
        const users = boxes.filter((box) => box === kind).length;
        if (users)
            expect(k.hullDatabaseRefs(world.worldId, hullDatabaseIndex(world, hulls[kind]!))).toBe(
                users,
            );
        else
            expect(() => hullDatabaseIndex(world, hulls[kind]!)).toThrow(
                new Error("hull is not retained by this world"),
            );
    }
    const alive = (ids: Iterable<{ id: EntityId }>) =>
        new Set(Array.from(ids, ({ id }) => `${id.index1} ${id.generation}`));
    for (const [i, [live, valid]] of (
        [
            [alive(bodies.values()), bodyIsValid],
            [alive(shapes.values()), shapeIsValid],
            [alive(joints.values()), jointIsValid],
        ] as const
    ).entries())
        for (const id of dead[i]!)
            expect(valid(world, at(world, id))).toBe(live.has(`${id.index1} ${id.generation}`));
}

function play(seed: number, steps: number, seen: Record<string, number>): void {
    const random = randomFrom(seed);
    const pick = <T>(values: readonly T[]): T => values[random(values.length)]!;
    const owner = new World();
    const fresh = (): Subject => ({
        world: createTestWorld({ enableSleep: random(2) === 0 }, owner),
        model: { bodies: new Map(), shapes: new Map(), joints: new Map() },
    });
    const subjects = [fresh(), fresh()];
    const saves: { image: PhysicsSnapshot; model: Model; next: bigint[]; moved: number }[] = [];
    const dead: EntityId[][] = [[], [], []];
    const dropShape = (model: Model, slot: number) => {
        dead[1]!.push(model.shapes.get(slot)!.id);
        model.shapes.delete(slot);
    };
    let nextMaterial = 1n << 32n;
    const ops: Record<string, (subject: Subject) => void> = {
        body({ world, model }) {
            const user = {};
            const fixed = random(3) === 0;
            const slot = createTestBody(world, {
                type: fixed ? BodyType.Static : BodyType.Dynamic,
                position: v(random(8), random(8), random(8)),
                isAwake: random(4) > 0,
                userData: user,
            });
            model.bodies.set(slot, { id: makeBodyId(world, slot), user, fixed });
        },
        shape({ world, model }) {
            if (!model.bodies.size) return;
            const body = pick([...model.bodies.keys()]);
            const user = {};
            const def = testShapeDef({ userData: user, density: 1 });
            const material = ++nextMaterial;
            def.baseMaterial.userMaterialId = material;
            const kind = random(6) as ShapeType;
            const geometry =
                kind === ShapeType.Hull
                    ? pick(hulls)
                    : kind === ShapeType.Mesh
                      ? pick(meshes)
                      : kind === ShapeType.HeightField
                        ? pick(fields)
                        : kind === ShapeType.Compound
                          ? pick(compounds)
                          : null;
            const slot =
                kind === ShapeType.Hull
                    ? createHullShape(world, body, def, geometry as never)
                    : kind === ShapeType.Mesh
                      ? createMeshShape(world, body, def, geometry as never, one)
                      : kind === ShapeType.HeightField
                        ? createHeightFieldShape(world, body, def, geometry as never)
                        : kind === ShapeType.Compound
                          ? createCompoundShape(world, body, def, geometry as never)
                          : kind === ShapeType.Capsule
                            ? createCapsuleShape(world, body, def, {
                                  center1: v(0, 0, 0),
                                  center2: v(1, 0, 0),
                                  radius: 0.3,
                              })
                            : createSphereShape(world, body, def, {
                                  center: v(0, 0, 0),
                                  radius: 0.4,
                              });
            if (slot === null) {
                // Height fields and compounds stay on static bodies.
                expect(model.bodies.get(body)!.fixed).toBe(false);
                seen.refused!++;
                return;
            }
            model.shapes.set(slot, {
                id: makeShapeId(world, slot),
                body,
                geometry,
                user,
                material: kind === ShapeType.Compound ? null : material,
            });
        },
        joint({ world, model }) {
            const dynamic = [...model.bodies].filter(([, { fixed }]) => !fixed);
            if (dynamic.length < 2) return;
            const a = pick(dynamic)[0];
            const b = pick(dynamic)[0];
            if (a === b) return;
            const user = {};
            const { joint } = createFilterJoint(world, {
                ...defaultJointDef(),
                bodyIdA: a,
                bodyIdB: b,
                userData: user,
            });
            model.joints.set(joint, { id: makeJointId(world, joint), bodies: [a, b], user });
        },
        "replace geometry"({ world, model }) {
            if (!model.shapes.size) return;
            const [slot, shape] = pick([...model.shapes]);
            const kind = shapeField(world, slot, ShapeField.type);
            if (kind === ShapeType.HeightField || kind === ShapeType.Compound) return;
            const to = random(4);
            shape.geometry = to === 0 ? pick(hulls) : to === 1 ? pick(meshes) : null;
            if (to === 0) setShapeHull(world, slot, shape.geometry as never);
            else if (to === 1) setShapeMesh(world, slot, shape.geometry as never, one);
            else if (to === 2) setShapeSphere(world, slot, { center: v(0, 0, 0), radius: 0.3 });
            else
                setShapeCapsule(world, slot, {
                    center1: v(0, 0, 0),
                    center2: v(0, 1, 0),
                    radius: 0.3,
                });
        },
        "destroy shape"({ world, model }) {
            if (!model.shapes.size) return;
            const slot = pick([...model.shapes.keys()]);
            destroyShape(world, slot, random(2) === 0);
            dropShape(model, slot);
        },
        "destroy joint"({ world, model }) {
            if (!model.joints.size) return;
            const slot = pick([...model.joints.keys()]);
            destroyJointInternal(world, slot, random(2) === 0);
            dead[2]!.push(model.joints.get(slot)!.id);
            model.joints.delete(slot);
        },
        "destroy body"({ world, model }) {
            if (!model.bodies.size) return;
            const slot = pick([...model.bodies.keys()]);
            destroyBody(world, slot);
            dead[0]!.push(model.bodies.get(slot)!.id);
            model.bodies.delete(slot);
            for (const [shape, { body }] of [...model.shapes])
                if (body === slot) dropShape(model, shape);
            for (const [joint, { id, bodies }] of [...model.joints])
                if (bodies.includes(slot)) {
                    dead[2]!.push(id);
                    model.joints.delete(joint);
                }
        },
        step({ world }) {
            stepTestWorld(world, 1 / 60);
        },
        "grow memory"({ world }) {
            kernel(world.ecsState).memory.grow(1);
        },
        save({ world, model }) {
            const image = snapshot(world);
            const kept = copy(model);
            const moved = world.bodyStore.syncCount;
            // The run goes on from the restored image, which must replay what follows it.
            const next = [1, 2].map(() => {
                stepTestWorld(world, 1 / 60);
                return hashWorldState(world);
            });
            restore(world, image);
            saves.push({ image, model: kept, next, moved });
        },
        restore(subject) {
            if (!saves.length) return;
            const { image, model, next, moved } = pick(saves);
            for (let i = 0; i < 2; i++) {
                restore(subject.world, image);
                expect(subject.world.bodyStore.movedRows().eids).toHaveLength(moved);
                if (i === 0)
                    for (const hash of next) {
                        stepTestWorld(subject.world, 1 / 60);
                        expect(hashWorldState(subject.world)).toBe(hash);
                    }
            }
            for (const [i, kind] of (["bodies", "shapes", "joints"] as const).entries())
                for (const { id } of subject.model[kind].values()) dead[i]!.push(id);
            subject.model = copy(model);
        },
        "replace world"(subject) {
            const { world } = subject;
            destroyTestWorld(world);
            expect(() =>
                restore(world, saves[0]?.image ?? { state: {}, bytes: new Uint8Array() }),
            ).toThrow(
                new Error(
                    "physics: cannot restore a snapshot because its target World is not live",
                ),
            );
            Object.assign(subject, fresh());
            expect(subject.world.geometryIdentityValues.size).toBe(0);
        },
    };
    const weighted = Object.keys(ops).flatMap((name) =>
        Array<string>(
            ({ body: 5, shape: 8, step: 2, "replace geometry": 3 } as Record<string, number>)[
                name
            ] ?? (name === "replace world" ? 0 : 1),
        ).fill(name),
    );
    const log: string[] = [];
    try {
        for (let step = 0; step < steps; step++) {
            const name = random(40) === 0 ? "replace world" : pick(weighted);
            const which = random(2);
            log.push(`${name} in ${which}`);
            ops[name]!(subjects[which]!);
            seen[name] = (seen[name] ?? 0) + 1;
            for (const subject of subjects) check(subject, dead);
        }
    } catch (error) {
        console.log(`seed ${seed}, after ${log.join(", ")}`);
        throw error;
    } finally {
        for (const { world } of subjects) destroyTestWorld(world);
        owner.dispose();
    }
}

test("over generated orders, two worlds on one kernel keep each caller's values, ids and shared geometry through growth and restore", () => {
    const seen: Record<string, number> = { refused: 0 };
    for (let seed = 0; seed < 8; seed++) play(seed, 60, seen);
    for (const [path, count] of Object.entries(seen)) expect(count, path).toBeGreaterThan(4);
});
