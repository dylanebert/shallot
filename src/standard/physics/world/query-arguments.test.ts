import { afterAll, beforeAll, expect, test } from "bun:test";
import { expectEveryArgument } from "../arguments.fixture";
import type { ShapeProxy } from "../collision/distance";
import type { Transform, Vec3 } from "../common/records";
import { BodyType, defaultSurfaceMaterial, type QueryFilter } from "../common/types";
import { kernel } from "../kernel/kernel";
import { createMesh } from "../shapes/mesh";
import { createMeshShape, createSphereShape } from "../shapes/shape";
import { createTestBody, createTestWorld, destroyTestWorld, testShapeDef } from "../testing";
import { bodyGetTransform, makeBodyId } from "./body";
import {
    bodyCastRay,
    bodyCastShape,
    bodyCollideMover,
    bodyGetClosestPoint,
    bodyOverlapShape,
    worldCastMover,
    worldCastRay,
    worldCastRayClosest,
    worldCastShape,
    worldCollideMover,
    worldOverlapAABB,
    worldOverlapShape,
} from "./query";
import type { WorldState } from "./world";

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const filter: QueryFilter = { categoryBits: 2n, maskBits: 4n };
/** Turns either half of a filter, so nothing the scene holds passes it. */
const otherFilter: QueryFilter = { categoryBits: 1n, maskBits: 1n };

let world: WorldState;
let shape: number;
let mesh: number;
beforeAll(() => {
    world = createTestWorld();
    const def = testShapeDef({
        filter: { categoryBits: 4n, maskBits: 2n, groupIndex: 0 },
        userData: "sphere",
    });
    def.baseMaterial = { ...defaultSurfaceMaterial(), userMaterialId: 0x500000006n };
    const body = createTestBody(world, { position: v(0.1, 0.2, 0.3) });
    shape = createSphereShape(world, body, def, { center: v(0.2, 0.1, 0), radius: 1 })!;
    const floor = createMesh({
        vertices: [v(-4, 0, -4), v(4, 0.5, -4), v(4, 0, 4), v(-4, 0.25, 4)],
        indices: [0, 2, 1, 0, 3, 2],
        materialIndices: [1, 0],
    })!;
    const materials = [7n, 8n].map((userMaterialId) => ({
        ...defaultSurfaceMaterial(),
        userMaterialId,
    }));
    const ground = createTestBody(world, { position: v(20, 0, 0) });
    mesh = createMeshShape(
        world,
        ground,
        { ...def, materials, userData: "mesh" },
        floor,
        v(1, 1, 1),
    )!;
});
afterAll(() => destroyTestWorld(world));

/** A query's callback hits beside what it returns. */
function collected<H, R>(run: (callback: (...hit: H[]) => never) => R): { result: R; hits: H[][] } {
    const hits: H[][] = [];
    const result = run(((...hit: H[]) => {
        hits.push(structuredClone(hit));
        return 1;
    }) as never);
    return { result, hits };
}
const proxy = (points: Vec3[], radius: number): ShapeProxy => ({
    points,
    count: points.length,
    radius,
});
const capsule = { center1: v(0.1, -0.5, 0.2), center2: v(0.2, 0.5, 0.1), radius: 0.4 };

test("each world query reads its whole input and nothing an earlier query left behind", () => {
    const from = v(0.3, 5, 0.2);
    const down = v(0.1, -10, 0.2);
    for (const ray of [
        (at: Vec3, by: Vec3, f: QueryFilter) => worldCastRayClosest(world, at, by, f),
        (at: Vec3, by: Vec3, f: QueryFilter) =>
            collected((hit) => worldCastRay(world, at, by, hit, f)),
    ]) {
        expect(
            JSON.stringify(ray(from, down, filter), (_, x) => (typeof x === "bigint" ? `${x}` : x)),
        ).toContain(String(0x500000006n));
        for (const half of ["categoryBits", "maskBits"] as const)
            expect(ray(from, down, { ...filter, [half]: 1n })).not.toEqual(ray(from, down, filter));
        expectEveryArgument(ray, [from, down, filter], {
            other: [v(0.4, 5.5, 0.3), v(0.2, -11, 0.3), otherFilter],
        });
    }
    expectEveryArgument(
        (at: Vec3, point: Vec3, radius: number, by: Vec3, f: QueryFilter) =>
            collected((hit) => worldCastShape(world, at, proxy([point], radius), by, hit, f)),
        [from, v(0.1, 0.2, 0.3), 0.25, down, filter],
        { other: [v(0.4, 5.5, 0.3), v(0.2, 0.3, 0.4), 0.3, v(0.2, -11, 0.3), otherFilter] },
    );
    expectEveryArgument(
        (at: Vec3, mover: typeof capsule, by: Vec3, f: QueryFilter) =>
            // Each end leads one of these.
            [by, v(by.x, -by.y, by.z)].map((move, i) =>
                worldCastMover(world, i ? v(at.x, -at.y, at.z) : at, mover, move, f),
            ),
        [from, capsule, down, filter],
        {
            other: [
                v(0.4, 5.5, 0.3),
                { center1: v(0.2, -0.6, 0.3), center2: v(0.3, 0.6, 0.2), radius: 0.5 },
                v(0.2, -11, 0.3),
                otherFilter,
            ],
        },
    );
    const beside = v(1.2, 0.3, 0.2);
    expectEveryArgument(
        (at: Vec3, mover: typeof capsule, f: QueryFilter) =>
            collected((hit) => worldCollideMover(world, at, mover, hit, f)),
        [beside, capsule, filter],
        {
            other: [
                v(1.3, 0.4, 0.3),
                { center1: v(0.2, -0.4, 0.3), center2: v(0.3, 0.6, 0.2), radius: 0.5 },
                otherFilter,
            ],
        },
    );
    // Overlaps answer yes or no, so each side of the box alone moves off the sphere.
    const all = { lowerBound: v(-3, -3, -3), upperBound: v(3, 3, 3) };
    expectEveryArgument(
        (box: typeof all, f: QueryFilter) =>
            collected((hit) => worldOverlapAABB(world, box, hit, f)),
        [all, filter],
        { other: [{ lowerBound: v(2.5, 2.5, 2.5), upperBound: v(-2.5, -2.5, -2.5) }, otherFilter] },
    );
    expectEveryArgument(
        (at: Vec3, point: Vec3, radius: number, f: QueryFilter) =>
            collected((hit) => worldOverlapShape(world, at, proxy([point], radius), hit, f)).hits
                .length,
        [v(0.3, 0.3, 0.3), v(1.05, 0, 0), 0.5, filter],
        { other: [v(9, 9, 9), v(9, 9, 9), 0.01, otherFilter] },
    );
});

test("each body query reads its whole input and nothing an earlier query left behind", () => {
    const id = makeBodyId(world, 0);
    const from = v(0.3, 5, 0.2);
    const down = v(0.1, -10, 0.2);
    const at: Transform = { p: v(0.1, 0.2, 0.1), q: { v: v(0.1, 0.2, 0.3), s: 0.9 } };
    const elsewhere: Transform = { p: v(0.2, 0.3, 0.2), q: { v: v(0.2, 0.3, 0.1), s: 0.8 } };
    expectEveryArgument(
        (origin: Vec3, by: Vec3, pose: Transform, f: QueryFilter, maxFraction: number) =>
            bodyCastRay(world, id, origin, by, pose, f, maxFraction),
        [from, down, at, filter, 1],
        { other: [v(0.4, 5.5, 0.3), v(0.2, -11, 0.3), elsewhere, otherFilter, 0.1] },
    );
    expectEveryArgument(
        (
            origin: Vec3,
            point: Vec3,
            radius: number,
            by: Vec3,
            pose: Transform,
            f: QueryFilter,
            maxFraction: number,
        ) => bodyCastShape(world, id, origin, proxy([point], radius), by, pose, f, maxFraction),
        [from, v(0.1, 0.2, 0.3), 0.25, down, at, filter, 1],
        {
            other: [
                v(0.4, 5.5, 0.3),
                v(0.2, 0.3, 0.4),
                0.3,
                v(0.2, -11, 0.3),
                elsewhere,
                otherFilter,
                0.1,
            ],
        },
    );
    const start = { p: v(0, 0, 0), q: { v: v(0, 0, 0), s: 1 } };
    const encroach = (can: boolean) =>
        bodyCastShape(
            world,
            id,
            v(0.2, 1.3, 0),
            proxy([v(0, 0, 0)], 0.25),
            v(0, -3, 0),
            start,
            filter,
            1,
            can,
        );
    expect(encroach(true)).not.toEqual(encroach(false));
    expectEveryArgument(
        (origin: Vec3, point: Vec3, radius: number, pose: Transform, f: QueryFilter) =>
            bodyOverlapShape(world, id, origin, proxy([point], radius), pose, f),
        [v(0.3, 0.3, 0.3), v(1.05, 0, 0), 0.5, { p: v(0, 0, 0), q: start.q }, filter],
        {
            other: [
                v(9, 9, 9),
                v(9, 9, 9),
                0.01,
                { p: v(9, 9, 9), q: { v: v(9, 9, 9), s: 1.5 } },
                otherFilter,
            ],
            // A turned sphere's center barely moves, and an unturned one's not at all.
            unread: ["3.q.s"],
        },
    );
    expectEveryArgument((target: Vec3) => bodyGetClosestPoint(world, id, target), [v(3, 2, 1)]);
    expectEveryArgument(
        (origin: Vec3, mover: typeof capsule, pose: Transform, capacity: number, f: QueryFilter) =>
            bodyCollideMover(world, id, origin, mover, pose, capacity, f),
        [v(1.2, 0.3, 0.2), capsule, at, 4, filter],
        {
            other: [
                v(1.3, 0.4, 0.3),
                { center1: v(0.2, -0.4, 0.3), center2: v(0.3, 0.6, 0.2), radius: 0.5 },
                elsewhere,
                0,
                otherFilter,
            ],
        },
    );
});

test("a mesh hit names its shape, caller, triangle and that triangle's material", () => {
    const cast = (x: number, z: number) =>
        worldCastRayClosest(world, v(x, 5, z), v(0, -10, 0), filter);
    const hits = [cast(22, -1), cast(18, 1)];
    expect(hits.map(({ shape: id, userData, hit }) => [id, userData, hit])).toEqual([
        [mesh, "mesh", true],
        [mesh, "mesh", true],
    ]);
    expect(hits.map(({ triangleIndex }) => triangleIndex).toSorted()).toEqual([0, 1]);
    // Triangle 0 wears material 1 and triangle 1 material 0.
    for (const { triangleIndex, userMaterialId } of hits)
        expect(userMaterialId).toBe([8n, 7n][triangleIndex]!);
    const ground = makeBodyId(world, 1);
    const pose = { p: v(20, 0, 0), q: { v: v(0, 0, 0), s: 1 } };
    for (const { triangleIndex, userMaterialId, point } of hits)
        expect(
            bodyCastRay(world, ground, v(point.x, 5, point.z), v(0, -10, 0), pose, filter),
        ).toMatchObject({
            shape: mesh,
            userData: "mesh",
            triangleIndex,
            userMaterialId,
            hit: true,
        });
    expect(worldCastRayClosest(world, v(0.3, 5, 0.3), v(0, -10, 0), filter)).toMatchObject({
        shape,
        userData: "sphere",
    });
});

test("a query callback may read another world's columns but not query it, and may query its own", () => {
    const sibling = createTestWorld();
    try {
        const body = createTestBody(sibling, { type: BodyType.Dynamic, position: v(5, 6, 7) });
        const box = { lowerBound: v(-3, -3, -3), upperBound: v(3, 3, 3) };
        const k = kernel(undefined);
        const read = { p: v(0, 0, 0), q: { v: v(0, 0, 0), s: 0 } };
        const hits: number[] = [];
        worldOverlapAABB(
            world,
            box,
            (hit) => {
                hits.push(hit);
                const active = k.activeWorld();
                expect(active).toBe(world.worldId);
                sibling.bodyStore.refreshViews();
                expect(k.activeWorld()).toBe(active);
                expect(bodyGetTransform(sibling, body, read).p).toEqual(v(5, 6, 7));
                expect(() => worldOverlapAABB(sibling, box, () => true)).toThrow(
                    new Error("physics: one kernel cannot interleave two worlds' queries"),
                );
                worldOverlapAABB(world, box, (inner) => hits.push(inner) > 0, filter);
                return true;
            },
            filter,
        );
        expect(hits).toEqual([shape, shape]);
        expect(worldOverlapAABB(sibling, box, () => true).leafVisits).toBe(0);
    } finally {
        destroyTestWorld(sibling);
    }
});
