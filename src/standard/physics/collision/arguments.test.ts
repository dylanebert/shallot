import { afterAll, expect, test } from "bun:test";
import { World } from "../../../engine";
import { expectEveryArgument } from "../arguments.fixture";
import type { Transform, Vec3 } from "../common/records";
import { kernel } from "../kernel/kernel";
import { makeBoxHull } from "../shapes/build-hull";
import type { ShapeProxy } from "./distance";
import {
    collideCapsuleAndSphere,
    collideCapsules,
    collideHullAndCapsule,
    collideHullAndSphere,
    collideHulls,
    collideSpheres,
    collideTriangleAndCapsule,
    collideTriangleAndHull,
    collideTriangleAndSphere,
    type LocalManifold,
    type SATCache,
} from "./manifold";
import { clipVector, solvePlanes } from "./mover";
import {
    getSweepTransform,
    type SimplexCache,
    type Sweep,
    shapeCast,
    shapeDistance,
    timeOfImpact,
} from "./queries";

const world = new World();
afterAll(() => world.dispose());

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const turn = { v: v(0.1, 0.2, 0.05), s: 0.97 };
const empty = (): SimplexCache => ({
    metric: 0,
    count: 0,
    indexA: [0, 0, 0, 0],
    indexB: [0, 0, 0, 0],
});
const noFeature = (): SATCache => ({ separation: 0, type: 0, indexA: 0, indexB: 0, hit: 0 });
/** The part of a borrowed manifold a call defines. */
const read = (m: LocalManifold) => ({ ...m, points: m.points.slice(0, m.pointCount) });

test("each standalone collide call reads its whole input and nothing an earlier call left behind", () => {
    const pose: Transform = { p: v(0.6, 0.5, 0.4), q: turn };
    const sphereA = { center: v(0.1, 0.2, 0.3), radius: 1 };
    const sphereB = { center: v(0.2, 0.1, 0.05), radius: 0.75 };
    const capsuleA = { center1: v(-1, 0.1, 0.2), center2: v(1, 0.3, 0.1), radius: 0.5 };
    const capsuleB = { center1: v(-0.5, -0.9, 0.1), center2: v(0.4, 0.8, 0.2), radius: 0.4 };
    expectEveryArgument(
        (a: typeof sphereA, b: typeof sphereB, at: Transform) =>
            read(collideSpheres(world, a, b, at)),
        [sphereA, sphereB, pose],
    );
    expectEveryArgument(
        (a: typeof capsuleA, b: typeof sphereB, at: Transform) =>
            read(collideCapsuleAndSphere(world, a, b, at)),
        [capsuleA, sphereB, pose],
    );
    expectEveryArgument(
        (a: typeof capsuleA, b: typeof capsuleB, at: Transform) =>
            read(collideCapsules(world, a, b, at)),
        [capsuleA, capsuleB, pose],
    );
    const boxOf = (half: Vec3) => makeBoxHull(half.x, half.y, half.z);
    const above: Transform = { p: v(0.1, 1.6, 0.2), q: turn };
    expectEveryArgument(
        (a: Vec3, b: typeof sphereB, at: Transform) =>
            read(collideHullAndSphere(world, boxOf(a), b, at, empty())),
        [v(1, 1.1, 1.2), sphereB, above],
    );
    expectEveryArgument(
        (a: Vec3, b: typeof capsuleB, at: Transform) =>
            read(collideHullAndCapsule(world, boxOf(a), b, at, empty())),
        [v(1, 1.1, 1.2), capsuleB, above],
        // The capsule touches the top face alone, well inside its edges.
        { unread: ["0.x", "0.z"] },
    );
    expectEveryArgument(
        (a: Vec3, b: Vec3, at: Transform) =>
            read(collideHulls(world, boxOf(a), boxOf(b), at, noFeature())),
        [v(1, 1.1, 1.2), v(0.5, 0.6, 0.7), above],
        // B rests on the top face alone, well inside its edges.
        { unread: ["0.x", "0.z"] },
    );
    type Corners = [Vec3, Vec3, Vec3];
    const corners: Corners = [v(-2, -0.4, -2.1), v(-2.2, -0.5, 2), v(2.3, -0.3, 0.1)];
    expectEveryArgument(
        (t: Corners, b: typeof sphereB) => read(collideTriangleAndSphere(world, t, b)),
        [corners, sphereB],
    );
    expectEveryArgument(
        (t: Corners, b: typeof capsuleB) => read(collideTriangleAndCapsule(world, t, b, empty())),
        [corners, capsuleB],
    );
    expectEveryArgument(
        (t: Corners, flags: number, half: Vec3) =>
            read(collideTriangleAndHull(world, t, flags, boxOf(half), noFeature())),
        [corners, 0, v(0.5, 0.6, 0.7)],
        {
            other: [
                corners.map((p, i) => v(p.x + 0.1, p.y + 0.02 * (i + 1), p.z - 0.1)) as Corners,
                0x77,
                v(0.6, 0.7, 0.8),
            ],
            // Box3D takes the triangle's edge flags and does not read them.
            unread: ["1"],
        },
    );
});

/** A cloud without its count, which changing alone would refuse or shorten. */
type Cloud = { points: Vec3[]; radius: number };
const proxy = ({ points, radius }: Cloud): ShapeProxy => ({ points, count: points.length, radius });
const triangle: Cloud = {
    points: [v(-1, 0.1, -1), v(1.2, 0, -0.9), v(0.1, 0.2, 1.1)],
    radius: 0.1,
};
const segment: Cloud = { points: [v(0.2, 0.3, 0.1), v(0.1, 1.5, 0.2)], radius: 0.2 };

test("each standalone distance query reads its whole input and nothing an earlier query left behind", () => {
    const at: Transform = { p: v(0.1, 1.2, 0.05), q: turn };
    // Only the points a query lands on change its answer, so each corner takes its turn as the nearest.
    for (const [x, z] of [
        [-3, -3],
        [3, -3],
        [0.1, 4],
    ] as const) {
        const pose = { ...at, p: v(x, 1.2, z) };
        const nearest = triangle.points.findIndex((p) => p.x * x + p.z * z > 1);
        expectEveryArgument(
            (corner: Vec3, radius: number, b: Vec3, transform: Transform, useRadii: boolean) => {
                const points = triangle.points.with(nearest, corner);
                const input = {
                    proxyA: proxy({ points, radius }),
                    proxyB: proxy({ points: [b], radius: 0.2 }),
                    transform,
                    useRadii,
                };
                const { simplexes, simplexCount, ...distance } = shapeDistance(
                    world,
                    input,
                    empty(),
                    8,
                );
                return [distance, simplexes.slice(0, simplexCount)];
            },
            [triangle.points[nearest]!, 0.1, v(0.1, 0.2, 0.3), pose, true],
        );
    }
    expectEveryArgument(
        (
            radiusA: number,
            radiusB: number,
            transform: Transform,
            translationB: Vec3,
            canEncroach: boolean,
        ) =>
            shapeCast(world, {
                proxyA: proxy({ ...triangle, radius: radiusA }),
                proxyB: proxy({ ...segment, radius: radiusB }),
                transform,
                translationB,
                maxFraction: 1,
                canEncroach,
            }),
        [0.1, 0.2, at, v(0.1, -3, 0.2), true],
        // Only shapes that start inside each other's radii may encroach.
        { unread: ["4"] },
    );
    const inside = (canEncroach: boolean) =>
        shapeCast(world, {
            proxyA: proxy(triangle),
            proxyB: proxy({ points: [v(0, 0, 0), v(0, 1, 0)], radius: 0.2 }),
            transform: { p: v(0, 0.3, 0), q: { v: v(0, 0, 0), s: 1 } },
            translationB: v(0, -3, 0),
            maxFraction: 1,
            canEncroach,
        }).fraction;
    expect([inside(true) > 0, inside(false), inside(true) > 0]).toEqual([true, 0, true]);
    // A cast that ends before it hits reports the fraction it was given.
    const short = (maxFraction: number) =>
        shapeCast(world, {
            proxyA: proxy(triangle),
            proxyB: proxy(segment),
            transform: { ...at, p: v(0, 5, 0) },
            translationB: v(0, -10, 0),
            maxFraction,
            canEncroach: false,
        }).hit;
    expect([short(1), short(0.1), short(1)]).toEqual([true, false, true]);
});

test("a time of impact reads both sweeps and its fraction", () => {
    const sweepA: Sweep = {
        localCenter: v(0.1, 0.2, 0.3),
        c1: v(0, 0.1, 0.2),
        c2: v(0.2, 0.3, 0.1),
        q1: { v: v(0, 0, 0.1), s: 0.995 },
        q2: { v: v(0.1, 0.05, 0.2), s: 0.97 },
    };
    const sweepB: Sweep = {
        localCenter: v(0.05, 0.1, 0.15),
        c1: v(0.1, 4, 0.2),
        c2: v(0.2, -2, 0.1),
        q1: { v: v(0.1, 0, 0), s: 0.995 },
        q2: { v: v(0.2, 0.1, 0.05), s: 0.97 },
    };
    const impact = (a: Sweep, b: Sweep, maxFraction: number, radii: [number, number]) =>
        timeOfImpact(world, {
            proxyA: proxy({ ...triangle, radius: radii[0] }),
            proxyB: proxy({ ...segment, radius: radii[1] }),
            sweepA: a,
            sweepB: b,
            maxFraction,
        });
    expectEveryArgument(impact, [sweepA, sweepB, 1, [0.1, 0.2]], {
        other: [
            {
                localCenter: v(0.2, 0.3, 0.4),
                c1: v(0.1, 0.2, 0.3),
                c2: v(0.3, 0.4, 0.2),
                q1: { v: v(0.05, 0.05, 0.2), s: 0.9 },
                q2: { v: v(0.2, 0.1, 0.3), s: 0.9 },
            },
            {
                localCenter: v(0.1, 0.2, 0.25),
                c1: v(0.2, 4.2, 0.3),
                c2: v(0.3, -1.8, 0.2),
                q1: { v: v(0.2, 0.05, 0.05), s: 0.9 },
                q2: { v: v(0.3, 0.2, 0.1), s: 0.9 },
            },
            0.1,
            [0.15, 0.25],
        ],
    });
    expectEveryArgument(
        (sweep: Sweep, fraction: number) => getSweepTransform(world, sweep, fraction),
        [sweepA, 0.25],
    );
});

test("a refused distance query names what is wrong", () => {
    const input = {
        proxyA: proxy(triangle),
        proxyB: proxy(segment),
        transform: { p: v(0, 5, 0), q: turn },
        useRadii: true,
    };
    const warm = (change: Partial<SimplexCache>): SimplexCache => ({ ...empty(), ...change });
    // Three points in A, two in B.
    for (const [indexA, indexB] of [
        [
            [3, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        [
            [-1, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        [
            [0.5, 0, 0, 0],
            [0, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0],
            [2, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0],
            [-1, 0, 0, 0],
        ],
        [
            [0, 0, 0, 0],
            [0.5, 0, 0, 0],
        ],
    ])
        expect(() => shapeDistance(world, input, warm({ count: 1, indexA, indexB }))).toThrow(
            new RangeError("Invalid simplex cache index"),
        );
    for (const change of [
        { count: 5 },
        { count: -1 },
        { count: 0.5 },
        { indexA: [0] },
        { indexB: [0] },
    ])
        expect(() => shapeDistance(world, input, warm(change))).toThrow(
            new RangeError("Invalid simplex cache"),
        );
    for (const capacity of [-1, 33, 0.5])
        expect(() => shapeDistance(world, input, empty(), capacity)).toThrow(
            new RangeError("Invalid simplex capacity"),
        );
    for (const count of [0, 4, 1.5, 129])
        expect(() =>
            shapeDistance(world, { ...input, proxyA: { ...input.proxyA, count } }, empty()),
        ).toThrow(new RangeError("Collision proxies require 1–128 points"));
    for (const radius of [-1, Number.NaN])
        expect(() =>
            shapeDistance(world, { ...input, proxyB: { ...input.proxyB, radius } }, empty()),
        ).toThrow(new RangeError("Invalid proxy radius"));
    const deep = { ...input, transform: { p: v(0, 0, 0), q: turn } };
    const many = Array.from({ length: 129 }, () => v(0, 0, 0));
    expect(() =>
        shapeDistance(world, { ...deep, proxyA: proxy({ points: many, radius: 0 }) }, empty()),
    ).toThrow(new RangeError("Collision proxies require 1–128 points"));
});

test("a refused collide call names what is wrong", () => {
    const hull = makeBoxHull(1, 1, 1);
    const sphere = { center: v(0, 0, 0), radius: 1 };
    const capsule = { center1: v(0, 0, 0), center2: v(1, 0, 0), radius: 1 };
    const pose = { p: v(0, 2, 0), q: turn };
    for (const capacity of [0, 65, 1.5])
        expect(() => collideSpheres(world, sphere, sphere, pose, capacity)).toThrow(
            new RangeError("Manifold capacity must be 1–64"),
        );
    for (const change of [
        { count: 5 },
        { count: -1 },
        { count: 0.5 },
        { indexA: [0] },
        { indexB: [0] },
    ])
        expect(() =>
            collideHullAndSphere(world, hull, sphere, pose, { ...empty(), ...change }),
        ).toThrow(new RangeError("Invalid simplex cache"));
    // Eight points in the hull, two in the capsule.
    for (const [a, b] of [
        [8, 0],
        [-1, 0],
        [0.5, 0],
        [0, 2],
        [0, -1],
        [0, 0.5],
    ] as const)
        expect(() =>
            collideHullAndCapsule(world, hull, capsule, pose, {
                metric: 0,
                count: 1,
                indexA: [a, 0, 0, 0],
                indexB: [b, 0, 0, 0],
            }),
        ).toThrow(new RangeError("Invalid simplex cache index"));
    // A box has 6 faces and 24 half-edges; types 2 and 6 name a face of A, 3 and 7 one of B.
    for (const [type, indexA, indexB] of [
        [9, 0, 0],
        [-1, 0, 0],
        [0.5, 0, 0],
        [2, 6, 0],
        [6, 6, 0],
        [3, 0, 6],
        [7, 0, 6],
        [4, 24, 0],
        [4, 0, 24],
        [4, -1, 0],
        [4, 0, -1],
        [4, 0.5, 0],
        [4, 0, 0.5],
    ] as const)
        expect(() =>
            collideHulls(world, hull, hull, pose, { separation: 0, type, indexA, indexB, hit: 0 }),
        ).toThrow(new RangeError("Invalid SAT cache"));
    for (const [type, indexA, indexB] of [
        [4, 3, 0],
        [3, 0, 6],
        [7, 0, 6],
        [4, 0, 24],
    ] as const)
        expect(() =>
            collideTriangleAndHull(world, [v(0, 0, 0), v(1, 0, 0), v(0, 0, 1)], 0, hull, {
                separation: 0,
                type,
                indexA,
                indexB,
                hit: 0,
            }),
        ).toThrow(new RangeError("Invalid SAT cache"));
});

test("the mover solver reads every plane and nothing an earlier solve left behind", () => {
    const plane = (normal: Vec3, offset: number, pushLimit: number, push: number) => ({
        plane: { normal, offset },
        pushLimit,
        push,
        clipVelocity: true,
    });
    const solve = (delta: Vec3, all: ReturnType<typeof plane>[]) => [
        structuredClone(solvePlanes(delta, all, all.length)),
        all.map(({ push }) => push),
    ];
    // The solve starts each push over, and only clipVector reads which planes clip.
    const unread = (name: string) =>
        [0, 1].flatMap((i) => [name, "push", "clipVelocity"].map((leaf) => `1.${i}.${leaf}`));
    const stiff = [plane(v(0, 1, 0), 0.4, 10, 0.1), plane(v(0.8, 0.6, 0), 0.2, 11, 0.05)];
    expectEveryArgument(solve, [v(-0.5, -1, 0.25), stiff], { unread: unread("pushLimit") });
    // With no plane to upload, the answer still comes from memory that has since moved.
    kernel(undefined).memory.grow(1);
    expect(solvePlanes(v(1, 2, 3), [], 0).delta).toEqual(v(1, 2, 3));
    // Soft planes stop at their limits, wherever they lie.
    const planes = [plane(v(0, 1, 0), 0.4, 0.3, 0.1), plane(v(0.8, 0.6, 0), 0.2, 0.25, 0.05)];
    expectEveryArgument(solve, [v(-0.5, -1, 0.25), planes], { unread: unread("plane.offset") });
    expectEveryArgument(
        (vector: Vec3, all: typeof planes) => clipVector(vector, all, all.length),
        [v(-0.5, -1, 0.25), [plane(v(0, 0.8, 0.6), 1, 1, 0.1), plane(v(0.8, 0.6, 0), 1, 1, 0.05)]],
        {
            other: [
                v(-0.6, -1.5, 0.5),
                [
                    { ...plane(v(0.1, 0.9, 0.2), 1, 1, 0), clipVelocity: false },
                    { ...plane(v(0.9, 0.5, 0.1), 1, 1, 0), clipVelocity: false },
                ],
            ],
            unread: ["1.0.plane.offset", "1.0.pushLimit", "1.1.plane.offset", "1.1.pushLimit"],
        },
    );
});
