import { expect, test } from "bun:test";
import { expectEveryArgument } from "../arguments.fixture";
import type { Transform, Vec3 } from "../common/records";
import {
    cloneAndTransformHull,
    createCone,
    createCylinder,
    createHull,
    createRock,
    makeBoxHull,
    makeCubeHull,
    makeOffsetBoxHull,
    makeScaledBoxHull,
    makeTransformedBoxHull,
} from "./build-hull";
import {
    createBoxMesh,
    createGrid,
    createGridMesh,
    createHeightField,
    createHollowBoxMesh,
    createMesh,
    createTorusMesh,
    createWave,
    createWaveMesh,
} from "./build-nonconvex";
import { computeCapsuleMass, computeHullMass } from "./mass";
import type { MeshDef } from "./mesh";
import {
    computeCapsuleAABB,
    computeHullAABB,
    computeMeshAABB,
    computeSphereAABB,
    getHeightFieldTriangle,
    getMeshTriangle,
    safeScale,
} from "./read-geometry";

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const pose: Transform = { p: v(1, 2, 3), q: { v: v(0.3, -0.1, 0.2), s: 0.9 } };
const points = [v(0, 0, 0), v(2, 0, 0), v(0, 3, 0), v(0, 0, 4), v(2, 3, 4), v(-1, 2, 5)];

test("each hull builder reads every argument and nothing an earlier build left behind", () => {
    expectEveryArgument(createCylinder, [2, 1, 0.5, 6], { other: [3, 1.5, 0.75, 8] });
    expectEveryArgument(createCone, [2, 1, 0.5, 6], { other: [3, 1.5, 0.75, 8] });
    expectEveryArgument(createRock, [1]);
    expectEveryArgument(makeBoxHull, [1, 2, 3]);
    expectEveryArgument(makeCubeHull, [1]);
    expectEveryArgument(makeOffsetBoxHull, [1, 2, 3, v(4, 5, 6)]);
    expectEveryArgument(makeTransformedBoxHull, [1, 2, 3, pose]);
    expectEveryArgument(makeScaledBoxHull, [v(1, 2, 3), pose, v(2, 3, 4)]);
    expectEveryArgument(createHull, [points, 8], {
        other: [points.map((p, i) => v(p.x + 0.1 * (i + 1), p.y - 0.2, p.z + 0.3)), 4],
    });
    const hull = makeBoxHull(1, 2, 3);
    expectEveryArgument(
        (transform: Transform, scale: Vec3) => cloneAndTransformHull(hull, transform, scale),
        [pose, v(2, 3, 4)],
    );
});

test("each mesh and height-field builder reads every argument and nothing an earlier build left behind", () => {
    expectEveryArgument(createBoxMesh, [v(1, 2, 3), v(4, 5, 6), true]);
    expectEveryArgument(createHollowBoxMesh, [v(1, 2, 3), v(4, 5, 6)]);
    expectEveryArgument(createGridMesh, [3, 4, 0.5, 2, true], { other: [4, 5, 0.75, 3, false] });
    expectEveryArgument(createWaveMesh, [6, 5, 0.5, 0.25, 0.1, 0.2], {
        other: [7, 6, 0.75, 0.5, 0.3, 0.4],
    });
    expectEveryArgument(createTorusMesh, [6, 5, 2, 0.5], { other: [7, 6, 3, 0.75] });
    expectEveryArgument(createGrid, [20, 21, v(1, 2, 3), true], {
        other: [5, 6, v(1.5, 2.5, 3.5), false],
    });
    expectEveryArgument(createWave, [20, 21, v(1, 2, 3), 0.1, 0.2, true], {
        other: [7, 8, v(1.5, 2.5, 3.5), 0.3, 0.4, false],
    });
    expectEveryArgument(
        createHeightField,
        [
            {
                heights: [0, 1, 2, 3, 2, 1],
                materialIndices: [1, 2],
                scale: v(1, 2, 3),
                countX: 3,
                countZ: 2,
                globalMinimumHeight: -1,
                globalMaximumHeight: 4,
                clockwiseWinding: false,
            },
        ],
        {
            other: [
                {
                    heights: [0.5, 1.5, 2.5, 2, 1, 0],
                    materialIndices: [3, 4],
                    scale: v(1.5, 2.5, 3.5),
                    countX: 2,
                    countZ: 3,
                    globalMinimumHeight: -2,
                    globalMaximumHeight: 5,
                    clockwiseWinding: true,
                },
            ],
        },
    );
    // Two quads with a doubled vertex and a third off their plane, so welding and edge flags show.
    const def: MeshDef = {
        vertices: [
            v(0, 0, 0),
            v(1, 0, 0),
            v(1, 0, 1),
            v(0, 0, 1),
            v(1, 0.01, 0),
            v(2, 1, 0),
            v(2, 1, 1),
        ],
        indices: [0, 2, 1, 0, 3, 2, 4, 2, 5, 5, 2, 6],
        materialIndices: [0, 1, 2, 3],
        weldTolerance: 0.1,
        weldVertices: true,
        useMedianSplit: false,
        identifyEdges: true,
        clockwiseWinding: false,
    };
    expectEveryArgument(createMesh, [def], {
        other: [
            {
                vertices: def.vertices.map((p, i) => v(p.x + 0.2, p.y + 0.3 * (i + 1), p.z - 0.2)),
                indices: [1, 3, 2, 1, 4, 3, 5, 3, 6, 6, 3, 1],
                materialIndices: [4, 5, 6, 7],
                weldTolerance: 0,
                weldVertices: false,
                useMedianSplit: true,
                identifyEdges: false,
                clockwiseWinding: true,
            },
        ],
        // Too few triangles for the splits to differ.
        unread: ["0.useMedianSplit"],
    });
    // Most triangles crowd one end, so the median and the surface-area splits part.
    const xs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 50, 100];
    const strip = (useMedianSplit: boolean) =>
        createMesh({
            vertices: xs.flatMap((x) => [v(x, 0, 0), v(x, 0, 1)]),
            indices: xs.slice(1).flatMap((_, i) => [2 * i, 2 * i + 1, 2 * i + 2]),
            useMedianSplit,
        })!;
    expect(strip(true).nodes).not.toEqual(strip(false).nodes);
});

test("mass and geometry reads take every argument and nothing an earlier read left behind", () => {
    expectEveryArgument(computeCapsuleMass, [
        { center1: v(1, 2, 3), center2: v(2, 4, 6), radius: 0.5 },
        2,
    ]);
    const hull = makeBoxHull(1, 2, 3);
    expectEveryArgument(
        (
            volume: number,
            center: Vec3,
            centralInertia: typeof hull.centralInertia,
            density: number,
        ) => computeHullMass({ ...hull, volume, center, centralInertia }, density),
        [2, v(1, 2, 3), { cx: v(1, 2, 3), cy: v(4, 5, 6), cz: v(7, 8, 9) }, 3],
    );
    expectEveryArgument(computeSphereAABB, [{ center: v(1, 2, 3), radius: 0.5 }, pose]);
    expectEveryArgument(computeCapsuleAABB, [
        { center1: v(-1, 2, 3), center2: v(2, -4, -6), radius: 0.5 },
        pose,
    ]);
    const box = { lowerBound: v(-1, -2, -3), upperBound: v(4, 5, 6) };
    expectEveryArgument(
        (aabb: typeof box, at: Transform) => computeHullAABB({ ...hull, aabb }, at),
        [box, pose],
    );
    const mesh = createBoxMesh(v(1, 2, 3), v(4, 5, 6), true);
    expectEveryArgument(
        (bounds: typeof box, at: Transform, scale: Vec3) =>
            computeMeshAABB({ ...mesh, bounds }, at, scale),
        [box, pose, v(1, 2, 3)],
    );
    expectEveryArgument(safeScale, [v(1, 2, 3)]);
    expectEveryArgument(
        (
            vertices: Vec3[],
            triangle: { index1: number; index2: number; index3: number },
            flags: number,
            scale: Vec3,
        ) =>
            getMeshTriangle(
                { data: { ...mesh, vertices, triangles: [triangle], flags: [flags] }, scale },
                0,
            ),
        [
            [v(1, 2, 3), v(4, 5, 6), v(7, 8, 10)],
            { index1: 0, index2: 1, index3: 2 },
            0x11,
            v(1, 2, 3),
        ],
        {
            other: [
                [v(1.5, 2.5, 3.5), v(4.5, 5.5, 6.5), v(7.5, 8.5, 9.5)],
                { index1: 1, index2: 2, index3: 0 },
                0x22,
                v(1.5, 2.5, 3.5),
            ],
        },
    );
    const field = createWave(4, 5, v(1, 2, 3), 0.1, 0.2, false);
    const read = {
        columnCount: field.columnCount,
        minHeight: field.minHeight,
        heightScale: field.heightScale,
        scale: field.scale,
        clockwise: false,
        flags: [0x11, 0x22, 0x44, 0x77],
    };
    expectEveryArgument(
        (fields: typeof read, index: number) =>
            getHeightFieldTriangle({ ...field, ...fields }, index),
        [read, 2],
        {
            other: [
                {
                    columnCount: field.columnCount - 1,
                    minHeight: field.minHeight - 1,
                    heightScale: field.heightScale * 2,
                    scale: v(1.5, 2.5, 3.5),
                    clockwise: true,
                    flags: [1, 2, 4, 7],
                },
                3,
            ],
            unread: ["0.flags.0", "0.flags.1", "0.flags.3"],
        },
    );
});
