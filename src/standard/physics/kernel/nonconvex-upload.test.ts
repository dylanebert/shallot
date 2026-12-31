import { expect, test } from "bun:test";
import { expectEveryArgument } from "../arguments.fixture";
import type { Vec3 } from "../common/records";
import { BodyType, defaultSurfaceMaterial, ShapeType, type SurfaceMaterial } from "../common/types";
import { makeBoxHull } from "../shapes/build-hull";
import { createCompound } from "../shapes/compound";
import { createGrid, createHeightField, type HeightFieldData } from "../shapes/heightfield";
import type { HullData } from "../shapes/hull";
import {
    createBoxMesh,
    createGridMesh,
    createMesh,
    type MeshData,
    type MeshNode,
} from "../shapes/mesh";
import { readCompoundChildren } from "../shapes/readgeometry";
import { createCompoundShape, createHeightFieldShape, createMeshShape } from "../shapes/shape";
import { createTestBody, createTestWorld, destroyTestWorld, testShapeDef } from "../testing";
import type { WorldState } from "../world/world";
import { transform } from "./math";
import { S_GEO_REFERENCE, SHAPE_STRIDE } from "./shapecolumns";
import { ShapeField, shapeField } from "./shaperecords";

function image(world: WorldState, shape: number): Uint8Array {
    const store = world.shapeStore;
    store.refreshViews();
    const u = store.materialU;
    const record = store.shapeU[shape * SHAPE_STRIDE + S_GEO_REFERENCE];
    const sizeWord = shapeField(world, shape, ShapeField.type) === ShapeType.Compound ? 2 : 4;
    return new Uint8Array(u.buffer, record, u[record / 4 + sizeWord]);
}
test("mesh and height-field uploads have native headers, packed nodes, byte flags/materials and short heights", () => {
    const world = createTestWorld();
    try {
        const body = createTestBody(world, { type: BodyType.Static });
        const mesh = createGridMesh(4, 4, 1, 0, true);
        const meshShape = createMeshShape(world, body, testShapeDef(), mesh, { x: 1, y: 1, z: 1 })!;
        const field = createGrid(4, 4, { x: 1, y: 1, z: 1 }, false);
        const fieldShape = createHeightFieldShape(world, body, testShapeDef(), field)!;
        const meshBytes = image(world, meshShape);
        const m = new DataView(meshBytes.buffer, meshBytes.byteOffset, meshBytes.byteLength);
        expect(m.getBigUint64(0, true)).toBe(0xaaab9a00f1a8aaf7n);
        expect(m.getUint32(56, true)).toBe(96);
        expect(m.getUint32(64, true) - 96).toBe(mesh.nodes.length * 32);
        for (let i = 0; i < mesh.nodes.length; ++i) {
            const node = mesh.nodes[i];
            expect(m.getUint32(96 + i * 32 + 12, true)).toBe(
                node.leaf
                    ? ((node.triangleCount << 2) | 3) >>> 0
                    : ((node.childOffset << 2) | node.axis) >>> 0,
            );
        }
        expect(
            Array.from(
                new Uint8Array(
                    meshBytes.buffer,
                    meshBytes.byteOffset + m.getUint32(80, true),
                    mesh.triangles.length,
                ),
            ),
        ).toEqual(mesh.materialIndices);
        expect(
            Array.from(
                new Uint8Array(
                    meshBytes.buffer,
                    meshBytes.byteOffset + m.getUint32(88, true),
                    mesh.triangles.length,
                ),
            ),
        ).toEqual(mesh.flags);
        const fieldBytes = image(world, fieldShape);
        const h = new DataView(fieldBytes.buffer, fieldBytes.byteOffset, fieldBytes.byteLength);
        expect(h.getBigUint64(0, true)).toBe(0x8e41e5fb084848f8n);
        expect(h.getUint32(76, true)).toBe(96);
        expect(
            Array.from(
                new Uint16Array(
                    fieldBytes.buffer,
                    fieldBytes.byteOffset + h.getUint32(76, true),
                    field.compressedHeights.length,
                ),
            ),
        ).toEqual(field.compressedHeights);
        expect(
            Array.from(
                new Uint8Array(
                    fieldBytes.buffer,
                    fieldBytes.byteOffset + h.getUint32(80, true),
                    field.materialIndices.length,
                ),
            ),
        ).toEqual(field.materialIndices);
        expect(
            Array.from(
                new Uint8Array(
                    fieldBytes.buffer,
                    fieldBytes.byteOffset + h.getUint32(84, true),
                    field.flags.length,
                ),
            ),
        ).toEqual(field.flags);
    } finally {
        destroyTestWorld(world);
    }
});

test("compound uploads use Box3D header, tree, material and child-blob offsets", () => {
    const world = createTestWorld();
    try {
        const body = createTestBody(world, { type: BodyType.Static });
        const hull = makeBoxHull(0.5, 0.5, 0.5);
        const meshData = createBoxMesh({ x: 0, y: 0, z: 0 }, { x: 0.5, y: 0.5, z: 0.5 }, false);
        const compound = createCompound({
            capsules: [
                {
                    capsule: {
                        center1: { x: -1, y: 0, z: 0 },
                        center2: { x: 1, y: 0, z: 0 },
                        radius: 0.25,
                    },
                    material: defaultSurfaceMaterial(),
                },
            ],
            hulls: [{ hull, transform: transform.identity(), material: defaultSurfaceMaterial() }],
            meshes: [
                {
                    meshData,
                    transform: transform.identity(),
                    scale: { x: 1, y: 1, z: 1 },
                    materials: [defaultSurfaceMaterial()],
                    materialCount: 1,
                },
            ],
            spheres: [
                {
                    sphere: { center: { x: 5, y: 0, z: 0 }, radius: 0.5 },
                    material: defaultSurfaceMaterial(),
                },
            ],
        })!;
        const shape = createCompoundShape(world, body, testShapeDef(), compound)!;
        const bytes = image(world, shape);
        const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        const u = (word: number) => v.getUint32(word * 4, true);
        expect(v.getBigUint64(0, true)).toBe(
            0x9e4b17d3a25c68f1n ^ 0xaaab9a00f1a8aaf7n ^ 0x6b1e39d4a87c25f3n,
        );
        expect(u(2)).toBe(bytes.length);
        expect(u(10)).toBe(96);
        expect(u(11)).toBe(compound.tree.length / 8);
        expect(new Uint32Array(bytes.buffer, bytes.byteOffset + 12, 6)).toEqual(
            compound.tree.slice(0, 6),
        );
        expect(u(9)).toBe(compound.tree[7]);
        expect(u(12)).toBe(96 + (compound.tree.length / 8) * 32);
        expect(u(13)).toBe(compound.materialCount);
        expect(u(14)).toBe(u(12) + compound.materialCount * 40);
        expect(u(16) % 8).toBe(0);
        expect(u(19) % 8).toBe(0);
        const hullData = u(u(16) / 4 + 7);
        expect(
            new DataView(bytes.buffer, bytes.byteOffset + hullData, 8).getBigUint64(0, true),
        ).toBe(0x6b1e39d4a87c25f3n);
        const meshInstance = u(19) / 4;
        const meshBlobOffset = u(meshInstance + 10);
        expect(
            new DataView(bytes.buffer, bytes.byteOffset + meshBlobOffset, 8).getBigUint64(0, true),
        ).toBe(0xaaab9a00f1a8aaf7n);
    } finally {
        destroyTestWorld(world);
    }
});

/** The kernel's image of `create`'s shape, whose references are offsets into it. */
function uploaded(create: (world: WorldState, body: number) => number | null): Uint8Array {
    const world = createTestWorld();
    try {
        return image(world, create(world, createTestBody(world))!).slice();
    } finally {
        destroyTestWorld(world);
    }
}
const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });
const surface = (seed: number): SurfaceMaterial => ({
    friction: 0.125 * seed,
    restitution: 0.25 * seed,
    rollingResistance: 0.5 * seed,
    tangentVelocity: [seed, seed + 1, seed + 2],
    userMaterialId: 0x100000002n * BigInt(seed),
    customColor: 0x10203 * seed,
});

test("each field of a mesh, height field and compound reaches its image, and nothing else does", () => {
    const def = testShapeDef();
    const mesh = createMesh({
        vertices: [v(0, 0, 0), v(1, 0, 0), v(1, 0.5, 1), v(0, 0, 1), v(2, 1, 0)],
        indices: [0, 2, 1, 0, 3, 2, 1, 2, 4],
        materialIndices: [0, 1, 2],
        identifyEdges: true,
    })!;
    const imageOf = (data: MeshData) =>
        uploaded((world, body) => createMeshShape(world, body, def, data, v(1, 1, 1)));
    const { nodes: _, vertices, triangles, materialIndices, flags, ...header } = mesh;
    expectEveryArgument((values: typeof header) => imageOf({ ...mesh, ...values }), [header], {
        other: [
            {
                bounds: { lowerBound: v(-1, -2, -3), upperBound: v(7, 8, 9) },
                surfaceArea: 50,
                treeHeight: 6,
                degenerateCount: 7,
                materialCount: 8,
            },
        ],
    });
    expectEveryArgument((points: Vec3[]) => imageOf({ ...mesh, vertices: points }), [vertices]);
    const node = (seed: number, leaf: boolean): MeshNode => ({
        lowerBound: v(seed, seed + 1, seed + 2),
        upperBound: v(seed + 3, seed + 4, seed + 5),
        leaf,
        axis: seed % 3,
        childOffset: seed + 6,
        triangleCount: seed + 7,
        triangleOffset: seed + 8,
    });
    expectEveryArgument(
        (nodes: MeshNode[]) => imageOf({ ...mesh, nodes }),
        [[node(1, false), node(10, true)]],
        {
            other: [[node(20, true), node(30, false)]],
            // An internal node splits its children, and a leaf holds a run of triangles.
            unread: ["0.0.triangleCount", "0.1.axis", "0.1.childOffset"],
        },
    );
    // Whole numbers, each changed to another the image can hold.
    for (const change of [
        ...triangles.flatMap((_, i) =>
            (["index1", "index2", "index3"] as const).map((key) => ({
                triangles: triangles.with(i, { ...triangles[i]!, [key]: triangles[i]![key] ^ 1 }),
            })),
        ),
        ...materialIndices.map((m, i) => ({ materialIndices: materialIndices.with(i, m + 8) })),
        ...flags.map((flag, i) => ({ flags: flags.with(i, flag ^ 1) })),
    ])
        expect(imageOf({ ...mesh, ...change }), JSON.stringify(change)).not.toEqual(imageOf(mesh));

    const field = createHeightField({
        heights: [0, 1, 2, 3, 2, 1],
        materialIndices: [1, 2],
        scale: v(1, 2, 3),
        countX: 3,
        countZ: 2,
        globalMinimumHeight: -1,
        globalMaximumHeight: 4,
        clockwiseWinding: true,
    });
    const { compressedHeights, materialIndices: cells, flags: edges, ...numbers } = field;
    const fieldOf = (data: HeightFieldData) =>
        uploaded((world, body) => createHeightFieldShape(world, body, def, data));
    // Counts keep their product, so the arrays still fit.
    const { columnCount, rowCount, ...rest } = numbers;
    expectEveryArgument((values: typeof rest) => fieldOf({ ...field, ...values }), [rest]);
    expect(columnCount).not.toBe(rowCount);
    for (const change of [
        ...compressedHeights.map((h, i) => ({
            compressedHeights: compressedHeights.with(i, h ^ 1),
        })),
        ...cells.map((m, i) => ({ materialIndices: cells.with(i, m + 8) })),
        ...edges.map((flag, i) => ({ flags: edges.with(i, flag ^ 1) })),
    ])
        expect(fieldOf({ ...field, ...change }), JSON.stringify(change)).not.toEqual(
            fieldOf(field),
        );

    const hull = makeBoxHull(1, 2, 3);
    const pose = { p: v(1, 2, 3), q: { v: v(0.1, 0.2, 0.3), s: 0.9 } };
    expectEveryArgument(
        (
            capsule: { center1: Vec3; center2: Vec3; radius: number },
            sphere: { center: Vec3; radius: number },
            hullPose: typeof pose,
            meshPose: typeof pose,
            scale: Vec3,
            materials: SurfaceMaterial[],
        ) =>
            uploaded((world, body) =>
                createCompoundShape(
                    world,
                    body,
                    def,
                    createCompound({
                        capsules: [{ capsule, material: materials[0]! }],
                        hulls: [{ hull, transform: hullPose, material: materials[1]! }],
                        meshes: [
                            {
                                meshData: mesh,
                                transform: meshPose,
                                scale,
                                materials: [materials[2]!, materials[0]!],
                                materialCount: 2,
                            },
                        ],
                        spheres: [{ sphere, material: materials[3]! }],
                    })!,
                ),
            ),
        [
            { center1: v(1, 2, 3), center2: v(4, 5, 7), radius: 0.5 },
            { center: v(1, 2, 3), radius: 0.5 },
            pose,
            pose,
            v(1, 2, 3),
            [1, 2, 3, 4].map(surface),
        ],
    );
});

test("compound children with equal bytes share one image, whoever built them", () => {
    const children = (hulls: HullData[], meshes: MeshData[]) => {
        const world = createTestWorld();
        try {
            const material = defaultSurfaceMaterial();
            const at = transform.identity();
            const compound = createCompound({
                hulls: hulls.map((hull) => ({ hull, transform: at, material })),
                meshes: meshes.map((meshData) => ({
                    meshData,
                    transform: at,
                    scale: v(1, 1, 1),
                    materials: [material],
                    materialCount: 1,
                })),
            })!;
            const shape = createCompoundShape(
                world,
                createTestBody(world),
                testShapeDef(),
                compound,
            )!;
            const bytes = image(world, shape);
            const word = (offset: number) =>
                new DataView(bytes.buffer, bytes.byteOffset).getUint32(offset, true);
            return [
                hulls.map((_, i) => word(word(64) + 36 * i + 28)),
                meshes.map((_, i) => word(word(76) + 52 * i + 40)),
                readCompoundChildren(world, shape).map(({ geometry }) => geometry),
            ] as const;
        } finally {
            destroyTestWorld(world);
        }
    };
    const boxes = [makeBoxHull(1, 2, 3), makeBoxHull(1, 2, 3), makeBoxHull(1, 2, 4)];
    const grids = [
        createGridMesh(2, 2, 1, 0, true),
        createGridMesh(2, 2, 1, 0, true),
        createGridMesh(2, 2, 2, 0, true),
    ];
    const [hulls, meshes, geometry] = children(boxes, grids);
    for (const offsets of [hulls, meshes]) {
        expect(offsets[1]).toBe(offsets[0]!);
        expect(offsets[2]).not.toBe(offsets[0]!);
    }
    expect(geometry).toEqual([...boxes, ...grids.map((data) => ({ data, scale: v(1, 1, 1) }))]);
});
