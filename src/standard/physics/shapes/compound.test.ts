import { expect, test } from "bun:test";
import type { ShapeProxy } from "../collision/distance";
import { kernelCast, kernelMover, kernelOverlap, kernelRay } from "../collision/shape_query_gold";
import type { Quat, Transform, Vec3 } from "../common/records";
import { bounds, quaternion, transform, vector } from "../kernel/math";

const f32 = Math.fround;
const PI = Math.fround(Math.PI);

import { BodyType, defaultSurfaceMaterial, ShapeType, type SurfaceMaterial } from "../common/types";
import { assertQueryWorld, kernel, rethrowQueryError, setQueryCallback } from "../kernel/kernel";
import { ShapeField, shapeField } from "../kernel/shaperecords";
import { createTestBody, createTestWorld, destroyTestWorld, testShapeDef } from "../testing";
import { makeBoxHull } from "./build-hull";
import {
    type CompoundData,
    type CompoundDef,
    createCompound,
    getCompoundChild,
    getCompoundMaterials,
} from "./compound";
import { type Capsule, computeCapsuleAABB, computeSphereAABB, type Sphere } from "./geometry";
import gold from "./geometry.gold.json";
import { computeHullAABB, type HullData } from "./hull";
import { computeMeshAABB, createBoxMesh, type MeshData } from "./mesh";
import {
    computeShapeAABB,
    createCompoundShape,
    destroyShape,
    getShapeGeometryReference,
    shapeIsValid,
} from "./shape";

const dv = new DataView(new ArrayBuffer(4));
function fromBits(hex: string): number {
    dv.setUint32(0, Number.parseInt(hex, 16));
    return dv.getFloat32(0);
}
function bits(f: number): string {
    dv.setFloat32(0, f);
    return dv.getUint32(0).toString(16).padStart(8, "0");
}
function bitEqual(got: number, want: string, label: string) {
    const w = fromBits(want);
    if (!Object.is(got, w)) {
        throw new Error(`${label}: got 0x${bits(got)} (${got}), want ${want} (${w})`);
    }
}
function vecEqual(got: Vec3, want: string[], label: string) {
    bitEqual(got.x, want[0], `${label}.x`);
    bitEqual(got.y, want[1], `${label}.y`);
    bitEqual(got.z, want[2], `${label}.z`);
}
function quatEqual(got: Quat, want: string[], label: string) {
    bitEqual(got.v.x, want[0], `${label}.x`);
    bitEqual(got.v.y, want[1], `${label}.y`);
    bitEqual(got.v.z, want[2], `${label}.z`);
    bitEqual(got.s, want[3], `${label}.w`);
}

/** Run one folded case, naming the vector in whatever it throws so a red says which one failed. */
function nativeCase(name: string, body: () => void): void {
    try {
        body();
    } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        throw new Error(`compound vector "${name}": ${message}`);
    }
}

const v = (x: number, y: number, z: number): Vec3 => ({ x, y, z });

type MaterialGold = {
    friction: string;
    restitution: string;
    rollingResistance: string;
    tangentVelocity: string[];
    userMaterialId: string;
    customColor: number;
};
type NodeGold = {
    index: number;
    leaf: boolean;
    height: number;
    flags: number;
    aabb: { lowerBound: string[]; upperBound: string[] };
    userData?: string;
    child1?: number;
    child2?: number;
};
type ChildGold = {
    type: number;
    transform: { p: string[]; q: string[] };
    materialIndices: number[];
};
type CompoundGold = {
    name: string;
    capsuleCount: number;
    hullCount: number;
    meshCount: number;
    sphereCount: number;
    materialCount: number;
    sharedHullCount: number;
    sharedMeshCount: number;
    materials: MaterialGold[];
    tree: { root: number; nodeCount: number; nodeCapacity: number; nodes: NodeGold[] };
    children: ChildGold[];
};

const cGold = (name: string) =>
    gold.compounds.find((c) => c.name === name) as unknown as CompoundGold;

/** The distinct hulls and meshes a compound's kernel image stores, from its header. */
function shared(c: CompoundData): { hulls: number; meshes: number } {
    const world = createTestWorld();
    try {
        const body = createTestBody(world, { type: BodyType.Static });
        const shape = createCompoundShape(world, body, testShapeDef(), c)!;
        const words = world.shapeStore.materialU;
        const image = getShapeGeometryReference(world, shape) >>> 2;
        return { hulls: words[image + 18]!, meshes: words[image + 21]! };
    } finally {
        destroyTestWorld(world);
    }
}

function assertCompound(c: CompoundData, g: CompoundGold) {
    expect(c.capsules.length).toBe(g.capsuleCount);
    expect(c.hulls.length).toBe(g.hullCount);
    expect(c.meshes.length).toBe(g.meshCount);
    expect(c.spheres.length).toBe(g.sphereCount);
    expect(c.materialCount).toBe(g.materialCount);
    expect(shared(c)).toEqual({ hulls: g.sharedHullCount, meshes: g.sharedMeshCount });

    // Materials, bit for bit + user id + color.
    const materials = getCompoundMaterials(c);
    expect(materials.length).toBe(g.materials.length);
    for (let i = 0; i < g.materials.length; ++i) {
        const gm = g.materials[i];
        const m = materials[i];
        bitEqual(m.friction, gm.friction, `${g.name} mat[${i}].friction`);
        bitEqual(m.restitution, gm.restitution, `${g.name} mat[${i}].restitution`);
        bitEqual(
            m.rollingResistance,
            gm.rollingResistance,
            `${g.name} mat[${i}].rollingResistance`,
        );
        vecEqual(
            { x: m.tangentVelocity[0], y: m.tangentVelocity[1], z: m.tangentVelocity[2] },
            gm.tangentVelocity,
            `${g.name} mat[${i}].tangentVelocity`,
        );
        expect(m.userMaterialId).toBe(BigInt(gm.userMaterialId));
        expect(m.customColor).toBe(gm.customColor);
    }

    // Inner tree: root + every allocated node, addressed by index (the build order the sim depends on).
    const floats = new Float32Array(c.tree.buffer);
    expect(g.tree.root).toBe(0);
    expect(c.tree.length).toBe(8 * g.tree.nodeCount);
    // Siblings are allocated in pairs after the root, so slot 1 stays empty.
    if (g.tree.nodeCount > 1)
        expect([...floats.subarray(8, 14), c.tree[14], c.tree[15]]).toEqual([
            Infinity,
            Infinity,
            Infinity,
            -Infinity,
            -Infinity,
            -Infinity,
            0xbfffffff,
            0,
        ]);
    for (const gn of g.tree.nodes) {
        const o = 8 * gn.index;
        const label = `${g.name} node[${gn.index}]`;
        vecEqual(
            { x: floats[o], y: floats[o + 1], z: floats[o + 2] },
            gn.aabb.lowerBound,
            `${label}.lo`,
        );
        vecEqual(
            { x: floats[o + 3], y: floats[o + 4], z: floats[o + 5] },
            gn.aabb.upperBound,
            `${label}.hi`,
        );
        const child = Number(gn.userData);
        expect([c.tree[o + 6], c.tree[o + 7]], label).toEqual(
            gn.leaf ? [(0x80000000 | child) >>> 0, child] : [gn.child1!, gn.height],
        );
        if (!gn.leaf) expect(gn.child2).toBe(gn.child1! + 1);
    }

    // Children resolved via getCompoundChild (the narrow-phase accessor): type, transform, indices.
    expect(g.children.length).toBe(g.capsuleCount + g.hullCount + g.meshCount + g.sphereCount);
    for (let i = 0; i < g.children.length; ++i) {
        const gc = g.children[i];
        const child = getCompoundChild(c, i);
        expect(child.type).toBe(gc.type as ShapeType);
        vecEqual(child.transform.p, gc.transform.p, `${g.name} child[${i}].p`);
        quatEqual(child.transform.q, gc.transform.q, `${g.name} child[${i}].q`);
        const materialCount =
            child.type === ShapeType.Mesh
                ? c.meshes[i - c.capsules.length - c.hulls.length].meshData.materialCount
                : 1;
        expect(child.materialIndices.length).toBe(materialCount);
        // The recorded values include the former fixed-width accessor's unused zero slots.
        expect(child.materialIndices).toEqual(gc.materialIndices.slice(0, materialCount));
    }
}

// Mirrors the mixed scene in fixtures/geometry_gold.c: one of every child type, one shared material.
function buildMixed(): CompoundData {
    const mat = defaultSurfaceMaterial();
    const box = makeBoxHull(0.5, 0.5, 0.5);
    const md = createBoxMesh(vector.zero(), v(0.5, 0.5, 0.5), false);
    const def: CompoundDef = {
        capsules: [
            { capsule: { center1: v(-1, 0, 0), center2: v(1, 0, 0), radius: 0.25 }, material: mat },
        ],
        hulls: [{ hull: box, transform: transform.identity(), material: mat }],
        meshes: [
            {
                meshData: md,
                transform: transform.identity(),
                scale: v(1, 1, 1),
                materials: [mat],
                materialCount: 1,
            },
        ],
        spheres: [
            { sphere: { center: v(5, 0, 0), radius: 0.5 }, material: mat },
            { sphere: { center: v(-5, 0, 0), radius: 0.5 }, material: mat },
        ],
    };
    return createCompound(def) as CompoundData;
}

function makeMat(friction: number, userId: bigint): SurfaceMaterial {
    // The C stores material floats as f32 (b3SurfaceMaterial is float); fround to match `0.6f` etc.
    const m = defaultSurfaceMaterial();
    m.friction = f32(friction);
    m.userMaterialId = userId;
    return m;
}

// Mirrors the materials scene: 3 capsules, distinct materials in first-seen order.
function buildMaterials(): CompoundData {
    const def: CompoundDef = {
        capsules: [0, 1, 2].map((i) => ({
            capsule: { center1: v(i, 0, 0), center2: v(i + 1, 0, 0), radius: 0.25 },
            material: makeMat(f32(f32(0.1) * f32(i + 1)), BigInt(i + 1)),
        })),
    };
    return createCompound(def) as CompoundData;
}

// Mirrors the transforms scene: the same box hull at two instance transforms (one rotated), sharing one
// material, plus a sphere with a second material.
function exerciseCompoundShape(compound: CompoundData): void {
    const world = createTestWorld();
    const body = createTestBody(world, { type: BodyType.Static });
    const shape = createCompoundShape(world, body, testShapeDef(), compound)!;
    const id = {
        index1: shape + 1,
        world0: world.worldId,
        generation: shapeField(world, shape, ShapeField.generation),
    };
    expect(shapeIsValid(world, id), "compound shape is kernel-live").toBe(true);
    destroyShape(world, shape, false);
    expect(shapeIsValid(world, id), "destroyed compound id is stale").toBe(false);
    destroyTestWorld(world);
}

function buildTransforms(): CompoundData {
    const box = makeBoxHull(0.5, 0.5, 0.5);
    // f32-round the axis/angle literals to match the C `0.3f`/`0.6f` before normalize/fromAxisAngle.
    const q = quaternion.fromAxisAngle(vector.normalize(v(f32(0.3), f32(0.7), f32(0.2))), f32(0.6));
    const matA = makeMat(0.6, 10n);
    const matB = makeMat(0.3, 20n);
    const idTransform: Transform = { p: v(1, 0.5, -0.5), q: quaternion.identity() };
    const rotTransform: Transform = { p: v(-1, 0, 2), q };
    const def: CompoundDef = {
        hulls: [
            { hull: box, transform: idTransform, material: matA },
            { hull: box, transform: rotTransform, material: matA },
        ],
        spheres: [{ sphere: { center: v(0, 3, 0), radius: 0.75 }, material: matB }],
    };
    return createCompound(def) as CompoundData;
}

test("a compound's materials, inner tree nodes and resolved child transforms equal the pinned Box3D compound gold bit for bit", () => {
    const scenes: [string, () => CompoundData][] = [
        ["mixed — all child types, shared material, inner tree", buildMixed],
        ["materials — distinct materials, first-seen index order", buildMaterials],
        ["transforms — shared hull at two transforms + sphere, two materials", buildTransforms],
    ];
    for (const [name, build] of scenes) {
        const goldName = name.split(" ")[0];
        nativeCase(name, () => {
            const authored = build();
            if (name.startsWith("mixed")) exerciseCompoundShape(authored);
            assertCompound(authored, cGold(goldName));
        });
    }
});

// Ported from reference/box3d/test/test_compound.c (create + material + dedup + dispatch subtests). The
// contact/query/mover/serialize subtests land with their own later batches.
const parityMat = defaultSurfaceMaterial();

test("createCompound sorts the children of the mixed scene and of a lone capsule, hull, mesh or sphere into their per-type arrays, and builds the mixed scene's inner tree", () => {
    nativeCase("CompoundCreateMixed — counts + shared diagnostics", () => {
        const c = buildMixed();
        expect(c.capsules.length).toBe(1);
        expect(c.hulls.length).toBe(1);
        expect(c.meshes.length).toBe(1);
        expect(c.spheres.length).toBe(2);
        expect(c.materialCount).toBe(1);
        expect(shared(c)).toEqual({ hulls: 1, meshes: 1 });
    });

    nativeCase("CompoundCreateSingleType — one child of each type in isolation", () => {
        const cap = createCompound({
            capsules: [
                {
                    capsule: { center1: v(0, 0, 0), center2: v(1, 0, 0), radius: 0.5 },
                    material: parityMat,
                },
            ],
        }) as CompoundData;
        expect(cap.capsules.length).toBe(1);
        expect(cap.hulls.length).toBe(0);
        expect(cap.meshes.length).toBe(0);
        expect(cap.spheres.length).toBe(0);

        const box = makeBoxHull(1, 1, 1);
        const hull = createCompound({
            hulls: [{ hull: box, transform: transform.identity(), material: parityMat }],
        }) as CompoundData;
        expect(hull.hulls.length).toBe(1);
        expect(shared(hull).hulls).toBe(1);
        expect(hull.capsules.length).toBe(0);

        const md = createBoxMesh(vector.zero(), v(1, 1, 1), false);
        const mesh = createCompound({
            meshes: [
                {
                    meshData: md,
                    transform: transform.identity(),
                    scale: v(1, 1, 1),
                    materials: [parityMat],
                    materialCount: 1,
                },
            ],
        }) as CompoundData;
        expect(mesh.meshes.length).toBe(1);
        expect(shared(mesh).meshes).toBe(1);

        const sphere = createCompound({
            spheres: [{ sphere: { center: v(0, 0, 0), radius: 1 }, material: parityMat }],
        }) as CompoundData;
        expect(sphere.spheres.length).toBe(1);
    });
});

test("a compound's material table collapses identical materials to one slot and keeps distinct ones apart, across capsules, hulls, spheres and mesh material arrays", () => {
    nativeCase("CompoundMaterialDedup — identical materials collapse to one slot", () => {
        const m = makeMat(0.4, 7n);
        const c = createCompound({
            capsules: [0, 1, 2].map((i) => ({
                capsule: { center1: v(i, 0, 0), center2: v(i + 1, 0, 0), radius: 0.25 },
                material: m,
            })),
        }) as CompoundData;
        expect(c.materialCount).toBe(1);
        for (let i = 0; i < 3; ++i) {
            expect(c.capsules[i].materialIndex).toBe(0);
        }
    });

    nativeCase("CompoundMaterialDistinct — unique materials keep distinct slots", () => {
        const c = createCompound({
            capsules: [0, 1, 2].map((i) => ({
                capsule: { center1: v(i, 0, 0), center2: v(i + 1, 0, 0), radius: 0.25 },
                material: makeMat(f32(f32(0.1) * f32(i + 1)), BigInt(i + 1)),
            })),
        }) as CompoundData;
        expect(c.materialCount).toBe(3);
        const materials = getCompoundMaterials(c);
        for (let i = 0; i < 3; ++i) {
            const idx = c.capsules[i].materialIndex;
            expect(idx).toBeGreaterThanOrEqual(0);
            expect(idx).toBeLessThan(3);
            expect(materials[idx].userMaterialId).toBe(BigInt(i + 1));
        }
    });

    nativeCase(
        "CompoundMaterialCrossShape — one material shared across capsule/hull/sphere",
        () => {
            const m = makeMat(0.5, 99n);
            const box = makeBoxHull(0.5, 0.5, 0.5);
            const c = createCompound({
                capsules: [
                    {
                        capsule: { center1: v(0, 0, 0), center2: v(1, 0, 0), radius: 0.25 },
                        material: m,
                    },
                ],
                hulls: [{ hull: box, transform: transform.identity(), material: m }],
                spheres: [{ sphere: { center: v(5, 0, 0), radius: 0.5 }, material: m }],
            }) as CompoundData;
            expect(c.materialCount).toBe(1);
            expect(c.capsules[0].materialIndex).toBe(0);
            expect(c.hulls[0].materialIndex).toBe(0);
            expect(c.spheres[0].materialIndex).toBe(0);
        },
    );

    nativeCase(
        "CompoundMaterialMeshShared — mesh material dedups against a convex material",
        () => {
            const m = makeMat(0.3, 11n);
            const md = createBoxMesh(vector.zero(), v(1, 1, 1), false);
            expect(md.materialCount).toBe(1);
            const c = createCompound({
                meshes: [
                    {
                        meshData: md,
                        transform: transform.identity(),
                        scale: v(1, 1, 1),
                        materials: [m],
                        materialCount: 1,
                    },
                ],
                spheres: [{ sphere: { center: v(5, 0, 0), radius: 0.5 }, material: m }],
            }) as CompoundData;
            // The mesh's one material and the sphere's identical material share a single slot.
            expect(c.materialCount).toBe(1);
            expect(c.meshes[0].materialIndices[0]).toBe(0);
            expect(c.spheres[0].materialIndex).toBe(0);
        },
    );
});

test("a compound's shared hull and shared mesh counts deduplicate identical geometry by content and keep differing geometry apart", () => {
    nativeCase(
        "CompoundHullSharingPointer / Content / Distinct — shared-hull count by content",
        () => {
            const box = makeBoxHull(0.5, 0.5, 0.5);
            // Same pointer twice → 1 shared hull.
            const samePtr = createCompound({
                hulls: [
                    { hull: box, transform: transform.identity(), material: parityMat },
                    {
                        hull: box,
                        transform: { p: v(2, 0, 0), q: quaternion.identity() },
                        material: parityMat,
                    },
                ],
            }) as CompoundData;
            expect(samePtr.hulls.length).toBe(2);
            expect(shared(samePtr).hulls).toBe(1);

            // Distinct pointers, identical content → still 1 (content dedup by hash).
            const box2 = makeBoxHull(0.5, 0.5, 0.5);
            const sameContent = createCompound({
                hulls: [
                    { hull: box, transform: transform.identity(), material: parityMat },
                    { hull: box2, transform: transform.identity(), material: parityMat },
                ],
            }) as CompoundData;
            expect(shared(sameContent).hulls).toBe(1);

            // Genuinely different hulls → 2.
            const other = makeBoxHull(1, 0.5, 0.25);
            const distinct = createCompound({
                hulls: [
                    { hull: box, transform: transform.identity(), material: parityMat },
                    { hull: other, transform: transform.identity(), material: parityMat },
                ],
            }) as CompoundData;
            expect(shared(distinct).hulls).toBe(2);
        },
    );

    nativeCase(
        "CompoundMeshSharingPointer / Content / Distinct — shared-mesh count by content",
        () => {
            const md = createBoxMesh(vector.zero(), v(1, 1, 1), false);
            const meshDef = (data: MeshData, tp: Vec3) => ({
                meshData: data,
                transform: { p: tp, q: quaternion.identity() },
                scale: v(1, 1, 1),
                materials: [parityMat],
                materialCount: 1,
            });

            const samePtr = createCompound({
                meshes: [meshDef(md, v(0, 0, 0)), meshDef(md, v(3, 0, 0))],
            }) as CompoundData;
            expect(samePtr.meshes.length).toBe(2);
            expect(shared(samePtr).meshes).toBe(1);

            const md2 = createBoxMesh(vector.zero(), v(1, 1, 1), false);
            const sameContent = createCompound({
                meshes: [meshDef(md, v(0, 0, 0)), meshDef(md2, v(0, 0, 0))],
            }) as CompoundData;
            expect(shared(sameContent).meshes).toBe(1);

            const mdOther = createBoxMesh(vector.zero(), v(2, 1, 0.5), false);
            const distinct = createCompound({
                meshes: [meshDef(md, v(0, 0, 0)), meshDef(mdOther, v(0, 0, 0))],
            }) as CompoundData;
            expect(shared(distinct).meshes).toBe(2);
        },
    );
});

test("a compound's child index resolves its child's shape type, its inner-tree AABB query visits the overlapping children, and its root AABB contains every child's AABB", () => {
    nativeCase("CompoundChildDispatch — getCompoundChild resolves the right type per index", () => {
        const c = buildMixed();
        // Order: capsule (0), hull (1), mesh (2), spheres (3,4).
        expect(getCompoundChild(c, 0).type).toBe(ShapeType.Capsule);
        expect(getCompoundChild(c, 0).capsule).toBeDefined();
        expect(getCompoundChild(c, 1).type).toBe(ShapeType.Hull);
        expect(getCompoundChild(c, 1).hull).toBeDefined();
        expect(getCompoundChild(c, 2).type).toBe(ShapeType.Mesh);
        expect(getCompoundChild(c, 2).mesh).toBeDefined();
        expect(getCompoundChild(c, 3).type).toBe(ShapeType.Sphere);
        expect(getCompoundChild(c, 4).type).toBe(ShapeType.Sphere);
        expect(getCompoundChild(c, 3).sphere).toBeDefined();
    });

    nativeCase("CompoundQuery — inner-tree AABB query visits the overlapping children", () => {
        const c = buildMixed();
        const world = createTestWorld();
        try {
            const body = createTestBody(world, { type: BodyType.Static });
            const shape = createCompoundShape(world, body, testShapeDef(), c)!;
            // Child order: capsule (0), hull (1), mesh (2), sphere @+5 (3), sphere @-5 (4).
            const visit = (box: { lowerBound: Vec3; upperBound: Vec3 }): number[] => {
                const hits: number[] = [];
                assertQueryWorld(world.ecsState, world.worldId);
                const previous = setQueryCallback(world.ecsState, (_kind, childIndex) => {
                    hits.push(childIndex);
                    return 1;
                });
                try {
                    const lo = box.lowerBound,
                        hi = box.upperBound;
                    kernel(world.ecsState).shapeQueryCompound(
                        world.worldId,
                        shape,
                        lo.x,
                        lo.y,
                        lo.z,
                        hi.x,
                        hi.y,
                        hi.z,
                    );
                    rethrowQueryError(world.ecsState);
                } finally {
                    setQueryCallback(world.ecsState, previous);
                }
                return hits.sort((a, b) => a - b);
            };

            // A box far out on +x overlaps only the sphere centered at (5, 0, 0).
            expect(visit({ lowerBound: v(4.5, -0.5, -0.5), upperBound: v(5.5, 0.5, 0.5) })).toEqual(
                [3],
            );

            // A box enclosing everything visits all five children.
            expect(visit({ lowerBound: v(-10, -10, -10), upperBound: v(10, 10, 10) })).toEqual([
                0, 1, 2, 3, 4,
            ]);
        } finally {
            destroyTestWorld(world);
        }
    });

    nativeCase("CompoundAABBContainsChildren — root AABB contains every child's AABB", () => {
        const c = buildMixed();
        const world = createTestWorld();
        try {
            const body = createTestBody(world, { type: BodyType.Static });
            const shape = createCompoundShape(world, body, testShapeDef(), c)!;
            const root = computeShapeAABB(world, shape, transform.identity());
            const childCount =
                c.capsules.length + c.hulls.length + c.meshes.length + c.spheres.length;
            for (let i = 0; i < childCount; ++i) {
                const child = getCompoundChild(c, i);
                let box: ReturnType<typeof computeSphereAABB>;
                switch (child.type) {
                    case ShapeType.Capsule:
                        box = computeCapsuleAABB(child.capsule as Capsule, child.transform);
                        break;
                    case ShapeType.Sphere:
                        box = computeSphereAABB(child.sphere as Sphere, child.transform);
                        break;
                    case ShapeType.Hull:
                        box = computeHullAABB(child.hull as HullData, child.transform);
                        break;
                    default: {
                        const m = child.mesh as { data: MeshData; scale: Vec3 };
                        box = computeMeshAABB(m.data, child.transform, m.scale);
                        break;
                    }
                }
                expect(bounds.contains(root, box)).toBe(true);
            }
        } finally {
            destroyTestWorld(world);
        }
    });
});

// --- query behavioral tests (ported from test_compound.c) ------------------------------------

const rayDown = (origin: Vec3, translation: Vec3) => ({ origin, translation, maxFraction: 1 });

test("a compound's ray cast and shape cast return the nearest child's fraction, material and compound-space normal, a ray misses a compound it passes over, and overlap misses the gap between children and hits a child", () => {
    nativeCase("ray cast misses a compound it passes over", () => {
        const c = createCompound({
            spheres: [
                {
                    sphere: { center: vector.zero(), radius: 0.5 },
                    material: defaultSurfaceMaterial(),
                },
            ],
        }) as CompoundData;
        const out = kernelRay(
            ShapeType.Compound,
            c,
            rayDown({ x: -5, y: 5, z: 0 }, { x: 10, y: 0, z: 0 }),
        );
        expect(out.hit).toBe(false);
    });

    nativeCase("ray cast returns the nearest child, its normal and material", () => {
        const matA = makeMat(0.4, 100n);
        const matB = makeMat(0.4, 200n);
        const c = createCompound({
            spheres: [
                { sphere: { center: { x: 5, y: 0, z: 0 }, radius: 1 }, material: matA },
                { sphere: { center: { x: 10, y: 0, z: 0 }, radius: 1 }, material: matB },
            ],
        }) as CompoundData;
        const out = kernelRay(ShapeType.Compound, c, rayDown(vector.zero(), { x: 20, y: 0, z: 0 }));
        expect(out.hit).toBe(true);
        // Front face of the nearer sphere is at x=4 → fraction 4/20 = 0.2.
        expect(Math.abs(out.fraction - 0.2)).toBeLessThanOrEqual(1e-4);
        expect(Math.abs(out.normal.x + 1)).toBeLessThanOrEqual(1e-4);
        expect(out.childIndex).toBe(0);
        const mats = getCompoundMaterials(c);
        expect(mats[out.materialIndex].userMaterialId).toBe(100n);
    });

    nativeCase("ray cast rotates a hull child's normal back into compound space", () => {
        // A unit box rotated 90° about Z at compound +X. The hit normal must come back from hull-local
        // space rotated into compound space (pointing -X toward the incoming ray).
        const c = createCompound({
            hulls: [
                {
                    hull: makeBoxHull(1, 1, 1),
                    transform: {
                        p: { x: 5, y: 0, z: 0 },
                        q: quaternion.fromAxisAngle(vector.axisZ(), f32(0.5 * PI)),
                    },
                    material: defaultSurfaceMaterial(),
                },
            ],
        }) as CompoundData;
        const out = kernelRay(ShapeType.Compound, c, rayDown(vector.zero(), { x: 20, y: 0, z: 0 }));
        expect(out.hit).toBe(true);
        expect(Math.abs(out.fraction - 0.2)).toBeLessThanOrEqual(1e-4);
        expect(Math.abs(out.normal.x + 1)).toBeLessThanOrEqual(1e-3);
        expect(Math.abs(out.normal.y)).toBeLessThanOrEqual(1e-3);
        expect(Math.abs(out.normal.z)).toBeLessThanOrEqual(1e-3);
    });

    const castAlongX = {
        proxy: { points: [vector.zero()], count: 1, radius: 0.25 },
        translation: { x: 20, y: 0, z: 0 },
        maxFraction: 1,
        canEncroach: false,
    };

    nativeCase("shape cast returns the nearest child, its normal and material", () => {
        // The nearer sphere is child 1 and its material the compound's slot 1, so a child-local
        // index or material slot would name the far sphere.
        const matA = makeMat(0.4, 100n);
        const matB = makeMat(0.4, 200n);
        const c = createCompound({
            spheres: [
                { sphere: { center: { x: 10, y: 0, z: 0 }, radius: 1 }, material: matA },
                { sphere: { center: { x: 5, y: 0, z: 0 }, radius: 1 }, material: matB },
            ],
        }) as CompoundData;
        const out = kernelCast(ShapeType.Compound, c, castAlongX);
        expect(out.hit).toBe(true);
        // Caster radius 0.25 + sphere radius 1.0 → first contact at x ≈ 3.75.
        expect(Math.abs(out.fraction - 3.75 / 20)).toBeLessThanOrEqual(1e-3);
        expect(Math.abs(out.normal.x + 1)).toBeLessThanOrEqual(1e-4);
        expect(out.childIndex).toBe(1);
        const mats = getCompoundMaterials(c);
        expect(mats[out.materialIndex].userMaterialId).toBe(200n);
    });

    nativeCase("shape cast rotates a hull child's normal back into compound space", () => {
        const c = createCompound({
            hulls: [
                {
                    hull: makeBoxHull(1, 1, 1),
                    transform: {
                        p: { x: 5, y: 0, z: 0 },
                        q: quaternion.fromAxisAngle(vector.axisZ(), f32(0.5 * PI)),
                    },
                    material: defaultSurfaceMaterial(),
                },
            ],
        }) as CompoundData;
        const out = kernelCast(ShapeType.Compound, c, castAlongX);
        expect(out.hit).toBe(true);
        expect(Math.abs(out.fraction - 3.75 / 20)).toBeLessThanOrEqual(1e-3);
        expect(Math.abs(out.normal.x + 1)).toBeLessThanOrEqual(1e-3);
        expect(Math.abs(out.normal.y)).toBeLessThanOrEqual(1e-3);
        expect(Math.abs(out.normal.z)).toBeLessThanOrEqual(1e-3);
    });

    nativeCase("overlap distinguishes the gap between children from a hit on one", () => {
        const mat = defaultSurfaceMaterial();
        const c = createCompound({
            spheres: [
                { sphere: { center: { x: -3, y: 0, z: 0 }, radius: 0.5 }, material: mat },
                { sphere: { center: { x: 3, y: 0, z: 0 }, radius: 0.5 }, material: mat },
            ],
        }) as CompoundData;
        const gap: ShapeProxy = { points: [vector.zero()], count: 1, radius: 0.25 };
        expect(kernelOverlap(ShapeType.Compound, c, transform.identity(), gap)).toBe(false);
        const hit: ShapeProxy = { points: [{ x: 3, y: 0, z: 0 }], count: 1, radius: 0.1 };
        expect(kernelOverlap(ShapeType.Compound, c, transform.identity(), hit)).toBe(true);
    });
});

test("the kernel compound mover query returns an up-facing plane from each straddled box child without overrunning its plane capacity.", () => {
    // Ported from test_compound.c CompoundMover.
    nativeCase("collideMover: a mover spanning two boxes gets an up-plane from each", () => {
        const mat = defaultSurfaceMaterial();
        const box = makeBoxHull(0.5, 0.5, 0.5);
        const c = createCompound({
            hulls: [
                {
                    hull: box,
                    transform: { p: { x: -1, y: 0, z: 0 }, q: quaternion.identity() },
                    material: mat,
                },
                {
                    hull: box,
                    transform: { p: { x: 1, y: 0, z: 0 }, q: quaternion.identity() },
                    material: mat,
                },
            ],
        }) as CompoundData;

        // A capsule mover over both boxes, low enough to penetrate each +Y face.
        const mover: Capsule = {
            center1: { x: -1, y: 0.6, z: 0 },
            center2: { x: 1, y: 0.6, z: 0 },
            radius: 0.2,
        };
        const planes = kernelMover(ShapeType.Compound, c, mover, 8);

        expect(planes.length).toBeGreaterThanOrEqual(2);
        const upPlanes = planes.filter((p) => p.plane.normal.y > 0.9).length;
        expect(upPlanes).toBeGreaterThanOrEqual(2);

        // The capacity cap is honored.
        const capped = kernelMover(ShapeType.Compound, c, mover, 1);
        expect(capped.length).toBeLessThanOrEqual(1);
    });
});

test("a compound mesh child keeps a scale below B3_MIN_SCALE, as b3CreateCompound copies it, and rays meet that surface or miss a zero axis as Box3D does", () => {
    // Native rows: b3GetCompoundChild(c, 0).mesh.scale.y, then
    // b3World_CastRayClosest's fraction and point.y, for a box mesh child at scale (1, y, 1).
    const native = [
        { y: 0.005, scale: "3ba3d70a", fraction: "3effbe76", point: "3ba3d800" },
        { y: 0.001, scale: "3a83126f", fraction: "3efff2e5", point: "3a831000" },
        { y: -0.005, scale: "bba3d70a", fraction: "3effbe76", point: "3ba3d800" },
        // A zero axis divides to an unordered separation, which Box3D's b3AllLessEq3V rejects.
        { y: 0, scale: "00000000", fraction: null, point: null },
        { y: -0, scale: "80000000", fraction: null, point: null },
    ];
    for (const row of native) {
        nativeCase(`mesh child scale y ${row.y}`, () => {
            const c = createCompound({
                meshes: [
                    {
                        meshData: createBoxMesh(vector.zero(), v(1, 1, 1), true),
                        transform: transform.identity(),
                        scale: v(1, row.y, 1),
                        materials: [defaultSurfaceMaterial()],
                        materialCount: 1,
                    },
                ],
            }) as CompoundData;
            bitEqual(getCompoundChild(c, 0).mesh!.scale.y, row.scale, "child scale.y");
            const out = kernelRay(
                ShapeType.Compound,
                c,
                rayDown({ x: 0.3, y: 5, z: 0.2 }, { x: 0, y: -10, z: 0 }),
            );
            if (row.fraction === null || row.point === null) {
                expect(out.hit).toBe(false);
                return;
            }
            expect(out.hit).toBe(true);
            bitEqual(out.fraction, row.fraction, "fraction");
            bitEqual(out.point.y, row.point, "point.y");
        });
    }
});

test("materials that differ in any one field keep a slot each", () => {
    const same = defaultSurfaceMaterial();
    const [x, y, z] = same.tangentVelocity;
    const materials: SurfaceMaterial[] = [
        same,
        { ...same, friction: 0.9 },
        { ...same, restitution: 0.9 },
        { ...same, rollingResistance: 0.9 },
        { ...same, tangentVelocity: [x + 1, y, z] },
        { ...same, tangentVelocity: [x, y + 1, z] },
        { ...same, tangentVelocity: [x, y, z + 1] },
        { ...same, userMaterialId: 9n },
        { ...same, customColor: 9 },
    ];
    const compound = createCompound({
        spheres: [...materials, ...materials].map((material) => ({
            sphere: { center: v(0, 0, 0), radius: 1 },
            material,
        })),
    })!;
    expect(compound.materials).toEqual(materials);
    expect(compound.spheres.map(({ materialIndex }) => materialIndex)).toEqual(
        [...materials, ...materials].map((_, i) => i % materials.length),
    );
});

test("baking a compound leaves nothing in the kernel it was baked by", () => {
    const def = {
        spheres: Array.from({ length: 400 }, (_, i) => ({
            sphere: { center: v(i, 0, 0), radius: 1 },
            material: defaultSurfaceMaterial(),
        })),
    };
    createCompound(def);
    const { memory } = kernel(undefined);
    const bytes = memory.buffer.byteLength;
    for (let i = 0; i < 40; i++) createCompound(def);
    expect(memory.buffer.byteLength).toBe(bytes);
});
