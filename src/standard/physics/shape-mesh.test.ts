import { afterAll, beforeAll, expect, test } from "bun:test";
import {
    Body,
    type Compound,
    Compounds,
    HeightFields,
    Hulls,
    PhysicsMeshes,
    Shape,
    ShapeKind,
} from "../../core/physics";
import { createApp, World } from "../../engine";
import { heightFieldBuild } from "./geometry-builds";
import { StandardPhysicsPlugin, shapeEdges, shapeMesh } from "./index";
import { physicsState } from "./runtime";
import { getHeightFieldTriangle, HEIGHT_FIELD_HOLE } from "./shapes/heightfield";
import { readShapeHull } from "./shapes/hull";

type Point = [number, number, number];
type Geometry = ReturnType<typeof shapeMesh>;
type Definition = Parameters<typeof shapeMesh>[1];
let world: World;
beforeAll(async () => {
    world = new World();
    await StandardPhysicsPlugin.initialize!(world);
});
afterAll(async () => {
    await StandardPhysicsPlugin.dispose!(world);
    world.dispose();
});

function definition(values: Partial<Definition>): Definition {
    return {
        kind: ShapeKind.Hull,
        geometry: 0,
        scale: [1, 1, 1],
        radius: 0.5,
        sphereCenter: [0, 0, 0],
        capsuleCenter1: [0, -0.5, 0],
        capsuleCenter2: [0, 0.5, 0],
        hullPosition: [0, 0, 0],
        hullRotation: [0, 0, 0, 1],
        ...values,
    };
}
const unit = (p: Point): Point => p.map((v) => v / Math.hypot(...p)) as Point;
const dot = (a: Point, b: Point) => a.reduce((sum, v, i) => sum + v * b[i]!, 0);

interface Surface {
    lower: Point;
    upper: Point;
    distance(p: Point): number;
    normal(p: Point): Point;
    smooth?: boolean;
    area: number;
    areaTolerance?: number;
}

function verify({ vertices, indices }: Geometry, surface: Surface): void {
    expect(indices.length).toBeGreaterThan(0);
    const point = (index: number): Point =>
        Array.from(vertices.subarray(index * 8, index * 8 + 3)) as Point;
    const normal = (index: number): Point =>
        Array.from(vertices.subarray(index * 8 + 4, index * 8 + 7)) as Point;
    const min = [Infinity, Infinity, Infinity],
        max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < vertices.length / 8; i++) {
        const p = point(i);
        expect(surface.distance(p)).toBeLessThan(2e-6);
        for (let axis = 0; axis < 3; axis++) {
            min[axis] = Math.min(min[axis]!, p[axis]!);
            max[axis] = Math.max(max[axis]!, p[axis]!);
        }
    }
    for (let axis = 0; axis < 3; axis++) {
        expect(min[axis]).toBeCloseTo(surface.lower[axis]!, 5);
        expect(max[axis]).toBeCloseTo(surface.upper[axis]!, 5);
    }
    let area = 0;
    for (const index of indices) expect(index).toBeLessThan(vertices.length / 8);
    for (let i = 0; i < indices.length; i += 3) {
        const ids = Array.from(indices.subarray(i, i + 3));
        const [a, b, c] = ids.map(point) as [Point, Point, Point];
        const u = b.map((v, axis) => v - a[axis]!) as Point;
        const v = c.map((v, axis) => v - a[axis]!) as Point;
        const cross: Point = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        const magnitude = Math.hypot(...cross);
        area += magnitude / 2;
        if (magnitude < 1e-10) continue;
        const center = a.map((v, axis) => (v + b[axis]! + c[axis]!) / 3) as Point;
        const expected = surface.normal(center);
        if (dot(unit(cross), expected) < 0.95) throw new Error("outward triangle winding");
        for (const id of ids) {
            const expected = surface.normal(surface.smooth ? point(id) : center);
            if (
                dot(normal(id), expected) < 0.99999 ||
                Math.abs(Math.hypot(...normal(id)) - 1) > 1e-5
            )
                throw new Error("outward vertex normal");
        }
    }
    if (Math.abs(area - surface.area) > (surface.areaTolerance ?? 2e-5))
        throw new Error(`surface area: ${area}, expected ${surface.area}`);
}

const box: Surface = {
    lower: [-2, -1, -9],
    upper: [2, 1, 9],
    area: 232,
    distance: (p) => Math.abs(Math.max(Math.abs(p[0]) / 2, Math.abs(p[1]), Math.abs(p[2]) / 9) - 1),
    normal: (p) => {
        const axis = [Math.abs(p[0]) / 2, Math.abs(p[1]), Math.abs(p[2]) / 9];
        const face = axis.indexOf(Math.max(...axis));
        return p.map((v, i) => (i === face ? Math.sign(v) : 0)) as Point;
    },
};
function boxMesh(): Geometry {
    const geometry = world.resource(Hulls).add({ name: "box", halfExtents: [1, 2, 3] });
    return shapeMesh(world, definition({ geometry, scale: [2, 0.5, 3] }));
}

test("unspawned box hull covers all faces with outward normals, winding and exact area", () => {
    verify(boxMesh(), box);
});

for (const scale of [
    [1, 1, 1],
    [-2, 0.5, 3],
] satisfies Point[]) {
    test(`transformed box at scale ${scale} has analytic face normals, bounds and area`, () => {
        const geometry = world.resource(Hulls).add({
            name: "transformed box",
            halfExtents: [1, 2, 3],
            transform: { position: [1, 2, 3], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] },
        });
        const center = [1, 2, 3].map((v, i) => v * scale[i]!);
        const extent = [2, 1, 3].map((v, i) => v * Math.abs(scale[i]!));
        const [x, y, z] = extent as Point;
        const surface: Surface = {
            lower: center.map((v, i) => v - extent[i]!) as Point,
            upper: center.map((v, i) => v + extent[i]!) as Point,
            area: 8 * (x * y + x * z + y * z),
            areaTolerance: 1e-4,
            distance: (p) =>
                Math.abs(Math.max(...p.map((v, i) => Math.abs(v - center[i]!) / extent[i]!)) - 1),
            normal: (p) => {
                const offset = p.map((v, i) => v - center[i]!);
                const distances = offset.map((v, i) => Math.abs(v) / extent[i]!);
                const face = distances.indexOf(Math.max(...distances));
                return offset.map((v, i) => (i === face ? Math.sign(v) : 0)) as Point;
            },
        };
        verify(shapeMesh(world, definition({ geometry, scale })), surface);
    });
}

for (const scale of [
    [1, 1, 1],
    [-2, 3, 0.5],
] satisfies Point[]) {
    test(`four-sided cylinder at scale ${scale} has analytic prism normals, caps and area`, () => {
        const geometry = world.resource(Hulls).add({
            name: "cylinder",
            cylinder: { height: 0.25, radius: 0.4, yOffset: 0.3, sides: 4 },
        });
        const x = 0.4 * Math.abs(scale[0]),
            z = 0.4 * Math.abs(scale[2]),
            lo = 0.3 * scale[1],
            hi = 0.55 * scale[1];
        verify(shapeMesh(world, definition({ geometry, scale })), {
            lower: [-x, lo, -z],
            upper: [x, hi, z],
            area: 4 * x * z + 4 * Math.hypot(x, z) * (hi - lo),
            distance: (p) =>
                Math.min(
                    Math.abs(p[1] - lo),
                    Math.abs(p[1] - hi),
                    Math.abs(Math.abs(p[0]) / x + Math.abs(p[2]) / z - 1),
                ),
            normal: (p) =>
                Math.abs(p[1] - lo) < 1e-6
                    ? [0, -1, 0]
                    : Math.abs(p[1] - hi) < 1e-6
                      ? [0, 1, 0]
                      : unit([Math.sign(p[0]) / x, 0, Math.sign(p[2]) / z]),
        });
    });
}

test("mirrored cylinder mesh preserves the solver's transformed hull topology and vertices", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const world = app.world;
        const geometry = world
            .resource(Hulls)
            .add({ name: "cylinder", cylinder: { height: 1, radius: 0.5, yOffset: 0, sides: 15 } });
        const scale: Point = [-0.75, 1, 1];
        const rebuilt = shapeMesh(world, definition({ geometry, scale, enableHullTransform: 0 }));
        const transformed = shapeMesh(
            world,
            definition({ geometry, scale, enableHullTransform: 1 }),
        );
        expect(transformed.vertices).not.toEqual(rebuilt.vertices);
        const eid = world.create();
        world.add(eid, Body);
        world.add(eid, Shape, { geometry, scale, enableHullTransform: 1 });
        world.tick();
        const hull = readShapeHull(physicsState(world)!, 0);
        const triangles: Point[] = [];
        for (const face of hull.faces) {
            const points: Point[] = [];
            let edge = face.edge;
            do {
                const p = hull.points[hull.edges[edge]!.origin]!;
                points.push([p.x, p.y, p.z]);
                edge = hull.edges[edge]!.next;
            } while (edge !== face.edge);
            for (let i = 1; i + 1 < points.length; i++)
                triangles.push(points[0]!, points[i]!, points[i + 1]!);
        }
        expect(
            Array.from(transformed.indices, (index) =>
                Array.from(transformed.vertices.subarray(index * 8, index * 8 + 3)),
            ),
        ).toEqual(triangles);
    } finally {
        app.dispose();
    }
});

test("hull placement follows Shape.scale and has analytic bounds, outward normals and area", () => {
    const geometry = world.resource(Hulls).add({ name: "placed box", halfExtents: [1, 2, 3] });
    const center = [1, 2, 3] as Point,
        extent = [6, 2, 1.5] as Point;
    verify(
        shapeMesh(
            world,
            definition({
                geometry,
                scale: [2, 3, 0.5],
                hullPosition: center,
                hullRotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2],
            }),
        ),
        {
            lower: center.map((v, i) => v - extent[i]!) as Point,
            upper: center.map((v, i) => v + extent[i]!) as Point,
            area: 8 * (6 * 2 + 6 * 1.5 + 2 * 1.5),
            areaTolerance: 1e-4,
            distance: (p) =>
                Math.abs(Math.max(...p.map((v, i) => Math.abs(v - center[i]!) / extent[i]!)) - 1),
            normal: (p) => {
                const delta = p.map((v, i) => v - center[i]!);
                const ratios = delta.map((v, i) => Math.abs(v) / extent[i]!);
                const axis = ratios.indexOf(Math.max(...ratios));
                return delta.map((v, i) => (i === axis ? Math.sign(v) : 0)) as Point;
            },
        },
    );
});

test("reversed winding is rejected even when its normals are recomputed to match", () => {
    const mesh = boxMesh();
    for (let i = 0; i < mesh.indices.length; i += 3) {
        const second = mesh.indices[i + 1]!;
        mesh.indices[i + 1] = mesh.indices[i + 2]!;
        mesh.indices[i + 2] = second;
    }
    expect(() => verify(mesh, box)).toThrow("outward triangle winding");
    for (let i = 0; i < mesh.vertices.length; i += 8)
        for (let axis = 4; axis < 7; axis++) mesh.vertices[i + axis] *= -1;
    expect(() => verify(mesh, box)).toThrow("outward triangle winding");
});

test("missing box face is rejected despite unchanged surface vertices and bounds", () => {
    const mesh = boxMesh();
    mesh.indices = mesh.indices.slice(6);
    expect(() => verify(mesh, box)).toThrow("surface area");
});

test("point hull removes interior points and covers the tetrahedron's analytic area", () => {
    const geometry = world.resource(Hulls).add({
        name: "tetrahedron",
        points: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0.1, 0.1, 0.1]),
    });
    verify(shapeMesh(world, definition({ geometry, scale: [2, 3, 4] })), {
        lower: [0, 0, 0],
        upper: [2, 3, 4],
        area: 13 + Math.sqrt(61),
        distance: (p) => Math.min(...p.map(Math.abs), Math.abs(p[0] / 2 + p[1] / 3 + p[2] / 4 - 1)),
        normal: (p) =>
            p[0] < 1e-6
                ? [-1, 0, 0]
                : p[1] < 1e-6
                  ? [0, -1, 0]
                  : p[2] < 1e-6
                    ? [0, 0, -1]
                    : unit([0.5, 1 / 3, 0.25]),
    });
});

function roundSurface(a: Point, b: Point, radius: number): Surface {
    const d = b.map((v, i) => v - a[i]!) as Point;
    const length = Math.hypot(...d);
    const radial = (p: Point): Point => {
        const offset = p.map((v, i) => v - a[i]!) as Point;
        const t = length ? Math.max(0, Math.min(1, dot(d, offset) / (length * length))) : 0;
        return offset.map((v, i) => v - t * d[i]!) as Point;
    };
    const area = 4 * Math.PI * radius * radius + 2 * Math.PI * radius * length;
    return {
        lower: a.map((v, i) => Math.min(v, b[i]!) - radius) as Point,
        upper: a.map((v, i) => Math.max(v, b[i]!) + radius) as Point,
        distance: (p) => Math.abs(Math.hypot(...radial(p)) - radius),
        normal: (p) => unit(radial(p)),
        smooth: true,
        area,
        // Inscribed triangles approximate curved area; 32 azimuths and 16 latitudes stay within 2%.
        areaTolerance: area * 0.02,
    };
}

test("plain pre-placement shape records keep identity placement", () => {
    const { hullPosition: _position, hullRotation: _rotation, ...legacy } = definition({});
    expect(shapeMesh(world, legacy)).toEqual(shapeMesh(world, definition({})));
});

test("offset sphere has radial normals, outward winding and the analytic surface area", () => {
    const center: Point = [1, -2, 3];
    verify(
        shapeMesh(world, definition({ kind: ShapeKind.Sphere, sphereCenter: center, radius: 0.7 })),
        roundSurface(center, center, 0.7),
    );
});

test("a round mesh meets its poles without zero-area triangles", () => {
    for (const kind of [ShapeKind.Sphere, ShapeKind.Capsule]) {
        const { vertices, indices } = shapeMesh(world, definition({ kind }));
        const stride = 8;
        const at = (i: number) =>
            [0, 1, 2].map((axis) => vertices[indices[i]! * stride + axis]!) as Point;
        for (let i = 0; i < indices.length; i += 3) {
            const [a, b, c] = [at(i), at(i + 1), at(i + 2)];
            const area = Math.hypot(
                ...cross(b.map((v, k) => v - a[k]!) as Point, c.map((v, k) => v - a[k]!) as Point),
            );
            expect(area).toBeGreaterThan(1e-5);
        }
    }
});

for (const b of [
    [1, 5, 1],
    [5, 1, 1],
    [1, 2, 3],
    [-2, 3, 1],
    [1, 1, 1],
] satisfies Point[]) {
    test(`capsule ${b} covers both caps and cylinder with outward normals and winding`, () => {
        const a: Point = [1, 1, 1];
        verify(
            shapeMesh(
                world,
                definition({ kind: ShapeKind.Capsule, capsuleCenter1: a, capsuleCenter2: b }),
            ),
            roundSurface(a, b, 0.5),
        );
    });
}

test("clockwise reflected strided mesh preserves the independently expected -Z normal and area", () => {
    const geometry = world.resource(PhysicsMeshes).add({
        name: "triangle",
        vertices: new Float32Array([0, 0, 0, 99, 1, 0, 0, 99, 0, 1, 0]),
        stride: 4,
        indices: new Uint32Array([0, 1, 2, 0, 0, 0]),
        clockwiseWinding: true,
    });
    const mesh = shapeMesh(
        world,
        definition({ kind: ShapeKind.Mesh, geometry, scale: [-2, 3, 1] }),
    );
    verify(mesh, {
        lower: [-2, 0, 0],
        upper: [0, 3, 0],
        distance: (p) => Math.abs(p[2]),
        normal: () => [0, 0, -1],
        area: 3,
    });
    expect(mesh.indices.length).toBe(3);
});

test("height fields draw decoded surface vertices, omit holes and keep collision bounds", () => {
    for (const makeHoles of [false, true]) {
        const geometry = world.resource(HeightFields).add({
            name: "Wave",
            wave: {
                rowCount: 50,
                columnCount: 50,
                scale: [2, 3, 4],
                rowFrequency: 0.02,
                columnFrequency: 0.04,
                makeHoles,
            },
        });
        const field = heightFieldBuild(world, geometry)!;
        const drawn = shapeMesh(
            world,
            definition({ kind: ShapeKind.HeightField, geometry, scale: [7, 8, 9] }),
        );
        const expected = new Set<string>();
        let triangles = 0;
        for (let i = 0; i < field.flags.length; i++) {
            if (field.materialIndices[i >> 1] === HEIGHT_FIELD_HOLE) continue;
            triangles++;
            for (const p of getHeightFieldTriangle(field, i).vertices)
                expected.add([p.x, p.y, p.z].map(Math.fround).join(","));
        }
        expect(drawn.indices.length).toBe(3 * triangles);
        const lower = [Infinity, Infinity, Infinity],
            upper = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < drawn.vertices.length; i += 8) {
            const p = Array.from(drawn.vertices.subarray(i, i + 3));
            expect(expected.has(p.join(","))).toBe(true);
            for (let axis = 0; axis < 3; axis++) {
                lower[axis] = Math.min(lower[axis]!, p[axis]!);
                upper[axis] = Math.max(upper[axis]!, p[axis]!);
            }
        }
        for (const [i, axis] of ["x", "y", "z"].entries()) {
            const tolerance = axis === "y" ? field.heightScale * field.scale.y : 0;
            expect(
                Math.abs(lower[i]! - field.aabb.lowerBound[axis as "x" | "y" | "z"]),
            ).toBeLessThanOrEqual(tolerance);
            expect(
                Math.abs(upper[i]! - field.aabb.upperBound[axis as "x" | "y" | "z"]),
            ).toBeLessThanOrEqual(tolerance);
        }
    }
});

test("endpoint height-field meshes contain exactly their nondegenerate field triangles, with no triangles on one-point axes", () => {
    for (const [countX, countZ, verticalScale] of [
        [10, 10, 0],
        [1, 4, 1.5],
        [4, 1, 1.5],
        [2, 2, 1.5],
    ]) {
        const geometry = world.resource(HeightFields).add({
            name: "endpoint",
            countX: countX!,
            countZ: countZ!,
            heights: new Float32Array(countX! * countZ!),
            scale: [2, verticalScale!, 2],
            globalMinimumHeight: -256,
            globalMaximumHeight: 256,
        });
        const field = heightFieldBuild(world, geometry)!;
        const drawn = shapeMesh(world, definition({ kind: ShapeKind.HeightField, geometry }));
        const triangles = 2 * (countX! - 1) * (countZ! - 1);
        expect(field.flags).toHaveLength(triangles);
        expect(drawn.indices).toHaveLength(3 * triangles);
        if (triangles === 0) expect(drawn.vertices).toHaveLength(0);
        for (let index = 0; index < triangles; index++) {
            const points = Array.from(drawn.indices.subarray(3 * index, 3 * index + 3), (vertex) =>
                Array.from(drawn.vertices.subarray(8 * vertex, 8 * vertex + 3)),
            );
            const expected = getHeightFieldTriangle(field, index).vertices.map((p) =>
                [p.x, p.y, p.z].map(Math.fround),
            );
            expect(points).toEqual(expected);
            const [a, b, c] = points;
            const ab = b!.map((v, axis) => v - a![axis]!);
            const ac = c!.map((v, axis) => v - a![axis]!);
            const cross = [
                ab[1]! * ac[2]! - ab[2]! * ac[1]!,
                ab[2]! * ac[0]! - ab[0]! * ac[2]!,
                ab[0]! * ac[1]! - ab[1]! * ac[0]!,
            ];
            expect(Math.hypot(...cross)).toBeGreaterThan(0);
        }
    }
});

test("the collision-surface assertion rejects raw heights and stretching to the input bounds", () => {
    const heights = new Float32Array([
        0.123, 0.456, 0.789, -0.321, 0.654, -0.987, 0.234, -0.567, 0.891,
    ]);
    const geometry = world.resource(HeightFields).add({
        name: "Quantized",
        heights,
        countX: 3,
        countZ: 3,
        scale: [1, 2, 1],
        globalMinimumHeight: -256,
        globalMaximumHeight: 256,
    });
    const field = heightFieldBuild(world, geometry)!;
    const drawn = shapeMesh(world, definition({ kind: ShapeKind.HeightField, geometry }));
    const surface = new Set<string>();
    for (let i = 0; i < field.flags.length; i++)
        for (const p of getHeightFieldTriangle(field, i).vertices)
            surface.add([p.x, p.y, p.z].map(Math.fround).join(","));
    const onSurface = (vertices: Float32Array) => {
        for (let i = 0; i < vertices.length; i += 8)
            if (!surface.has(Array.from(vertices.subarray(i, i + 3)).join(","))) return false;
        return true;
    };
    expect(onSurface(drawn.vertices)).toBe(true);
    const raw = drawn.vertices.slice();
    for (let i = 0; i < raw.length; i += 8) raw[i + 1] = 2 * heights[raw[i + 2]! * 3 + raw[i]!]!;
    expect(onSurface(raw)).toBe(false);
    const stretched = drawn.vertices.slice();
    const ys = Array.from(drawn.vertices).filter((_, i) => i % 8 === 1);
    const min = Math.min(...ys),
        max = Math.max(...ys);
    for (let i = 1; i < stretched.length; i += 8)
        stretched[i] =
            field.aabb.lowerBound.y +
            ((stretched[i]! - min) / (max - min)) *
                (field.aabb.upperBound.y - field.aabb.lowerBound.y);
    expect(onSurface(stretched)).toBe(false);
});

test("unsupported kinds and stale geometry are refused without creating an entity", () => {
    expect(() => shapeMesh(world, definition({ kind: ShapeKind.Compound, geometry: -1 }))).toThrow(
        "missing compound",
    );
    const hulls = world.resource(Hulls);
    const geometry = hulls.add({ name: "removed", halfExtents: [1, 1, 1] });
    hulls.remove(geometry);
    hulls.add({ name: "replacement", halfExtents: [2, 2, 2] });
    expect(() => shapeMesh(world, definition({ geometry }))).toThrow("missing hull");
});

test("box edges are its twelve face boundaries, not triangulation diagonals", () => {
    const geometry = world.resource(Hulls).add({ name: "edge box", halfExtents: [1, 2, 3] });
    const edges = shapeEdges(
        world,
        definition({ geometry, scale: [2, 0.5, 3], hullPosition: [1, 2, 3] }),
    );
    expect(edges).toHaveLength(12);
    for (const [a, b] of edges) {
        expect(a.filter((v, i) => v !== b[i])).toHaveLength(1);
        for (const p of [a, b])
            expect(p.map((v, i) => Math.abs(v - [1, 2, 3][i]!))).toEqual([2, 1, 9]);
    }
});

test("hull built from triangle vertices drops coplanar face diagonals", () => {
    const mesh = boxMesh();
    const points = new Float32Array(
        Array.from(mesh.indices).flatMap((i) =>
            Array.from(mesh.vertices.subarray(i * 8, i * 8 + 3)),
        ),
    );
    const geometry = world.resource(Hulls).add({ name: "triangulated hull", points });
    expect(shapeEdges(world, definition({ geometry }))).toHaveLength(12);
});

test("hull keeps the crease between two faces Box3D builds 5e-4 radians apart", () => {
    const ridge = 1 + 5e-4;
    const geometry = world.resource(Hulls).add({
        name: "shallow roof",
        points: new Float32Array([
            ...[-1, 0, -1, 1, 0, -1, -1, 0, 1, 1, 0, 1],
            ...[-1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1, 1],
            ...[0, ridge, -1, 0, ridge, 1],
        ]),
    });
    const edges = shapeEdges(world, definition({ geometry }));
    expect(edges).toHaveLength(15);
    expect(
        edges.some(([a, b]) =>
            [a, b].every((p) => p[0] === 0 && p[1] === Math.fround(ridge) && Math.abs(p[2]) === 1),
        ),
    ).toBe(true);
});

test("mesh retains open boundaries and creases but not coplanar diagonals", () => {
    const geometry = world.resource(PhysicsMeshes).add({
        name: "fold",
        vertices: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3, 0, 3, 4]),
    });
    const edges = shapeEdges(world, definition({ kind: ShapeKind.Mesh, geometry }));
    expect(edges).toHaveLength(6);
    expect(
        edges.some(([a, b]) => [a, b].every((p) => p[2] === 0) && a[0] !== b[0] && a[1] !== b[1]),
    ).toBe(false);
});

for (const { name, indices, count } of [
    { name: "repeated face", indices: [0, 1, 2, 0, 1, 2], count: 3 },
    { name: "opposite winding", indices: [0, 1, 2, 0, 3, 2], count: 4 },
]) {
    test(`mesh ${name} preserves boundaries without coplanar diagonals`, () => {
        const geometry = world.resource(PhysicsMeshes).add({
            name,
            vertices: new Float32Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]),
            indices: new Uint32Array(indices),
        });
        expect(shapeEdges(world, definition({ kind: ShapeKind.Mesh, geometry }))).toHaveLength(
            count,
        );
    });
}

test("coplanar faces folded onto the same side retain their shared edge", () => {
    const geometry = world.resource(PhysicsMeshes).add({
        name: "flat fold",
        vertices: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0.5, 0]),
        indices: new Uint32Array([0, 1, 2, 1, 0, 3]),
    });
    const edges = shapeEdges(world, definition({ kind: ShapeKind.Mesh, geometry }));
    expect(edges).toHaveLength(5);
    expect(
        edges.some(
            ([a, b]) =>
                a[1] === 0 && a[2] === 0 && b[1] === 0 && b[2] === 0 && Math.abs(a[0] - b[0]) === 1,
        ),
    ).toBe(true);
});

function closedUniqueLoops(edges: [Point, Point][], stride: number): void {
    const key = (p: Point) => p.map((v) => v.toFixed(6)).join(",");
    const keys = edges.map((edge) => edge.map(key).sort().join(";"));
    expect(new Set(keys).size).toBe(edges.length);
    for (let start = 0; start < edges.length; start += stride)
        for (let i = 0; i < stride; i++)
            expect(edges[start + i]![1]).toEqual(edges[start + ((i + 1) % stride)]![0]);
}

const cross = (a: Point, b: Point): Point => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];

test("sphere has three great circles, not latitude or triangulation edges", () => {
    const center: Point = [1, 2, 3];
    const edges = shapeEdges(
        world,
        definition({ kind: ShapeKind.Sphere, sphereCenter: center, radius: 2 }),
    );
    expect(edges).toHaveLength(96);
    closedUniqueLoops(edges, 32);
    const planes: number[] = [];
    for (let ring = 0; ring < 3; ring++) {
        const circle = edges.slice(ring * 32, (ring + 1) * 32);
        for (const [a, b] of circle) {
            expect(Math.hypot(...a.map((v, i) => v - center[i]!))).toBeCloseTo(2, 6);
            expect(Math.hypot(...a.map((v, i) => v - b[i]!))).toBeCloseTo(
                4 * Math.sin(Math.PI / 32),
                6,
            );
        }
        const plane = [0, 1, 2].find((axis) =>
            circle.every((edge) => edge.every((p) => Math.abs(p[axis]! - center[axis]!) < 1e-6)),
        );
        expect(plane).toBeDefined();
        planes.push(plane!);
    }
    expect(planes.sort()).toEqual([0, 1, 2]);
});

for (const b of [
    [0, 2, 0],
    [2, 0, 0],
    [1, 2, 3],
] satisfies Point[]) {
    test(`capsule ${b} has two longitudinal rings with four straight sides`, () => {
        const a: Point = [0, 0, 0];
        const edges = shapeEdges(
            world,
            definition({
                kind: ShapeKind.Capsule,
                capsuleCenter1: a,
                capsuleCenter2: b,
                // A capsule's own center means nothing.
                sphereCenter: [9, 9, 9],
            }),
        );
        expect(edges).toHaveLength(68);
        closedUniqueLoops(edges, 34);
        const normals = [0, 34].map((start) => {
            const radial = edges[start]![0].map((v, i) => v - a[i]!) as Point;
            const normal = unit(cross(b, radial));
            for (const edge of edges.slice(start, start + 34))
                for (const p of edge)
                    expect(Math.abs(dot(normal, p.map((v, i) => v - a[i]!) as Point))).toBeLessThan(
                        1e-6,
                    );
            return normal;
        });
        expect(Math.abs(dot(normals[0]!, normals[1]!))).toBeLessThan(1e-6);
        const surface = roundSurface(a, b, 0.5);
        for (const edge of edges)
            for (const p of edge) expect(surface.distance(p)).toBeLessThan(1e-6);
        expect(
            edges.filter(
                ([p, q]) =>
                    Math.abs(Math.hypot(...p.map((v, i) => v - q[i]!)) - Math.hypot(...b)) < 1e-6,
            ),
        ).toHaveLength(4);
    });
}

for (const kind of ["capsule", "hull", "mesh", "sphere", "mixed"] as const) {
    test(`compound ${kind} draws its child geometry and placements`, () => {
        const hull = world.resource(Hulls).add({ name: "compound hull", halfExtents: [1, 2, 3] });
        const mesh = world.resource(PhysicsMeshes).add({
            name: "compound triangle",
            vertices: new Float32Array([0, 0, 0, 2, 0, 0, 0, 3, 1]),
            indices: new Uint32Array([0, 1, 2]),
        });
        const transform = {
            position: [3, -2, 5] as Point,
            rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] as [number, number, number, number],
        };
        const compound: Compound = { name: kind };
        const expected: Geometry[] = [];
        const placed = (geometry: Geometry): Geometry => {
            const vertices = geometry.vertices.slice();
            for (let i = 0; i < vertices.length; i += 8) {
                const x = vertices[i]!,
                    y = vertices[i + 1]!;
                vertices[i] = 3 - y;
                vertices[i + 1] = -2 + x;
                vertices[i + 2] += 5;
                const nx = vertices[i + 4]!;
                vertices[i + 4] = -vertices[i + 5]!;
                vertices[i + 5] = nx;
            }
            return { vertices, indices: geometry.indices };
        };
        if (kind === "capsule" || kind === "mixed") {
            const child = {
                center1: [-2, 1, 3] as Point,
                center2: [1, 4, 5] as Point,
                radius: 0.3,
            };
            compound.capsules = [child];
            expected.push(
                shapeMesh(
                    world,
                    definition({
                        kind: ShapeKind.Capsule,
                        capsuleCenter1: child.center1,
                        capsuleCenter2: child.center2,
                        radius: child.radius,
                    }),
                ),
            );
        }
        if (kind === "hull" || kind === "mixed") {
            compound.hulls = [{ hull, transform }];
            expected.push(placed(shapeMesh(world, definition({ geometry: hull }))));
        }
        if (kind === "mesh" || kind === "mixed") {
            const scale: Point = [-2, 3, 0.5];
            compound.meshes = [{ mesh, transform, scale }];
            expected.push(
                placed(
                    shapeMesh(world, definition({ kind: ShapeKind.Mesh, geometry: mesh, scale })),
                ),
            );
        }
        if (kind === "sphere" || kind === "mixed") {
            const child = { center: [1, -3, 2] as Point, radius: 0.7 };
            compound.spheres = [child];
            expected.push(
                shapeMesh(
                    world,
                    definition({
                        kind: ShapeKind.Sphere,
                        sphereCenter: child.center,
                        radius: child.radius,
                    }),
                ),
            );
        }
        const geometry = world.resource(Compounds).add(compound);
        const actual = shapeMesh(
            world,
            definition({
                kind: ShapeKind.Compound,
                geometry,
                scale: [9, 8, 7],
                hullPosition: [100, 100, 100],
                enableHullTransform: 0,
            }),
        );
        expect(actual.vertices.length).toBe(
            expected.reduce((sum, g) => sum + g.vertices.length, 0),
        );
        const indices: number[] = [];
        let offset = 0;
        for (const child of expected) {
            for (let i = 0; i < child.vertices.length; i++)
                expect(actual.vertices[offset * 8 + i]!).toBeCloseTo(child.vertices[i]!, 5);
            indices.push(...Array.from(child.indices, (i) => i + offset));
            offset += child.vertices.length / 8;
        }
        expect(actual.indices).toEqual(new Uint32Array(indices));
    });
}
