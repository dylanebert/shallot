import { afterAll, beforeAll, expect, test } from "bun:test";
import { runInNewContext } from "node:vm";
import * as d from "typegpu/data";
import { World } from "../../engine";
import { fakeDevice, fakeGpuWorld } from "../../engine/runtime/device.fixture";
import { type Mesh, type MeshData, Meshes, type MeshHandle, MeshInstance } from "./index";
import { flushMeshes, meshBounds, meshResourcesKey } from "./mesh";
import { type FakeBuffer, fakeMeshes } from "./mesh.fixture";
import { cube } from "./primitives";
import { encodePos, encodeUv, MeshQuant, posQuantPackWgsl } from "./vertex";

// WebGPU's own values, which Bun has only once a device is set up.
const STORAGE = 128;
const INDIRECT = 256;
const installed = Object.getOwnPropertyDescriptor(globalThis, "GPUBufferUsage");
beforeAll(() => {
    Object.defineProperty(globalThis, "GPUBufferUsage", {
        configurable: true,
        value: { STORAGE, INDIRECT },
    });
});
afterAll(() => {
    if (installed) Object.defineProperty(globalThis, "GPUBufferUsage", installed);
    else Reflect.deleteProperty(globalThis, "GPUBufferUsage");
});

const data = (extra: Partial<MeshData> = {}): MeshData => ({
    name: "slab",
    vertices: new Float32Array(24),
    indices: new Uint32Array([0, 1, 2]),
    ...extra,
});
const gpuMesh = (extra: Partial<Mesh> = {}) =>
    ({ name: "gpu", vertices: {}, indices: {}, indexBase: 0, indexCount: 3, ...extra }) as Mesh;

test("a mesh that cannot be drawn is refused by what is wrong with it, and takes no handle", () => {
    const { world } = fakeMeshes(fakeGpuWorld(fakeDevice().device));
    const meshes = world.resource(Meshes);
    const counter = (size: number, usage = STORAGE) => ({ size, usage }) as unknown as GPUBuffer;
    const counted = (buffer: GPUBuffer, offset?: number) =>
        gpuMesh({ indirectIndexCount: { buffer, offset } });
    const indirect =
        "mesh gpu: indirectIndexCount requires a STORAGE buffer and a finite, aligned in-range u32 byte offset";
    for (const [mesh, message] of [
        [
            data({ vertices: new Float32Array(9) }),
            'mesh "slab": vertices length 9 is not a multiple of 8 (one Vertex = posU + normalV)',
        ],
        [data({ uv1: new Float32Array(1) }), 'mesh "slab": stream "uv1" has 1 floats; expected 6'],
        [
            data({ tangent: new Float32Array(9) }),
            'mesh "slab": stream "tangent" has 9 floats; expected 12',
        ],
        [
            data({ color: new Float32Array(9) }),
            'mesh "slab": stream "color" has 9 floats; expected 12',
        ],
        [
            data({ attributes: { at: { element: d.vec3f, data: new Float32Array(9) } } }),
            'mesh "slab": attribute "at" has 36 bytes; expected 48 (storage stride 16)',
        ],
        [counted(counter(16, INDIRECT)), indirect],
        [counted(counter(16), 2), indirect],
        [counted(counter(16), -4), indirect],
        [counted(counter(16), Number.NaN), indirect],
        [counted(counter(16), 16), indirect],
        [counted(counter(3)), indirect],
    ] as const) {
        expect(() => meshes.add(mesh as MeshData), message).toThrow(new Error(message));
        expect(meshes.size).toBe(1);
    }
    meshes.add(counted(counter(16), 12));
    meshes.add(counted(counter(4)));
    world.dispose();
});

test("typed arrays of any realm are refused before MeshPlugin initializes, and without a device", () => {
    const foreign = runInNewContext("new Float32Array(source)", { source: [...cube().vertices] });
    expect(foreign instanceof Float32Array).toBe(false);
    const world = new World();
    const meshes = world.resource(Meshes);
    for (const vertices of [cube().vertices, foreign])
        expect(() => meshes.add(data({ vertices }))).toThrow(
            new Error(
                'mesh "slab": Meshes.add needs MeshPlugin initialized; add from a plugin\'s initialize or later, not AppConfig.setup',
            ),
        );
    expect(meshes.size).toBe(0);
    world.dispose();
    const { world: built } = fakeMeshes(fakeGpuWorld(fakeDevice().device));
    Object.assign(built.gpu, { device: undefined });
    expect(() => built.resource(Meshes).add(data())).toThrow(
        new Error('mesh "slab": Meshes.add needs a GPU device'),
    );
    built.dispose();
});

test("steady turnover keeps one dense row past a generation wrap, and a removed mesh comes back whole", () => {
    const world = new World();
    const meshes = world.resource(Meshes);
    const mesh = gpuMesh();
    let handle = meshes.add(mesh);
    for (let i = 0; i < 2049; i++) {
        expect(meshes.remove(handle)).toBe(mesh);
        handle = meshes.add(mesh);
    }
    const registry = world.resource(meshResourcesKey).meshes;
    expect(registry.capacity).toBe(1);
    expect([registry.index(handle), registry.handleAt(0)]).toEqual([0, handle]);
    meshes.clear();
    expect([registry.index(handle), registry.handleAt(0)]).toEqual([undefined, undefined]);
    expect(registry.capacity).toBe(1);
    world.dispose();
});

test("a mesh's bounds reach its farthest vertex from the middle of its box", () => {
    const at = (...points: [number, number, number][]) =>
        new Float32Array(points.flatMap(([x, y, z]) => [x, y, z, 9, 9, 9, 9, 9]));
    for (const [vertices, want] of [
        [at(), [0, 0, 0, 0]],
        [at([1, 2, 3]), [1, 2, 3, 0]],
        [at([0, 0, 0], [6, 0, 0], [0, 8, 0]), [3, 4, 0, 5]],
        [at([-1, -1, -1], [1, 1, 1], [0, 0, 0]), [0, 0, 0, Math.sqrt(3)]],
    ] as const)
        expect(meshBounds(vertices)).toEqual([...want]);
});

test("a packed vertex takes the nearest step of its mesh's stored extent", () => {
    const { world } = fakeMeshes(fakeGpuWorld(fakeDevice().device));
    const meshes = world.resource(Meshes);
    const cases = [
        // MetalRoughSpheres, Spheres.004/Primitive0: normalization must use the stored f32 extent.
        [0.03436123952269554, 0.1278132051229477, 0.03826630115509033],
        // Rounding the normalized input before packing selects 4104 instead of the nearest 4105.
        [-0.25, 1.75, -0.12473868578672409],
        // Normalizing by the unrounded extent selects 56351 instead of the nearest 56350.
        [0.062484145164489746, 3.279439687728882, 2.82859468460083],
    ].map((values) => ({
        values,
        handle: meshes.add(
            data({
                vertices: new Float32Array(values.flatMap((v) => [v, v, v, v, 0, 0, 1, v])),
            }),
        ),
    }));
    flushMeshes(world);
    for (const { values, handle } of cases) {
        const mesh = meshes.get(handle)!;
        const read = (buffer: unknown) => (buffer as FakeBuffer).bytes;
        const main = new Uint32Array(read(mesh.vertices));
        const base = new Uint32Array(read(mesh.indices))[mesh.indexBase]!;
        const quant = new Float32Array(read(mesh.quant), (main[base * 4 + 1]! >>> 16) * 48, 10);
        for (const [i, value] of values.entries()) {
            const [xy, z, , uv] = main.subarray((base + i) * 4, (base + i + 1) * 4);
            const codes = [xy! & 65535, xy! >>> 16, z! & 65535, uv! & 65535, uv! >>> 16];
            for (const [axis, [offset, extent]] of [
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 8],
                [7, 9],
            ].entries())
                expect(codes[axis], `${value} on lane ${axis}`).toBe(
                    Math.round(((Math.fround(value) - quant[offset!]!) / quant[extent!]!) * 65535),
                );
        }
    }
    world.dispose();
});

test("a GPU producer's encoder writes the words the packer does, and a flat axis as zero", () => {
    const { world } = fakeMeshes(fakeGpuWorld(fakeDevice().device));
    const meshes = world.resource(Meshes);
    const points = [
        [-2, 7, 1, 0.25, 0.5],
        [3.3, 7, 4.7, 0.75, -1.5],
        [0.123, 7, 2.9, 0.3, -0.2],
    ] as const;
    const handle = meshes.add(
        data({
            vertices: new Float32Array(
                points.flatMap(([x, y, z, u, v]) => [x, y, z, u, 0, 0, 1, v]),
            ),
        }),
    );
    flushMeshes(world);
    const mesh = meshes.get(handle)!;
    const main = new Uint32Array((mesh.vertices as unknown as FakeBuffer).bytes);
    const base = new Uint32Array((mesh.indices as unknown as FakeBuffer).bytes)[mesh.indexBase]!;
    // The built-in cube took the family's first row.
    const q = new Float32Array((mesh.quant as unknown as FakeBuffer).bytes, 48, 10);
    const [x, y, z, u, width, height, depth, v, across, down] = q as unknown as number[];
    const quant = MeshQuant({
        posOffset: d.vec4f(x!, y!, z!, u!),
        posScale: d.vec4f(width!, height!, depth!, v!),
        uvScale: d.vec2f(across!, down!),
        streams: 0,
    });
    for (const [i, [px, py, pz, pu, pv]] of points.entries()) {
        const at = (base + i) * 4;
        expect([...encodePos(d.vec3f(px, py, pz), 1, quant)]).toEqual([...main.slice(at, at + 2)]);
        expect(encodeUv(d.vec2f(pu, pv), quant)).toBe(main[at + 3]!);
    }
    // Off a flat axis there is still only its one step.
    expect(encodePos(d.vec3f(-2, 9, 1), 1, quant).x).toBe(0);
    const text = posQuantPackWgsl();
    for (const name of ["encodePos", "encodeUv"]) expect(text).toContain(`fn ${name}(`);
    expect(text).not.toContain("struct MeshQuant");
    world.dispose();
});

test("an entity given no mesh draws the built-in cube, culled by its own bounds", () => {
    const { world } = fakeMeshes(fakeGpuWorld(fakeDevice().device));
    world.registry.register(MeshInstance);
    const eid = world.create();
    world.add(eid, MeshInstance);
    const { mesh, cullBounds } = world.storage(MeshInstance);
    expect(world.resource(Meshes).get(mesh.get(eid) as MeshHandle)!.name).toBe("cube");
    expect([...cullBounds.read(eid, new Float32Array(4))]).toEqual([0, 0, 0, -1]);
    world.dispose();
});
