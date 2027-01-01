import { expect, test } from "bun:test";

import * as d from "typegpu/data";
import { randomFrom } from "../../../scripts/random.fixture";
import { fakeDevice, fakeGpuWorld } from "../../engine/runtime/device.fixture";
import { octDecodeNormal } from "../../engine/utils";
import { type Mesh, type MeshData, Meshes, type MeshHandle, MeshPlugin } from "./index";
import { defaultMeshHandle, meshBounds, meshResourcesKey, PrepareMeshesSystem } from "./mesh";
import { FakeBuffer, fakeMeshes } from "./mesh.fixture";
import { cube } from "./primitives";
import {
    decodeColor,
    decodePos,
    decodeTangent,
    decodeUv,
    decodeUv1,
    MeshQuant,
    meshIdOf,
} from "./vertex";

const bytesOf = (buffer: unknown) => (buffer as FakeBuffer).bytes;
const words = (buffer: unknown) => new Uint32Array(bytesOf(buffer));
const floats = (buffer: unknown) => new Float32Array(bytesOf(buffer));

/** Floats from one vertex's element to the next. */
const strideOf = (element: d.AnyWgslData) => d.sizeOf(d.arrayOf(element, 1)) / 4;

/** What a packed mesh's GPU streams hold for each of its corners, decoded as the shaders do. */
function decode(mesh: Mesh, attributes: NonNullable<MeshData["attributes"]>) {
    const main = words(mesh.vertices);
    const position = words(mesh.position);
    const quant = floats(mesh.quant);
    const header = words(mesh.quant);
    const { uv1, tangent, color } = mesh.streams ?? {};
    const width = (uv1 ? 2 : 0) + (tangent ? 1 : 0) + (color ? 2 : 0);
    const indices = words(mesh.indices).subarray(mesh.indexBase, mesh.indexBase + mesh.indexCount);
    return [...indices].map((vertex) => {
        const [xy, zm, normal, uv] = main.subarray(vertex * 4, vertex * 4 + 4) as unknown as [
            number,
            number,
            number,
            number,
        ];
        expect([...position.subarray(vertex * 2, vertex * 2 + 2)]).toEqual([xy, zm]);
        const row = meshIdOf(zm) * 12;
        const [x, y, z, u, wide, height, depth, v, across, down] = quant.subarray(row, row + 10);
        const q = MeshQuant({
            posOffset: d.vec4f(x!, y!, z!, u!),
            posScale: d.vec4f(wide!, height!, depth!, v!),
            uvScale: d.vec2f(across!, down!),
            streams: header[row + 10]!,
        });
        const n = octDecodeNormal(normal);
        let next = q.streams * 4 + vertex * width;
        const corner: Record<string, number[]> = {
            position: [...decodePos(xy, zm, q)],
            uv: [...decodeUv(uv, q)],
            normal: [n.x, n.y, n.z],
        };
        if (uv1) corner.uv1 = [...decodeUv1(d.vec2u(main[next++]!, main[next++]!))];
        if (tangent) corner.tangent = [...decodeTangent(main[next++]!)];
        if (color) corner.color = [...decodeColor(d.vec2u(main[next++]!, main[next++]!))];
        for (const [name, { element }] of Object.entries(attributes)) {
            const stride = strideOf(element);
            corner[name] = [
                ...floats(mesh.attributes![name]).subarray(vertex * stride, (vertex + 1) * stride),
            ];
        }
        return corner;
    });
}

/** The same of the data it was added with. */
function corners(data: MeshData) {
    return [...data.indices].map((vertex) => {
        const v = data.vertices.subarray(vertex * 8, vertex * 8 + 8) as unknown as number[];
        const corner: Record<string, number[]> = {
            position: [v[0]!, v[1]!, v[2]!],
            uv: [v[3]!, v[7]!],
            normal: [v[4]!, v[5]!, v[6]!],
        };
        for (const [name, lanes] of [
            ["uv1", 2],
            ["tangent", 4],
            ["color", 4],
        ] as const)
            if (data[name]) corner[name] = [...data[name].subarray(vertex * lanes).slice(0, lanes)];
        for (const [name, { element, data: bytes }] of Object.entries(data.attributes ?? {})) {
            const stride = strideOf(element);
            const values = bytes as Float32Array;
            corner[name] = [...values.subarray(vertex * stride, (vertex + 1) * stride)];
        }
        return corner;
    });
}

function expectCorners(mesh: Mesh, data: MeshData, label: () => string): void {
    const want = corners(data);
    const got = decode(mesh, data.attributes ?? {});
    // Each lane lands on the nearest of 65536 steps across its own mesh.
    const near = want.every((corner, i) =>
        Object.entries(corner).every(([name, values]) => {
            const lanes = got[i]?.[name];
            const exact = name === "uv1" || name in (data.attributes ?? {});
            const bound = exact ? 0 : name === "position" || name === "uv" ? 9e-5 : 5e-4;
            return (
                lanes?.length === values.length &&
                values.every((value, lane) => Math.abs(value - lanes[lane]!) <= bound)
            );
        }),
    );
    if (!near || got.length !== want.length) expect(got, label()).toEqual(want);
}

test("over generated orders, each mesh draws what it was added with, from its own family, until it is removed or cleared", () => {
    for (let seed = 1; seed <= 40; seed++) {
        const draw = randomFrom(seed);
        const log: string[] = [];
        const label = () => `seed ${seed}, after ${log.slice(-14).join(", ")}`;
        const { world, buffers } = fakeMeshes(fakeGpuWorld(fakeDevice().device));
        const meshes = world.resource(Meshes);
        type Entry = { data?: MeshData; mesh?: Mesh; packed: boolean };
        const builtIn = (): [MeshHandle, Entry] => [
            defaultMeshHandle(world),
            { data: { name: "cube", ...cube() }, packed: false },
        ];
        let model = new Map<MeshHandle, Entry>([builtIn()]);
        const seen = new Set<MeshHandle>(model.keys());
        const foreign: FakeBuffer[] = [];
        /** Values within 5 of 0, on no particular step. */
        const values = (count: number) =>
            Float32Array.from({ length: count }, () => (draw(1001) - 500) / 100.3);
        const typed = (): MeshData => {
            const count = draw(5);
            const vertices = values(count * 8);
            for (let v = 0; v < count; v++) {
                const axis = draw(3);
                for (let lane = 0; lane < 3; lane++)
                    vertices[v * 8 + 4 + lane] = lane === axis ? (draw(2) ? 1 : -1) : 0;
            }
            const indices = Uint32Array.from({ length: count ? draw(3) * 3 : 0 }, () =>
                draw(count),
            );
            const streams = draw(3) ? 0 : draw(8);
            const named = draw(3) ? 0 : draw(3);
            return {
                name: "same",
                vertices,
                indices,
                ...(streams & 1 && { uv1: values(count * 2) }),
                ...(streams & 2 && {
                    tangent: Float32Array.from(
                        Array.from({ length: count }, () =>
                            draw(2) ? [1, 0, 0, 1] : [0, 0, -1, -1],
                        ).flat(),
                    ),
                }),
                ...(streams & 4 && {
                    color: Float32Array.from({ length: count * 4 }, () => draw(65536) / 65535),
                }),
                ...(named && {
                    attributes: {
                        weight: draw(3)
                            ? { element: d.f32, data: values(count) }
                            : { element: d.vec2f, data: values(count * 2) },
                        ...(named === 2 && {
                            offset: { element: d.vec3f, data: values(count * 4) },
                        }),
                    },
                }),
            };
        };
        for (let step = 0; step < 50; step++) {
            const action = draw(14);
            const some = [...seen][draw(seen.size)]!;
            if (action < 6) {
                const data = typed();
                const handle = meshes.add(data);
                log.push(`add ${handle} with ${Object.keys(data).slice(3)}`);
                expect(model.has(handle), label()).toBe(false);
                model.set(handle, { data, packed: false });
                seen.add(handle);
            } else if (action === 6) {
                const buffer = new FakeBuffer(16);
                foreign.push(buffer);
                const mesh = {
                    name: "gpu",
                    vertices: buffer,
                    indices: buffer,
                    indexBase: 0,
                    indexCount: 3,
                } as unknown as Mesh;
                const handle = meshes.add(mesh);
                log.push(`add ${handle} from the GPU`);
                model.set(handle, { mesh, packed: true });
                seen.add(handle);
            } else if (action < 9) {
                log.push(`remove ${some}`);
                const live = model.has(some);
                expect(meshes.remove(some) !== undefined, label()).toBe(live);
                model.delete(some);
            } else if (action === 9) {
                log.push("remove while visiting");
                const visited: MeshHandle[] = [];
                const want = [...model.keys()];
                for (const [handle] of meshes.entries()) {
                    visited.push(handle);
                    if (draw(2) && meshes.remove(handle)) model.delete(handle);
                }
                expect(visited, label()).toEqual(want);
            } else if (action === 10 && draw(3) === 0) {
                const all = draw(2) === 1;
                log.push(all ? "initialize again" : "clear");
                if (all) {
                    MeshPlugin.initialize!(world);
                    expect(buffers.filter(({ destroyed }) => !destroyed).length, label()).toBe(2);
                    model = new Map([builtIn()]);
                    seen.add(defaultMeshHandle(world));
                } else {
                    meshes.clear();
                    model.clear();
                }
            } else {
                log.push("draw");
                const { version } = world.resource(meshResourcesKey).meshes;
                const staged = [...model.values()].filter(({ packed }) => !packed).length;
                PrepareMeshesSystem.update!(world);
                for (const entry of model.values()) entry.packed = true;
                expect(world.resource(meshResourcesKey).meshes.version - version, label()).toBe(
                    staged,
                );
            }
            for (const handle of seen) {
                const entry = model.get(handle);
                const mesh = meshes.get(handle);
                expect(meshes.has(handle), label()).toBe(!!entry);
                expect(!!mesh, label()).toBe(!!entry);
                if (!entry || !mesh) continue;
                if (entry.mesh) {
                    expect(mesh, label()).toBe(entry.mesh);
                    continue;
                }
                expect(mesh.pending, label()).toBe(entry.packed ? undefined : true);
                expect(mesh.bounds, label()).toEqual(meshBounds(entry.data!.vertices));
                if (!entry.packed) continue;
                expect((mesh.vertices as unknown as FakeBuffer).destroyed, label()).toBe(false);
                expectCorners(mesh, entry.data!, label);
            }
            expect([...meshes.entries()], label()).toEqual(
                [...model.keys()].map((handle) => [handle, meshes.get(handle)!]),
            );
            expect([...meshes], label()).toEqual([...meshes.values()]);
            expect(meshes.size, label()).toBe(model.size);
            expect(
                foreign.some(({ destroyed }) => destroyed),
                label(),
            ).toBe(false);
        }
        world.dispose();
    }
});
