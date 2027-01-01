import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { type MeshData, Meshes, MeshPlugin } from "./index";
import { clearMeshes, flushMeshes } from "./mesh";

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [MeshPlugin] }]);

test("a device takes each family's buffers, an empty one's too, reads back what was added and has them destroyed by a clear", async () => {
    const { world } = subjects()[0]!;
    const meshes = world.resource(Meshes);
    clearMeshes(world);
    world.gpu.device.pushErrorScope("validation");
    const vertices = new Float32Array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0]);
    const add = (extra: Partial<MeshData> = {}) =>
        meshes.add({ name: "mesh", vertices, indices: new Uint32Array([0, 1]), ...extra });
    const attributes = (first: number) => ({
        weight: { element: d.f32, data: new Float32Array([first, first + 1]) },
        offset: { element: d.vec3f, data: Float32Array.from({ length: 8 }, (_, i) => first + i) },
    });
    const handles = {
        plain: add(),
        empty: add({
            vertices: new Float32Array(0),
            indices: new Uint32Array(0),
            uv1: new Float32Array(0),
        }),
        first: add({ attributes: attributes(1) }),
        second: add({ attributes: attributes(3) }),
        colored: add({ color: new Float32Array(8).fill(1) }),
    };
    flushMeshes(world);
    const mesh = (name: keyof typeof handles) => meshes.get(handles[name])!;
    expect(mesh("first").vertices).toBe(mesh("second").vertices);
    expect(mesh("plain").vertices).not.toBe(mesh("first").vertices);
    expect(await mesh("second").indices.read()).toEqual([0, 1, 2, 3]);
    expect(await mesh("first").attributes!.weight!.read()).toEqual([1, 2, 3, 4]);
    const offsets = (await mesh("first").attributes!.offset!.read()) as d.v3f[];
    expect(offsets.map(({ x, y, z }) => [x, y, z])).toEqual([
        [1, 2, 3],
        [5, 6, 7],
        [3, 4, 5],
        [7, 8, 9],
    ]);
    // The appended colors follow the two base vertices, on the family's next vec4u.
    const [, , colors] = await mesh("colored").vertices.read();
    expect([...colors!]).toEqual([0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff]);
    expect((await mesh("colored").quant!.read())[0]!.streams).toBe(2);
    expect(mesh("empty").indexCount).toBe(0);
    const buffers = Object.keys(handles).flatMap((name) => {
        const { vertices, position, quant, indices, attributes } = mesh(name as "plain");
        return [vertices, position!, quant!, indices, ...Object.values(attributes ?? {})];
    });
    await world.gpu.device.queue.onSubmittedWorkDone();
    expect(buffers.some(({ destroyed }) => destroyed)).toBe(false);
    clearMeshes(world);
    expect(buffers.every(({ destroyed }) => destroyed)).toBe(true);
    expect(await world.gpu.device.popErrorScope()).toBeNull();
});
