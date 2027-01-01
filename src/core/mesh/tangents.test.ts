import { expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { generateTangents } from "@dylanebert/shallot/mesh";
import * as d from "typegpu/data";
import records from "./fixtures/mikktspace.json";

function seam() {
    return {
        name: "mirrored seam",
        vertices: new Float32Array([
            0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, -1, 0, 0, 1, 0,
            0, 1, 0, 0, -1, 0, 0, 0, 0, 1, -1,
        ]),
        indices: new Uint32Array([0, 1, 2, 0, 3, 4]),
        uv1: new Float32Array([0, 0, 1, 0, 0, 1, -1, 0, 0, -1]),
        color: Float32Array.from({ length: 20 }, (_, i) => i / 20),
        attributes: { tag: { element: d.u32, data: new Uint32Array([0xffffffff, 1, 2, 3, 4]) } },
    };
}

test("MikkTSpace splits only the vertex whose mirrored corners disagree, duplicating every stream", async () => {
    const input = seam();
    const result = await generateTangents(input);
    expect(result.name).toBe(input.name);
    expect(result.indices).toEqual(new Uint32Array([0, 1, 2, 5, 3, 4]));
    expect(result.vertices.length).toBe(6 * 8);
    expect(result.vertices.subarray(0, 40)).toEqual(input.vertices);
    expect(result.vertices.subarray(40)).toEqual(input.vertices.subarray(0, 8));
    expect(result.uv1).toEqual(new Float32Array([...input.uv1, ...input.uv1.subarray(0, 2)]));
    expect(result.color).toEqual(new Float32Array([...input.color, ...input.color.subarray(0, 4)]));
    expect(new Uint32Array(result.attributes!.tag.data.buffer)).toEqual(
        new Uint32Array([0xffffffff, 1, 2, 3, 4, 0xffffffff]),
    );
    expect(result.tangent.subarray(0, 4)).toEqual(new Float32Array([1, 0, 0, -1]));
    expect(result.tangent.subarray(20, 24)).toEqual(new Float32Array([-1, 0, 0, 1]));
    expect(input.indices).toEqual(new Uint32Array([0, 1, 2, 0, 3, 4]));
    expect(input.vertices.length).toBe(40);
});

test("MikkTSpace uses UV_1 when selected and retains the original indices when corners agree", async () => {
    const input = seam();
    const result = await generateTangents(input, 1);
    expect(result.indices).toEqual(input.indices);
    expect(result.vertices).toEqual(input.vertices);
    expect(result.uv1).toEqual(input.uv1);
    expect(result.tangent.subarray(0, 4)).toEqual(new Float32Array([1, 0, 0, -1]));
    const again = await Promise.all([generateTangents(input, 1), generateTangents(input, 1)]);
    expect(again[0].tangent).toEqual(again[1].tangent);
});

test("malformed input is refused by what is wrong with it", async () => {
    const input = seam();
    const attribute = { tag: { element: d.u32, data: new Uint32Array(4) } };
    const at = (array: Float32Array, index: number, value: number) => {
        const copy = array.slice();
        copy[index] = value;
        return copy;
    };
    const shape = "generateTangents requires eight-f32 vertices and triangle indices";
    const finite = "generateTangents requires finite positions, normals and texture coordinates";
    for (const [edit, message, uvSet] of [
        [{ vertices: new Float32Array(9) }, shape],
        [{ indices: new Uint32Array([0]) }, shape],
        [{}, "generateTangents uvSet must be 0 or 1", 2],
        [{ uv1: undefined }, "generateTangents uvSet 1 requires uv1", 1],
        [
            { indices: new Uint32Array([0, 1, 5]) },
            "generateTangents index is outside the vertex array",
        ],
        [{ vertices: at(input.vertices, 0, Number.NaN) }, finite],
        [{ vertices: at(input.vertices, 39, Number.POSITIVE_INFINITY) }, finite],
        [{ uv1: at(input.uv1, 9, Number.NaN) }, finite, 1],
        [{ uv1: new Float32Array(1) }, "generateTangents uv1: wrong stream length"],
        [{ color: new Float32Array(1) }, "generateTangents color: wrong stream length"],
        [{ attributes: attribute }, "generateTangents tag: wrong stream length"],
    ] as const)
        await expect(
            generateTangents({ ...input, ...edit }, (uvSet ?? 0) as 0 | 1),
            message,
        ).rejects.toThrow(new Error(message));
    // A UV set that is not read may hold anything.
    await generateTangents({ ...input, uv1: at(input.uv1, 9, Number.NaN) });
});

test("every corner equals the pinned C MikkTSpace's bits, with glTF's handedness", async () => {
    const fixture = (file: string) =>
        readFileSync(resolve(import.meta.dir, "fixtures", file)).buffer as ArrayBuffer;
    for (const { name, file, corners } of records.records) {
        const input = fixture(file.replace(".bin", ".input.bin"));
        const [vertexCount, indexCount] = new Uint32Array(input, 0, 2) as unknown as [
            number,
            number,
        ];
        const vertices = new Float32Array(input, 8, vertexCount * 8);
        const indices = new Uint32Array(input, 8 + vertices.byteLength, indexCount);
        const result = await generateTangents({ name, vertices, indices });
        const bits = new Uint32Array(result.tangent.buffer);
        const got = new Uint32Array(indexCount * 4);
        result.indices.forEach((index, corner) => {
            got.set(bits.subarray(index * 4, index * 4 + 4), corner * 4);
        });
        expect(indexCount, name).toBe(corners);
        expect(Bun.deepEquals(got, new Uint32Array(fixture(file))), name).toBe(true);
        // These two are exported already split.
        if (name.startsWith("NormalTangent")) expect(result.indices, name).toEqual(indices);
    }
});
