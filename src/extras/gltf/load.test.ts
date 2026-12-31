import { expect, test } from "bun:test";
import { buildGlb } from "./glb.fixture";
import type { GltfJson } from "./gltf";
import { loadGltf } from "./load";

const triangle = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]).buffer;
const json = (buffers: GltfJson["buffers"]): GltfJson => ({
    buffers,
    bufferViews: [{ buffer: buffers!.length - 1, byteLength: 36 }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3" }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
    images: [{ uri: "maps/color.png?v=1" }, { bufferView: 0 }],
});
/** Serves `files` by URL and 404 otherwise. */
const serve = (files: Record<string, BodyInit>) =>
    (async (url: URL | string) => {
        const body = files[String(url)];
        return new Response(body ?? "", { status: body === undefined ? 404 : 200 });
    }) as typeof fetch;
const url = "https://example.test/models/a.gltf";

test("buffers and images resolve against the asset's URL; an embedded image keeps its bytes", async () => {
    const scene = await loadGltf(
        url,
        serve({
            [url]: JSON.stringify(json([{ uri: "../bin/a.bin", byteLength: 36 }])),
            "https://example.test/bin/a.bin": triangle,
        }),
    );
    expect(scene.meshes[0].vertices.subarray(8, 11)).toEqual(new Float32Array([1, 0, 0]));
    expect(scene.images[0].uri).toBe("https://example.test/models/maps/color.png?v=1");
    expect(scene.images[1]).toEqual({ mimeType: undefined, bytes: new Uint8Array(triangle) });
});

test("a GLB's first buffer takes the BIN chunk", async () => {
    const scene = await loadGltf(
        url,
        serve({ [url]: buildGlb(json([{ byteLength: 36 }]), triangle) }),
    );
    expect(scene.meshes[0].vertices.subarray(8, 11)).toEqual(new Float32Array([1, 0, 0]));
});

test("a missing asset or buffer, and a buffer with no source, refuse by name", async () => {
    await expect(loadGltf(url, serve({}))).rejects.toThrow(`glTF load failed: ${url} (404)`);
    const load = (body: BodyInit) => loadGltf(url, serve({ [url]: body }));
    await expect(load(JSON.stringify(json([{ uri: "a.bin", byteLength: 36 }])))).rejects.toThrow(
        "glTF buffer load failed: a.bin (404)",
    );
    await expect(load(JSON.stringify(json([{ byteLength: 36 }])))).rejects.toThrow(
        "glTF buffer 0 has no URI or BIN chunk",
    );
    // Only the first buffer may refer to the BIN chunk (GLB-stored Buffer).
    const second = json([{ byteLength: 36 }, { byteLength: 36 }]);
    await expect(load(buildGlb(second, triangle))).rejects.toThrow(
        "glTF buffer 1 has no URI or BIN chunk",
    );
});
