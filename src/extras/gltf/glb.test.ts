import { describe, expect, test } from "bun:test";
import { isGlb, parseGlb } from "./glb";
import { buildGlb } from "./glb.fixture";
import { type GltfJson, parseGltf } from "./gltf";

describe("parseGlb", () => {
    test("isGlb recognizes the magic and rejects a plain-JSON / too-short buffer", () => {
        expect(isGlb(buildGlb({ asset: { version: "2.0" } }))).toBe(true);
        expect(isGlb(new TextEncoder().encode('{"asset":{}}').buffer)).toBe(false);
        expect(isGlb(new ArrayBuffer(4))).toBe(false);
    });

    test("splits the JSON document and the BIN chunk", () => {
        const bin = new Uint8Array([1, 2, 3, 4, 5, 6]).buffer; // length 6 → padded to 8
        const { json, bin: out } = parseGlb(buildGlb({ asset: { version: "2.0" }, scene: 0 }, bin));
        expect(json.scene).toBe(0);
        // the BIN chunk includes the spec's trailing pad; the meaningful bytes round-trip
        expect(out).toBeDefined();
        expect([...new Uint8Array(out!).slice(0, 6)]).toEqual([1, 2, 3, 4, 5, 6]);
    });

    test("a JSON-only .glb (no geometry buffer) returns undefined bin", () => {
        const { json, bin } = parseGlb(buildGlb({ asset: { version: "2.0" }, nodes: [] }));
        expect(json.nodes).toEqual([]);
        expect(bin).toBeUndefined();
    });

    test("feeds parseGltf end-to-end: a buffer-0 BIN backs the geometry", () => {
        // one tight-packed triangle: 3 positions (VEC3 f32) then 3 ushort indices, all in buffer 0 (the BIN)
        const posLen = 9 * 4;
        const bin = new ArrayBuffer(posLen + 3 * 2);
        const dv = new DataView(bin);
        [1, 2, 3, 4, 5, 6, 7, 8, 9].forEach((v, i) => {
            dv.setFloat32(i * 4, v, true);
        });
        [0, 1, 2].forEach((v, i) => {
            dv.setUint16(posLen + i * 2, v, true);
        });
        const doc: GltfJson = {
            buffers: [{ byteLength: bin.byteLength }], // no uri — resolves to the BIN chunk
            bufferViews: [
                { buffer: 0, byteOffset: 0, byteLength: posLen },
                { buffer: 0, byteOffset: posLen, byteLength: 6 },
            ],
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
                { bufferView: 1, componentType: 5123, count: 3, type: "SCALAR" },
            ],
            meshes: [{ primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
            nodes: [{ mesh: 0 }],
            scenes: [{ nodes: [0] }],
        };

        const { json, bin: chunk } = parseGlb(buildGlb(doc, bin));
        const { meshes } = parseGltf(json, [chunk!]);
        expect(meshes).toHaveLength(1);
        // first vertex position survives the container round-trip
        expect([meshes[0].vertices[0], meshes[0].vertices[1], meshes[0].vertices[2]]).toEqual([
            1, 2, 3,
        ]);
        expect([...meshes[0].indices]).toEqual([0, 1, 2]);
    });

    test("rejects a bad magic and an unsupported version", () => {
        const bad = new ArrayBuffer(12);
        new DataView(bad).setUint32(0, 0xdeadbeef, true);
        expect(() => parseGlb(bad)).toThrow("bad magic");

        const v1 = buildGlb({ asset: { version: "1.0" } });
        new DataView(v1).setUint32(4, 1, true);
        expect(() => parseGlb(v1)).toThrow("version 1");
    });
});
