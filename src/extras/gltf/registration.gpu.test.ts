import { afterEach, beforeEach, expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { MeshPlugin } from "../../core/mesh";
import { Images } from "../../core/rendering";
import { DataImages } from "../../core/rendering/image";
import { Transform } from "../../core/transform";
import { type App, World } from "../../engine";
import { openGpuApp } from "../../project/testing-gpu";
import { AlphaMode, Materials, StandardMaterial } from "../../standard/rendering";
import { bakeGltfAnimation } from "./bake";
import type { GltfJson } from "./gltf";
import { morphFixtureUrl } from "./morph.fixture";
import {
    clearGltfLeaderPose,
    loadGltfScene,
    poseGltfScene,
    setGltfLeaderPose,
    spawnGltfScene,
} from "./scene";

setDefaultTimeout(TIMEOUT.gpu);
/** Meshes register on a device; nothing here draws, so no renderer is composed. */
let app: App;
let world: World;
beforeEach(async () => {
    app = await openGpuApp({ defaults: false, plugins: [MeshPlugin] });
    world = app.world;
}, TIMEOUT.startup);
afterEach(() => app.dispose());

const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 2, 0]);
function triangle(rest: Partial<GltfJson>): string {
    return morphFixtureUrl({
        buffers: [
            {
                uri: `data:application/octet-stream;base64,${Buffer.from(positions.buffer).toString("base64")}`,
                byteLength: 36,
            },
        ],
        bufferViews: [{ buffer: 0, byteLength: 36 }],
        accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: "VEC3" }],
        meshes: [{ primitives: [{ attributes: { POSITION: 0 }, material: 0 }] }],
        nodes: [{ mesh: 0 }],
        ...rest,
    });
}

test("a material carries every factor, channel and transform; color and data roles register apart and a repeated texture once", async () => {
    const transform = (x: number) => ({
        offset: [x, 0] as [number, number],
        rotation: x,
        scale: [1, x] as [number, number],
    });
    const info = (index: number, x: number) => ({
        index,
        texCoord: 1,
        // biome-ignore lint/style/useNamingConvention: glTF owns its extension names.
        extensions: { KHR_texture_transform: transform(x) },
    });
    const add = spyOn(world.resource(Materials), "add");
    const progress: number[] = [];
    const url = triangle({
        accessors: [
            { bufferView: 0, componentType: 5126, count: 3, type: "VEC3" },
            { componentType: 5126, count: 3, type: "VEC2" },
        ],
        meshes: [{ primitives: [{ attributes: { POSITION: 0, TEXCOORD_0: 1 }, material: 0 }] }],
        materials: [
            {
                pbrMetallicRoughness: {
                    baseColorFactor: [0.1, 0.2, 0.3, 0.4],
                    baseColorTexture: info(0, 0.1),
                    metallicFactor: 0.6,
                    roughnessFactor: 0.7,
                    metallicRoughnessTexture: info(1, 0.2),
                },
                normalTexture: { index: 0, scale: 0.8 },
                occlusionTexture: { ...info(1, 0.4), strength: 0.9 },
                emissiveTexture: info(1, 0.5),
                emissiveFactor: [0.5, 0.25, 1],
            },
        ],
        textures: [{ source: 0, sampler: 0 }, { source: 1 }],
        samplers: [{ wrapS: 33071, magFilter: 9728 }],
        images: [{ uri: "https://example.test/a.png" }, { bufferView: 0, mimeType: "image/png" }],
    });
    const gltf = await loadGltfScene(world, url, (value) => progress.push(value));
    expect(gltf.primitives).toHaveLength(1);
    expect(progress).toEqual([0, 0.5, 1]);
    const [color, data] = [Images, DataImages].map((role) => [...world.resource(role)]);
    expect(color.map(({ source }) => (typeof source === "string" ? source : "blob"))).toEqual([
        "https://example.test/a.png",
        "blob",
    ]);
    expect(data.map(({ source }) => (typeof source === "string" ? source : "blob"))).toEqual([
        "https://example.test/a.png",
        "blob",
    ]);
    expect(color[0].sampler).toEqual([0, 1, 0, 3]);
    const blob = color[1].source as Blob;
    expect(blob.type).toBe("image/png");
    expect(await blob.arrayBuffer()).toEqual(positions.buffer);
    expect(add.mock.calls[0][0]).toEqual(
        StandardMaterial({
            baseColor: [0.1, 0.2, 0.3, 0.4],
            baseColorTexture: 0,
            baseColorChannel: 1,
            baseColorTransform: transform(0.1),
            normalMapTexture: 0,
            normalMapScale: 0.8,
            metallicRoughnessTexture: 1,
            metallicRoughnessChannel: 1,
            metallicRoughnessTransform: transform(0.2),
            occlusionTexture: 1,
            occlusionChannel: 1,
            occlusionTransform: transform(0.4),
            occlusionStrength: 0.9,
            emissiveTexture: 1,
            emissiveChannel: 1,
            emissiveTransform: transform(0.5),
            metallic: 0.6,
            perceptualRoughness: 0.7,
            emissive: [0.5, 0.25, 1],
        }),
    );
});

test("cull and alpha follow the material; mirrored nodes share one inverted copy, except where both faces draw, and a primitive naming no material takes the default", async () => {
    const add = spyOn(world.resource(Materials), "add");
    const primitive = { attributes: { POSITION: 0 } };
    const gltf = await loadGltfScene(
        world,
        triangle({
            meshes: [
                {
                    primitives: [
                        { ...primitive, material: 0 },
                        { ...primitive, material: 1 },
                    ],
                },
                { primitives: [{ ...primitive, material: 2 }, primitive, primitive] },
            ],
            materials: [
                { alphaMode: "MASK", alphaCutoff: 0.3 },
                { alphaMode: "BLEND", doubleSided: true },
                { alphaMode: "OPAQUE" },
            ],
            nodes: [
                { mesh: 0 },
                { mesh: 1 },
                { mesh: 0, scale: [-1, 1, 1] },
                { mesh: 0, scale: [1, 1, -1] },
                { mesh: 1, scale: [1, -1, 1] },
                { mesh: 1, scale: [-1, -1, 1] },
            ],
        }),
    );
    const options = new Map(add.mock.results.map(({ value }, i) => [value, add.mock.calls[i][1]!]));
    const drawn: unknown[] = gltf.primitives.flatMap(({ material }) => {
        const { cullMode, alphaMode } = options.get(material)!;
        return [cullMode, alphaMode];
    });
    const mask = AlphaMode.Mask(0.3);
    const [blend, opaque] = [AlphaMode.Blend, AlphaMode.Opaque];
    const flat = ["back", mask, "none", blend, "back", opaque, "back", opaque, "back", opaque];
    const mirrored = flat.map((value) => (value === "back" ? "front" : value));
    // In node order: both meshes, the first mirrored on x and on z, the second on y and on x and y.
    expect(drawn).toEqual([
        ...flat,
        ...mirrored.slice(0, 4),
        ...mirrored.slice(0, 4),
        ...mirrored.slice(4),
        ...flat.slice(4),
    ]);
    const materials = gltf.primitives.map(({ material }) => material);
    expect(materials[7]).toBe(materials[5]);
    expect(materials[8]).toBe(materials[1]);
    expect(materials[4]).toBe(materials[3]);
    // Three materials and the default, and an inverted copy of each that culls.
    expect(add).toHaveBeenCalledTimes(7);
    expect(add.mock.calls.at(-1)![0]).toEqual(
        StandardMaterial({ metallic: 1, perceptualRoughness: 1 }),
    );
    expect(gltf.bounds).toEqual({ min: [-1, -2, 0], max: [1, 2, 0] });
});

test("a scene without primitives has empty bounds at its origin", async () => {
    const { bounds } = await loadGltfScene(world, morphFixtureUrl({ nodes: [{}] }));
    expect(bounds).toEqual({ min: [0, 0, 0], max: [0, 0, 0] });
});

test("every act on a spawn refuses another world", async () => {
    const other = new World();
    const gltf = await loadGltfScene(
        world,
        triangle({ meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }] }),
    );
    const [a, b] = [spawnGltfScene(world, gltf), spawnGltfScene(world, gltf)];
    const rest = { name: "rest", samplers: [], channels: [] };
    for (const act of [
        () => spawnGltfScene(other, gltf),
        () => poseGltfScene(other, a, rest, 0),
        () => setGltfLeaderPose(other, a, b),
        () => clearGltfLeaderPose(other, a),
        () => bakeGltfAnimation(other, gltf, rest, 1),
    ])
        expect(act).toThrow("glTF handle belongs to another world");
    other.dispose();
});

test("a pose that shears a placed part names its node and moves nothing", async () => {
    const gltf = await loadGltfScene(
        world,
        triangle({
            meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }],
            nodes: [{ mesh: 0 }, { name: "Parent", children: [2] }, { name: "Part", mesh: 0 }],
        }),
    );
    const instance = spawnGltfScene(world, gltf);
    const placed = () => instance.entities.map((eid) => world.get(eid, Transform));
    const before = placed();
    const key = (node: number, path: "translation" | "rotation" | "scale", output: number[]) => ({
        channel: { sampler: 0, node, path },
        sampler: {
            input: new Float32Array([0]),
            output: new Float32Array(output),
            interpolation: "LINEAR" as const,
        },
    });
    const keys = [
        key(0, "translation", [5, 0, 0]),
        key(1, "scale", [2, 1, 1]),
        key(2, "rotation", [0, 0, Math.sin(Math.PI / 8), Math.cos(Math.PI / 8)]),
    ];
    const clip = {
        name: "shear",
        channels: keys.map(({ channel }, sampler) => ({ ...channel, sampler })),
        samplers: keys.map(({ sampler }) => sampler),
    };
    expect(() => poseGltfScene(world, instance, clip, 0)).toThrow(/"Part".*shear/);
    expect(placed()).toEqual(before);
});

test("a clip that grows the kernel's memory still poses the instance that brought it", async () => {
    const gltf = await loadGltfScene(
        world,
        triangle({ meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }] }),
    );
    const instance = spawnGltfScene(world, gltf);
    const keys = 1_000_000;
    const clip = {
        name: "long",
        channels: [{ sampler: 0, node: 0, path: "translation" as const }],
        samplers: [
            {
                input: Float32Array.from({ length: keys }, (_, i) => i),
                output: Float32Array.from({ length: keys * 3 }, (_, i) => Math.floor(i / 3)),
                interpolation: "LINEAR" as const,
            },
        ],
    };
    poseGltfScene(world, instance, clip, 7);
    expect(world.get(instance.entities[0], Transform)!.translation).toEqual([7, 7, 7]);
    expect(instance.poses[0].translation).toEqual([7, 7, 7]);
});
