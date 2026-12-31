import { decodeDracoPrimitives } from "./draco-primitives";
import { isGlb, parseGlb } from "./glb";
import {
    type GltfJson,
    type GltfScene,
    generateSceneTangents,
    parseGltf,
    validateAsset,
} from "./gltf";
import { decodeMeshoptViews, meshoptFallbacks } from "./meshopt";

/** Reads a glTF or GLB URL and resolves external and data-URI buffers with the supplied fetch.
 * Generates missing normal-texture tangents using that texture's coordinate set.
 * Decodes KHR_draco_mesh_compression primitives, importing the decoder only when one is present.
 * Image sources are returned without decoding; loading performs no GPU work.
 */
export async function loadGltf(url: string | URL, read: typeof fetch = fetch): Promise<GltfScene> {
    const { base, json, buffers } = await resolveGltf(url, read);
    const scene = parseGltf(json, buffers);
    await generateSceneTangents(scene, json, buffers);
    scene.images = scene.images.map((image) =>
        image.uri ? { ...image, uri: new URL(image.uri, base).href } : image,
    );
    return scene;
}

/** Fetches a glTF's buffers and decodes its compressed views and primitives, ready for parseGltf. */
export async function resolveGltf(url: string | URL, read: typeof fetch) {
    const base = new URL(url);
    const response = await read(base);
    if (!response.ok) throw new Error(`glTF load failed: ${base} (${response.status})`);
    const bytes = await response.arrayBuffer();
    const { json, bin } = isGlb(bytes)
        ? parseGlb(bytes)
        : { json: JSON.parse(new TextDecoder().decode(bytes)) as GltfJson, bin: undefined };
    validateAsset(json);
    const fallback = meshoptFallbacks(json, bin !== undefined);
    const buffers = await Promise.all(
        (json.buffers ?? []).map(async (buffer, i) => {
            if (fallback.has(i)) return new ArrayBuffer(0);
            if (!buffer.uri) {
                if (i > 0 || !bin) throw new Error(`glTF buffer ${i} has no URI or BIN chunk`);
                return bin;
            }
            const response = await read(new URL(buffer.uri, base));
            if (!response.ok)
                throw new Error(`glTF buffer load failed: ${buffer.uri} (${response.status})`);
            return response.arrayBuffer();
        }),
    );
    decodeMeshoptViews(json, buffers);
    await decodeDracoPrimitives(json, buffers);
    return { base, json, buffers };
}
