import { resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import basisu from "../crates/basisu/tests/records/inputs.json";
import draco from "../crates/draco/tests/records/inputs.json";
import meshopt from "../crates/gltf/tests/meshopt/inputs.json";
import { type AssetFile, syncFiles } from "../examples/gltf/sync";

const github = "https://raw.githubusercontent.com/";
const samples = (commit: string) =>
    process.env.GLTF_SAMPLE_MODELS
        ? pathToFileURL(`${resolve(process.env.GLTF_SAMPLE_MODELS)}/`)
        : new URL(`${github}KhronosGroup/glTF-Sample-Assets/${commit}/Models/`);
const results = (name: string) =>
    fileURLToPath(new URL(`../test-results/${name}/`, import.meta.url));

interface CodecInput {
    files: readonly AssetFile[];
    source: URL;
    destination: string;
}

/** Pinned files the codec tests read that no example ships. */
export const codecInputs = {
    basisu: {
        files: basisu.files,
        source: samples(basisu.commit),
        destination: results("basisu-assets"),
    },
    draco: {
        files: draco.files,
        source: samples(draco.commit),
        destination: results("draco-assets"),
    },
    dracoDecoder: {
        files: [
            {
                path: "draco_wasm_wrapper_gltf.js",
                sha256: "9927d2886d34906aec5258d091a162f3d9f59ab7e84fd6a81961987bca3c363f",
            },
            {
                path: "draco_decoder_gltf.wasm",
                sha256: "39b78cec9398af525d76f7eecf336ccf829891cec9524905e55fe686499834bf",
            },
        ],
        source: new URL(`${github}google/draco/${draco.decoder}/javascript/`),
        destination: results("draco-oracle"),
    },
    meshopt: {
        files: [
            ...meshopt.files,
            {
                path: "MeshoptCubeTest/glTF/MeshoptCubeTestFallback.bin",
                sha256: "8d3d779653780e85a75eda988110ab235ea85cd3d174361ffb318c6b657dee07",
            },
        ],
        source: samples(meshopt.commit),
        destination: results("meshopt-assets"),
    },
    meshoptDecoder: {
        files: [meshopt.oracle],
        source: new URL(`${github}zeux/meshoptimizer/${meshopt.decoder}/`),
        destination: results("meshopt-oracle"),
    },
} satisfies Record<string, CodecInput>;

/** Fetches what is missing from one set and returns its directory. */
export async function syncCodecInputs(name: keyof typeof codecInputs): Promise<string> {
    const { files, source, destination } = codecInputs[name];
    await syncFiles(files, source, destination);
    return destination;
}

if (import.meta.main)
    for (const name of Object.keys(codecInputs) as (keyof typeof codecInputs)[])
        await syncCodecInputs(name);
