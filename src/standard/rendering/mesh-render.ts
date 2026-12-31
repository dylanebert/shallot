import { MeshPlugin } from "../../core/mesh";
import { RenderingPlugin } from "../../core/rendering";
import type { Plugin } from "../../engine";
import { MeshMaterial } from "./material";
import {
    initializeMeshPreprocess,
    MeshPairingSystem,
    MeshPreprocessSystem,
    MeshUploadSystem,
    warmMeshPreprocess,
} from "./preprocess";

/** Packs mesh instances into per-view, per-surface indirect draws. */
export const MeshRenderPlugin: Plugin = {
    gpu: {},
    name: "MeshRender",
    systems: [MeshPairingSystem, MeshUploadSystem, MeshPreprocessSystem],
    components: [MeshMaterial],
    dependencies: [RenderingPlugin, MeshPlugin],
    initialize(world) {
        initializeMeshPreprocess(world);
    },
    warm: warmMeshPreprocess,
};
