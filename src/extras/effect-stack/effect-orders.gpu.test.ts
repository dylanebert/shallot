import { setDefaultTimeout } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { MeshInstance } from "../../core/mesh";
import { DEFAULT_PLUGINS } from "../../standard";
import { StandardRenderer } from "../../standard/rendering";
import { freshOrders } from "../fresh.fixture";
import { ChromaticAberration, EffectStackPlugin, LensDistortion, Vignette } from ".";

setDefaultTimeout(TIMEOUT.gpu);
freshOrders(
    import.meta.path,
    "the effect stack on cameras coming, going and changing draws as in a new World",
    [...DEFAULT_PLUGINS, EffectStackPlugin],
    {
        items: [{ name: "MeshInstance", component: MeshInstance, fields: { mesh: [0, 1, 2] } }],
        cameras: [
            { name: "StandardRenderer", component: StandardRenderer, fields: {}, always: true },
            {
                name: "Vignette",
                component: Vignette,
                fields: {
                    intensity: [0, 1],
                    radius: [0.3, 0.75],
                    smoothness: [1, 5],
                    roundness: [0.5, 1],
                    center: [
                        [0.5, 0.5],
                        [0.2, 0.7],
                    ],
                    edgeCompensation: [0, 1],
                    color: [0, 0xff8040],
                },
            },
            {
                name: "LensDistortion",
                component: LensDistortion,
                fields: {
                    intensity: [0, 0.5, -0.5],
                    scale: [1, 1.3],
                    multiplier: [
                        [1, 1],
                        [0.5, 1],
                    ],
                    center: [
                        [0.5, 0.5],
                        [0.3, 0.6],
                    ],
                    edgeCurvature: [0, 1],
                },
            },
            {
                name: "ChromaticAberration",
                component: ChromaticAberration,
                fields: { colorLut: [-1], intensity: [0, 0.3], maxSamples: [3, 8] },
            },
        ],
    },
);
