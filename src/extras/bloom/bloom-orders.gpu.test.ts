import { setDefaultTimeout } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { MeshInstance } from "../../core/mesh";
import { DEFAULT_PLUGINS } from "../../standard";
import { StandardRenderer } from "../../standard/rendering";
import { freshOrders } from "../fresh.fixture";
import { Bloom, BloomPlugin } from ".";

setDefaultTimeout(TIMEOUT.gpu);
freshOrders(
    import.meta.path,
    "bloom on cameras coming, going and changing draws as in a new World",
    [...DEFAULT_PLUGINS, BloomPlugin],
    {
        items: [{ name: "MeshInstance", component: MeshInstance, fields: { mesh: [0, 1, 2] } }],
        cameras: [
            { name: "StandardRenderer", component: StandardRenderer, fields: {}, always: true },
            {
                name: "Bloom",
                component: Bloom,
                fields: {
                    intensity: [0, 0.15, 0.6],
                    lowFrequencyBoost: [0, 0.7],
                    lowFrequencyBoostCurvature: [0.5, 1],
                    highPassFrequency: [0, 1],
                    threshold: [0, 0.2],
                    thresholdSoftness: [0, 0.5],
                    compositeMode: [0, 1],
                    maxMipDimension: [4, 16, 32],
                    scale: [
                        [1, 1],
                        [2, 1],
                    ],
                },
            },
        ],
    },
);
