import { setDefaultTimeout } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { freshOrders } from "../fresh.fixture";
import { drawArrow, drawLine, drawWireBox, Gizmo, GizmoAsset, LinesPlugin, registerGizmo } from ".";

setDefaultTimeout(TIMEOUT.gpu);
freshOrders(
    import.meta.path,
    "gizmos and cameras coming, going and changing draw as in a new World",
    [LinesPlugin],
    {
        items: [
            {
                name: "Gizmo",
                component: Gizmo,
                fields: {
                    handle: [0, 1, 2, 3, 4],
                    width: [1, 2, 4],
                    opacity: [0.5, 1],
                    depthBias: [0, -1],
                },
            },
        ],
        cameras: [],
    },
    (world) => {
        const assets = [0, 1, 2, 3].map(() => new GizmoAsset());
        drawLine(assets[0]!, [-1, -1, 0], [1, 1, 0], 0xff8040);
        drawArrow(assets[1]!, [-1, 0, 0], [1, 0, 0], 0x40ff80, undefined, 1, [0, 0, 1]);
        drawWireBox(assets[2]!, [-0.8, -0.8, -0.1], [0.8, 0.8, 0.1], 0x8040ff);
        for (const asset of assets) registerGizmo(world, asset);
        return [];
    },
);
