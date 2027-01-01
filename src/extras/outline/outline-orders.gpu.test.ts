import { setDefaultTimeout } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { MeshInstance } from "../../core/mesh";
import { DEFAULT_PLUGINS } from "../../standard";
import { StandardRenderer } from "../../standard/rendering";
import { freshOrders } from "../fresh.fixture";
import { Outline, OutlinePlugin } from ".";

setDefaultTimeout(TIMEOUT.gpu);
freshOrders(
    import.meta.path,
    "outlines, meshes and cameras coming, going and changing draw as in a new World",
    [...DEFAULT_PLUGINS, OutlinePlugin],
    {
        items: [
            { name: "MeshInstance", component: MeshInstance, fields: { mesh: [0, 1, 2] } },
            {
                name: "Outline",
                component: Outline,
                fields: { color: [0xff8040, 0x40ff80], width: [0, 1, 3, 5], occlude: [0, 1] },
            },
        ],
        cameras: [
            { name: "StandardRenderer", component: StandardRenderer, fields: {}, always: true },
        ],
    },
);
