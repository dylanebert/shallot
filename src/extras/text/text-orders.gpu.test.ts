import { setDefaultTimeout } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Anchor, Billboard } from "../../core/rendering";
import { freshOrders } from "../fresh.fixture";
import { internText, Justify, registerFont, Text, TextPlugin } from ".";
import { isolationFont } from "./font.fixture";

setDefaultTimeout(TIMEOUT.gpu);
freshOrders(
    import.meta.path,
    "labels and cameras coming, going and changing draw as in a new World",
    [
        {
            name: "TextOrdersFont",
            initialize(world) {
                registerFont(
                    world,
                    `data:font/ttf;base64,${Buffer.from(isolationFont()).toString("base64")}`,
                );
            },
        },
        TextPlugin,
    ],
    {
        items: [
            {
                name: "Text",
                component: Text,
                fields: {
                    content: [0, 1, 2],
                    font: [0, 1],
                    billboard: [Billboard.Screen, Billboard.YLocked, Billboard.World],
                    fontSize: [0.5, 1],
                    maxWidth: [Infinity, 1],
                    justify: Object.values(Justify),
                    opacity: [0.5, 1],
                    depthBias: [0, -1],
                    color: [0xffffff, 0xff8040],
                },
            },
            {
                name: "Anchor",
                component: Anchor,
                fields: { offset: [Anchor.CENTER, Anchor.TOP_LEFT] },
            },
        ],
        cameras: [],
    },
    (world) => {
        internText(world, "is it");
        internText(world, "on");
        return [];
    },
);
