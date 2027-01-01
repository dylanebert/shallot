import { setDefaultTimeout } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Anchor, Billboard, registerImage } from "../../core/rendering";
import { Transform } from "../../core/transform";
import { StandardRenderer } from "../../standard/rendering";
import { freshOrders } from "../fresh.fixture";
import { Sprite, SpriteAlphaMode, SpriteFill, SpritePlugin } from ".";

setDefaultTimeout(TIMEOUT.gpu);
freshOrders(
    import.meta.path,
    "sprites and cameras coming, going and changing draw as in a new World",
    [SpritePlugin],
    {
        items: [
            {
                name: "Sprite",
                component: Sprite,
                fields: {
                    image: [0, 1],
                    size: [
                        [1, 1],
                        [2, 1],
                    ],
                    color: [0xffffff, 0xff8040],
                    opacity: [0.4, 1],
                    billboard: [Billboard.Screen, Billboard.YLocked, Billboard.World],
                    alphaMode: [SpriteAlphaMode.Mask(), SpriteAlphaMode.Blend],
                    fillAmount: [0.5, 1],
                    fillMethod: Object.values(SpriteFill),
                },
            },
            {
                name: "Anchor",
                component: Anchor,
                fields: { offset: [Anchor.CENTER, Anchor.TOP_LEFT] },
            },
        ],
        cameras: [
            { name: "StandardRenderer", component: StandardRenderer, fields: {}, always: true },
        ],
    },
    (world) => {
        for (const alpha of [255, 160])
            registerImage(world, () => ({
                width: 2,
                height: 1,
                format: "rgba8unorm",
                levels: [new Uint8Array([255, 255, 255, 255, 80, 200, 255, alpha])],
            }));
        return [SpriteAlphaMode.Mask(), SpriteAlphaMode.Blend].map((alphaMode) => {
            const eid = world.create();
            world.add(eid, Transform);
            world.add(eid, Sprite, { alphaMode });
            return eid;
        });
    },
);
