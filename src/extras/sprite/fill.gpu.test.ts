import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuScene } from "../../../scripts/gpu.fixture";
import {
    attachTexture,
    Camera,
    CameraMode,
    captureTexture,
    registerImage,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { StandardRenderer } from "../../standard/rendering";
import { Sprite, SpriteFill, SpritePlugin } from ".";

setDefaultTimeout(TIMEOUT.gpu);
// An odd side puts pixel centers on the sprite's own center lines, where a fill starts.
const SIDE = 17;
const subject = gpuScene(
    import.meta.path,
    { defaults: false, plugins: [SpritePlugin] },
    (world) => {
        registerImage(world, () => ({
            width: 1,
            height: 1,
            format: "rgba8unorm",
            levels: [new Uint8Array([255, 255, 255, 255])],
        }));
        const camera = world.create();
        world.add(camera, Transform, { translation: [0, 0, 5] });
        world.add(camera, Camera, {
            mode: CameraMode.Orthographic,
            size: 1,
            antialias: 0,
            clearColor: 0,
        });
        world.add(camera, StandardRenderer);
        attachTexture(world, camera, { width: SIDE, height: SIDE });
        const sprite = world.create();
        world.add(sprite, Transform);
        world.add(sprite, Sprite, { size: [2, 2] });
        return { camera, sprite };
    },
);

test("each fill shows its leading fraction of the image, none at 0 and all at 1", async () => {
    const {
        world,
        scene: { camera, sprite },
    } = subject();
    const { fillMethod, fillAmount } = world.storage(Sprite);
    // How far along each fill a pixel lies, from 0 to 1, x rightward and y downward from the image's center.
    const along = {
        None: () => 0,
        Radial: (x: number, y: number) => (Math.atan2(x, -y) / (2 * Math.PI) + 1) % 1,
        Vertical: (_x: number, y: number) => 0.5 - y,
        Horizontal: (x: number) => x + 0.5,
    };
    for (const [name, method] of Object.entries(SpriteFill))
        for (const amount of [0, 0.3, 0.8, 1]) {
            fillMethod.set(sprite, method);
            fillAmount.set(sprite, amount);
            world.step(0);
            const { rgba } = await captureTexture(world, camera);
            const wrong: string[] = [];
            for (let y = 0; y < SIDE; y++)
                for (let x = 0; x < SIDE; x++) {
                    const at = along[name as keyof typeof along](
                        (x + 0.5) / SIDE - 0.5,
                        (y + 0.5) / SIDE - 0.5,
                    );
                    // Interpolation puts the line to 12 o'clock, and the center, on either side of the fill.
                    const edge = x === (SIDE - 1) / 2 && y <= x;
                    if (name === "Radial" && edge && amount > 0 && amount < 1) continue;
                    const shown = name === "None" || at < amount;
                    if (rgba[(y * SIDE + x) * 4]! > 128 !== shown) wrong.push(`${x},${y}`);
                }
            expect(wrong, `${name} at ${amount}`).toEqual([]);
        }
});
