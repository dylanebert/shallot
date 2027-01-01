import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuScene } from "../../../scripts/gpu.fixture";
import {
    attachTexture,
    BeginFrameSystem,
    Camera,
    CameraMode,
    captureTexture,
    DebandDither,
    RenderLayers,
    Tonemapping,
    TonemappingMethod,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { drawArrow, drawLine, drawWireBox, Gizmo, GizmoAsset, LinesPlugin, registerGizmo } from ".";

setDefaultTimeout(TIMEOUT.gpu);
const immediate = { create: () => ({ draw: () => {} }) };
const subject = gpuScene(
    import.meta.path,
    {
        defaults: false,
        plugins: [
            {
                name: "LineAppearance",
                dependencies: [LinesPlugin],
                systems: [
                    {
                        name: "line-appearance",
                        group: "draw",
                        after: [BeginFrameSystem],
                        before: LinesPlugin.systems,
                        update: (world) => world.resource(immediate).draw(),
                    },
                ],
            },
        ],
    },
    (world) =>
        [1, 2].map((mask) => {
            const camera = world.create();
            world.add(camera, Transform, { translation: [0, 0, 5] });
            world.add(camera, Camera, {
                mode: CameraMode.Orthographic,
                size: 2,
                antialias: 0,
                clearColor: 0,
            });
            world.add(camera, RenderLayers, { mask });
            world.add(camera, Tonemapping, { method: TonemappingMethod.None });
            world.add(camera, DebandDither, { enabled: 0 });
            attachTexture(world, camera, { width: 32, height: 32 });
            return camera;
        }),
);

test("a gizmo draws what an immediate line of its width draws, faded by its opacity, and what its asset gains", async () => {
    const { world, scene } = subject();
    const frame = async () => {
        world.step(0);
        return (await captureTexture(world, scene[0]!)).rgba;
    };
    const ends = [
        [-1, 0.05, 0],
        [1, 0.05, 0],
    ] as const;
    const asset = new GizmoAsset();
    drawLine(asset, ...ends, 0xffffff);
    const gizmo = world.create();
    world.add(gizmo, Transform);
    world.add(gizmo, Gizmo, { handle: registerGizmo(world, asset) });
    const line = world.resource(immediate);
    for (const width of [2, 6]) {
        world.storage(Gizmo).width.set(gizmo, width);
        const retained = await frame();
        world.storage(Gizmo).handle.set(gizmo, 0);
        line.draw = () => drawLine(world, ...ends, 0xffffff, { width });
        expect(await frame(), `width ${width}`).toEqual(retained);
        line.draw = () => {};
        world.storage(Gizmo).handle.set(gizmo, 1);
    }
    const middle = (rgba: Uint8ClampedArray) => rgba[(15 * 32 + 16) * 4]!;
    expect(middle(await frame())).toBe(255);
    world.storage(Gizmo).opacity.set(gizmo, 0.5);
    // Half of linear white.
    expect(Math.abs(middle(await frame()) - 188)).toBeLessThanOrEqual(1);

    // Past the asset's first capacity, so its buffer grows too.
    for (let i = 0; i < 20; i++) drawLine(asset, [-1, 1, 0], [1, 1, 0], 0xffffff);
    expect((await frame())[(7 * 32 + 16) * 4]).toBeGreaterThan(128);
    world.destroy(gizmo);
});

test("each immediate shape shows only to cameras on its layers, all of it", async () => {
    const { world, scene } = subject();
    const line = world.resource(immediate);
    // A dot on both layers, so each camera draws the frame's segments.
    const dot = () => drawLine(world, [0, 1.5, 0], [0.1, 1.5, 0], 0xffffff, { renderLayers: 3 });
    const frames = async (shape: () => void) => {
        line.draw = () => {
            dot();
            shape();
        };
        world.step(0);
        return Promise.all(scene.map(async (camera) => (await captureTexture(world, camera)).rgba));
    };
    const shapes = {
        line: (renderLayers: number) =>
            drawLine(world, [-1, 0, 0], [1, 0, 0], 0xffffff, { renderLayers }),
        box: (renderLayers: number) =>
            drawWireBox(world, [-1, -1, 0], [1, 1, 1], 0xffffff, { renderLayers }),
        arrow: (renderLayers: number) =>
            drawArrow(world, [-1, 0, 0], [1, 0, 0], 0xffffff, { renderLayers }, 1, [0, 0, 1]),
    };
    const [without] = await frames(() => {});
    for (const [name, shape] of Object.entries(shapes)) {
        const both = await frames(() => shape(3));
        expect(both[0], name).not.toEqual(without!);
        expect(await frames(() => shape(1)), name).toEqual([both[0]!, without!]);
        expect(await frames(() => shape(2)), name).toEqual([without!, both[0]!]);
    }
    // Past the first 16,384 segments, whose buffer grows within the frame.
    const many = await frames(() => {
        for (let i = 0; i < 17_000; i++) drawLine(world, [0, 9, 0], [1, 9, 0], 0xffffff);
        shapes.box(1);
    });
    expect(many).toEqual(await frames(() => shapes.box(1)));
    line.draw = () => {};
});
