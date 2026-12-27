import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuScene } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    Camera,
    DirectionalLight,
    RenderLayers,
    TransparentPhases,
    Views,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { Fog, FogPlugin, NoFog } from "../../extras/fog";
import { drawLine, LinesPlugin } from "../../extras/lines";
import { Outline, OutlinePlugin } from "../../extras/outline";
import { internText, Text, TextPlugin } from "../../extras/text";
import { StandardRenderer } from "./forward";
import { StandardRenderingPlugin } from "./index";
import { AlphaMode, Materials, MeshMaterial, StandardMaterial } from "./material";
import { ScreenSpaceAmbientOcclusion, ScreenSpaceAmbientOcclusionPlugin } from "./ssao";

setDefaultTimeout(TIMEOUT.node);

const subject = gpuScene(
    import.meta.path,
    {
        defaults: false,
        plugins: [
            StandardRenderingPlugin,
            ScreenSpaceAmbientOcclusionPlugin,
            FogPlugin,
            OutlinePlugin,
            TextPlugin,
            LinesPlugin,
        ],
    },
    (world) => {
        const cameras = [0, 1].map((x) => {
            const eid = world.create();
            world.add(eid, Transform, { translation: [x, 0, 5] });
            world.add(eid, Camera);
            world.add(eid, StandardRenderer);
            attachTexture(world, eid, { width: 64, height: 64 });
            return eid;
        });
        // Effects release an inactive camera's targets, so only the steady camera has them.
        world.add(cameras[0]!, NoFog);
        world.add(cameras[1]!, ScreenSpaceAmbientOcclusion);
        world.add(cameras[1]!, RenderLayers, { mask: 3 });
        world.add(world.create(), Fog, { density: 0.3 });
        const sun = world.create();
        world.add(sun, Transform);
        world.add(sun, DirectionalLight, { shadowMapsEnabled: 1 });
        for (const [x, alphaMode, mask] of [
            [0, AlphaMode.Opaque, 1],
            [1, AlphaMode.Blend, 1],
            [2, AlphaMode.Opaque, 2],
        ] as const) {
            const mesh = world.create();
            world.add(mesh, Transform, { translation: [x, 0, 0] });
            world.add(mesh, RenderLayers, { mask });
            world.add(mesh, MeshInstance);
            world.add(
                mesh,
                MeshMaterial,
                world.resource(Materials).add(StandardMaterial(), { alphaMode }),
            );
            if (mask === 2) world.add(mesh, Outline, { color: 0x59ff7c, width: 3 });
        }
        const label = world.create();
        world.add(label, Transform, { translation: [0, 1, 0] });
        world.add(label, Text, { content: internText(world, "a") });
        return cameras as [number, number];
    },
);

test("a camera turning on or off rebuilds no bind group", () => {
    const { world, scene } = subject();
    const [toggled, steady] = scene;
    const device = world.gpu.device;
    const frame = (active: number) => {
        world.storage(Camera).active.set(toggled, active);
        drawLine(world, [-1, 0, 0], [1, 0, 0], 0xffffff);
        world.step(0);
        return world.resource(Views).get(steady)!.slot;
    };
    // Fog alternates two history groups, so each state draws twice before counting.
    for (const active of [1, 1, 0, 0, 1, 1]) frame(active);
    // The blended mesh, the label and the line.
    expect(world.resource(TransparentPhases).get(steady)!.metrics.draws).toBe(3);
    const built: string[] = [];
    const createBindGroup = device.createBindGroup;
    device.createBindGroup = function (descriptor) {
        built.push(descriptor.layout.label);
        return createBindGroup.call(this, descriptor);
    };
    try {
        expect([0, 1, 0, 0, 1].map(frame)).toEqual([0, 1, 0, 0, 1]);
        expect(built).toEqual([]);
    } finally {
        device.createBindGroup = createBindGroup;
    }
});
