import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { directionalTravelDirection } from "../../standard/rendering/lighting";
import { Transform } from "../transform";
import {
    attachTexture,
    Camera,
    computeClipFromWorld,
    computeViewFromWorld,
    DirectionalLight,
    RenderContext,
    RenderingPlugin,
    VisualCorrection,
    viewportToWorld,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [RenderingPlugin] }]);

test("camera view, clip and frame eye use corrected rendered placement", () => {
    const world = subjects()[0].world;
    const camera = world.create();
    world.add(camera, Transform);
    world.add(camera, Camera);
    attachTexture(world, camera, { width: 8, height: 8 });
    world.add(camera, VisualCorrection, { translation: [4, 0, 0] });
    world.step(0);
    const view = new Float32Array(16);
    const clip = new Float32Array(16);
    computeViewFromWorld(world, camera, view);
    expect(view[12]).toBe(-4);
    computeClipFromWorld(world, camera, 1, clip, view);
    expect(view[12]).toBe(-4);
    expect(world.resource(RenderContext).viewStaging[32]).toBe(4);
    expect(viewportToWorld(world, camera, 4, 4)!.origin[0]).toBe(4);
});

test("directional lighting and shadow direction use the corrected rendered rotation", () => {
    const world = subjects()[0].world;
    const sun = world.create();
    world.add(sun, Transform);
    world.add(sun, DirectionalLight);
    world.add(sun, VisualCorrection, { rotation: [0, Math.SQRT1_2, 0, Math.SQRT1_2] });
    world.step(0);
    const direction = new Float64Array(3);
    directionalTravelDirection(world, sun, direction);
    expect(direction[0]).toBeCloseTo(-1, 5);
    expect(direction[1]).toBeCloseTo(0, 5);
    expect(direction[2]).toBeCloseTo(0, 5);
});
