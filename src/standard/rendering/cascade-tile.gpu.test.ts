import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    AmbientLight,
    attachTexture,
    Camera,
    captureTexture,
    DebandDither,
    DirectionalLight,
    ShadowFilteringMethod,
    ShadowFilteringMethodMode,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { lookAtRotation, type World } from "../../engine";
import { StandardRenderer } from "./forward";
import { StandardRenderingPlugin } from "./index";
import { Materials, MeshMaterial, StandardMaterial } from "./material";
import { MeshRenderPlugin } from "./mesh-render";

setDefaultTimeout(TIMEOUT.gpu);

const BASE_3X3_SUBTEXEL_LUMINANCE_CHANGE = 1991.3080000000002;

// a cube on a floor under a shadowed sun
function scene(world: World): number {
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 3, 8, 0] });
    world.add(camera, Camera);
    world.add(camera, DebandDither, { enabled: 0 });
    world.add(camera, StandardRenderer);
    world.add(camera, AmbientLight, { brightness: 0 });
    world.add(camera, ShadowFilteringMethod, { method: ShadowFilteringMethodMode.Gaussian });
    attachTexture(world, camera, { width: 64, height: 64 });
    const material = world.resource(Materials).add(StandardMaterial());
    const floor = world.create();
    world.add(floor, Transform, { translation: [0, -0.5, 0, 0], scale: [40, 0.2, 40, 0] });
    world.add(floor, MeshInstance);
    world.add(floor, MeshMaterial, material);
    const cube = world.create();
    world.add(cube, Transform, { translation: [0, 0.5, 0, 0] });
    world.add(cube, MeshInstance);
    world.add(cube, MeshMaterial, material);
    const sun = world.create();
    world.add(sun, Transform, { rotation: lookAtRotation(0, 0, 0, -0.4, -1, -0.55) });
    world.add(sun, DirectionalLight);
    world.storage(DirectionalLight).shadowMapsEnabled.set(sun, 1);
    return camera;
}

const subjects = gpuApps(import.meta.path, [
    { defaults: false, plugins: [StandardRenderingPlugin, MeshRenderPlugin] },
]);

test("Gaussian cascade sub-texel camera moves change no more total luminance than the base 3×3", async () => {
    const { world } = subjects()[0]!;
    const camera = scene(world);
    world.step(0);
    world.step(0);
    const first = (await captureTexture(world, camera)).rgba;
    let maxChanges = 0;
    for (let k = 1; k < 12; k++) {
        world.storage(Transform).translation.set(camera, k * 0.0137, 3, 8, 0);
        world.step(0);
        const next = (await captureTexture(world, camera)).rgba;
        let change = 0;
        for (let i = 0; i < first.length; i += 4) {
            const before = 0.2126 * first[i] + 0.7152 * first[i + 1] + 0.0722 * first[i + 2];
            const after = 0.2126 * next[i] + 0.7152 * next[i + 1] + 0.0722 * next[i + 2];
            change += Math.abs(after - before);
        }
        maxChanges = Math.max(maxChanges, change);
    }
    console.log(`cascade-tile sub-texel summed luminance change: ${maxChanges}`);
    expect(maxChanges).toBeLessThanOrEqual(BASE_3X3_SUBTEXEL_LUMINANCE_CHANGE);
});
