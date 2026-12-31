import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    AmbientLight,
    attachTexture,
    Camera,
    captureTexture,
    DirectionalLight,
    Exposure,
    PointLight,
    RenderLayers,
    SpotLight,
    Tonemapping,
    TonemappingMethod,
    Views,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import type { World } from "../../engine";
import {
    Materials,
    MeshMaterial,
    MeshRenderPlugin,
    StandardMaterial,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);

const config = { defaults: false, plugins: [StandardRenderingPlugin, MeshRenderPlugin] };
const subjects = gpuApps(import.meta.path, [
    config,
    config,
    config,
    config,
    config,
    config,
    config,
]);

function scene(world: World) {
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 0, 5, 0] });
    world.add(camera, Camera);
    world.add(camera, StandardRenderer);
    world.add(camera, Tonemapping, { method: TonemappingMethod.None });
    attachTexture(world, camera, { width: 32, height: 32 });
    const material = world.resource(Materials).add(
        StandardMaterial({
            baseColor: [1, 1, 1, 1],
            metallic: 0,
            perceptualRoughness: 1,
        }),
    );
    const mesh = world.create();
    world.add(mesh, Transform);
    world.add(mesh, MeshInstance);
    world.add(mesh, MeshMaterial, material);
    return { camera, mesh };
}

async function center(world: World, camera: number): Promise<number[]> {
    world.step(0);
    world.step(0);
    const { rgba } = await captureTexture(world, camera);
    return Array.from(rgba.subarray((16 * 32 + 16) * 4, (16 * 32 + 16) * 4 + 4));
}

test("an inactive camera cannot overwrite the directional lighting of the camera taking its slot", async () => {
    const { world } = subjects()[0];
    const { camera } = scene(world);
    world.add(camera, AmbientLight, { brightness: 0 });
    const other = world.create();
    world.add(other, Transform);
    world.add(other, Camera);
    world.add(other, RenderLayers, { mask: 2 });
    // Attach last (lighting visits it last), but first on the shared target (slot zero).
    const texture = world.resource(Views).get(camera)!.texture!;
    world.storage(Camera).order.set(other, -1);
    attachTexture(world, other, texture);
    const sun = world.create();
    world.add(sun, Transform);
    world.add(sun, DirectionalLight, { illuminance: 3135.6103 });
    const lit = await center(world, camera);
    expect(lit[0]!).toBeGreaterThan(0);
    world.storage(Camera).active.set(other, 0);
    expect(await center(world, camera)).toEqual(lit);
});

test("two directional lights both contribute to one fragment", async () => {
    const { world } = subjects()[1];
    const { camera } = scene(world);
    world.add(camera, AmbientLight, { brightness: 0 });
    const red = world.create();
    world.add(red, Transform);
    world.add(red, DirectionalLight, { color: 0xff0000, illuminance: 3135.6103 });
    const redPixel = await center(world, camera);

    const green = world.create();
    world.add(green, Transform);
    world.add(green, DirectionalLight, { color: 0x00ff00, illuminance: 3135.6103 });
    const combined = await center(world, camera);
    expect(redPixel[0]).toBeGreaterThan(0);
    expect(combined[0]).toBe(redPixel[0]);
    expect(combined[1]).toBeGreaterThan(redPixel[1]);
});

test("a directional light follows the entity's transformed local -Z", async () => {
    const { world } = subjects()[2];
    const { camera } = scene(world);
    world.add(camera, AmbientLight, { brightness: 0 });
    const light = world.create();
    world.add(light, Transform);
    world.add(light, DirectionalLight, { illuminance: 3135.6103 });
    const before = await center(world, camera);

    world.storage(Transform).rotation.set(light, 0, Math.SQRT1_2, 0, Math.SQRT1_2);
    const after = await center(world, camera);
    expect(before[0]).toBeGreaterThan(after[0]);
});

test("directional lux preserves the former linear-light frame after recalibration", async () => {
    const { world } = subjects()[3];
    const { camera } = scene(world);
    world.add(camera, AmbientLight, { brightness: 0 });
    const sun = world.create();
    world.add(sun, Transform);
    world.add(sun, DirectionalLight, { illuminance: 627.12205 });

    const pixel = await center(world, camera);
    const encoded = Math.round((1.055 * 0.2 ** (1 / 2.4) - 0.055) * 255);
    // One byte covers f32 exposure/BRDF arithmetic and the final 8-bit sRGB quantization.
    expect(Math.abs(pixel[0] - encoded)).toBeLessThanOrEqual(1);
    expect(Math.abs(pixel[1] - encoded)).toBeLessThanOrEqual(1);
    expect(Math.abs(pixel[2] - encoded)).toBeLessThanOrEqual(1);
});

test("point lumens preserve the former linear-light frame after recalibration", async () => {
    const { world } = subjects()[4];
    const { camera } = scene(world);
    world.add(camera, AmbientLight, { brightness: 0 });
    const light = world.create();
    world.add(light, Transform, { translation: [0, 0, 2, 0] });
    world.add(light, PointLight, { intensity: 7880.648, range: 10, radius: 0.1 });

    const pixel = await center(world, camera);
    const distanceSq = 2.25;
    const window = (1 - (distanceSq / 100) ** 2) ** 2;
    const legacyLinear = (0.2 * window) / distanceSq;
    const encoded = Math.round((1.055 * legacyLinear ** (1 / 2.4) - 0.055) * 255);
    expect(pixel[0]).toBeCloseTo(encoded, 0);
    expect(pixel[1]).toBeCloseTo(encoded, 0);
    expect(pixel[2]).toBeCloseTo(encoded, 0);
});

test("spot lumens preserve the former linear-light frame after recalibration", async () => {
    const { world } = subjects()[5];
    const { camera } = scene(world);
    world.add(camera, AmbientLight, { brightness: 0 });
    const light = world.create();
    world.add(light, Transform, { translation: [0, 0, 2, 0] });
    world.add(light, SpotLight, {
        intensity: 7880.648,
        range: 10,
        radius: 0.1,
        innerAngle: (20 * Math.PI) / 180,
        outerAngle: (30 * Math.PI) / 180,
    });

    const pixel = await center(world, camera);
    const distanceSq = 2.25;
    const window = (1 - (distanceSq / 100) ** 2) ** 2;
    const legacyLinear = (0.2 * window) / distanceSq;
    const encoded = Math.round((1.055 * legacyLinear ** (1 / 2.4) - 0.055) * 255);
    expect(pixel[0]).toBeCloseTo(encoded, 0);
    expect(pixel[1]).toBeCloseTo(encoded, 0);
    expect(pixel[2]).toBeCloseTo(encoded, 0);
});

test("Bevy photometric defaults render a finite, exposed frame", async () => {
    const { world } = subjects()[6];
    const { camera } = scene(world);
    world.storage(Tonemapping).method.set(camera, TonemappingMethod.KhronosPbrNeutral);
    world.add(camera, AmbientLight, { brightness: 80 });
    world.add(camera, Exposure, { ev100: 9.7 });
    const sun = world.create();
    world.add(sun, Transform);
    world.add(sun, DirectionalLight, { illuminance: 10_000 });
    const point = world.create();
    world.add(point, Transform, { translation: [2, 2, 6, 0] });
    world.add(point, PointLight, { intensity: 1_000_000, range: 20 });
    const spot = world.create();
    world.add(spot, Transform, { translation: [-2, 2, 6, 0] });
    world.add(spot, SpotLight, { intensity: 1_000_000, range: 20 });

    const pixel = await center(world, camera);
    expect(pixel[3]).toBe(255);
    expect(Math.max(...pixel.slice(0, 3))).toBeGreaterThan(0);
    expect(Math.max(...pixel.slice(0, 3))).toBeLessThan(255);
});
