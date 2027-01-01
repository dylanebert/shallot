import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuScene } from "../../../scripts/gpu.fixture";
import {
    attachTexture,
    Camera,
    captureTexture,
    DebandDither,
    Tonemapping,
    TonemappingMethod,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { lookAtRotation } from "../../engine";
import { CameraBackground, StandardRenderer } from "../../standard/rendering";
import { Sky, SkyPlugin, skyBackgroundHandle } from ".";

setDefaultTimeout(TIMEOUT.gpu);
const subject = gpuScene(import.meta.path, { defaults: false, plugins: [SkyPlugin] }, (world) => {
    const camera = world.create();
    world.add(camera, Transform, { rotation: lookAtRotation(0, 0, 0, 0, 0.5, -1) });
    world.add(camera, Camera, { antialias: 0 });
    world.add(camera, StandardRenderer);
    world.add(camera, Tonemapping, { method: TonemappingMethod.None });
    world.add(camera, DebandDither, { enabled: 0 });
    world.add(camera, CameraBackground, { background: skyBackgroundHandle(world) });
    attachTexture(world, camera, { width: 64, height: 64 });
    return camera;
});

test("each Sky field changes the sky alone, one at 0 leaves its layer out, and removing Sky leaves none", async () => {
    const { world, scene: camera } = subject();
    const frame = async () => {
        world.step(0);
        return (await captureTexture(world, camera)).rgba;
    };
    const none = await frame();
    const sky = world.create();
    const fields = {
        brightness: 500,
        zenith: 0x89b6e9,
        horizon: 0xc4cdda,
        band: 0.5,
        cloudColor: 0xffffff,
        cloudCoverage: 0.7,
        cloudDensity: 0.7,
        cloudHeight: 4,
        starIntensity: 1,
        starAmount: 1,
        hazeColor: 0xbcc5d4,
        hazeDensity: 0.1,
    };
    type Field = keyof typeof fields;
    world.add(sky, Sky, fields);
    const set = (change: Partial<typeof fields>) => {
        for (const [field, value] of Object.entries({ ...fields, ...change }))
            world.storage(Sky)[field as Field].set(sky, value);
        return frame();
    };
    const changes = {
        brightness: 300,
        zenith: 0x203040,
        horizon: 0x203040,
        band: 0.1,
        cloudColor: 0x804020,
        cloudCoverage: 0.4,
        cloudDensity: 0.3,
        cloudHeight: 2,
        starIntensity: 0.5,
        starAmount: 0.5,
        hazeColor: 0x804020,
        hazeDensity: 0.02,
    };
    const whole = await set({});
    expect(whole).not.toEqual(none);
    for (const [field, value] of Object.entries(changes)) {
        expect(await set({ [field]: value }), field).not.toEqual(whole);
        expect(await set({}), field).toEqual(whole);
    }
    for (const [off, field] of [
        ["starIntensity", "starAmount"],
        ["cloudCoverage", "cloudColor"],
        ["cloudDensity", "cloudHeight"],
        ["hazeDensity", "hazeColor"],
    ] as [Field, Field][]) {
        const without = await set({ [off]: 0 });
        expect(without, off).not.toEqual(whole);
        expect(await set({ [off]: 0, [field]: changes[field] }), off).toEqual(without);
    }
    expect(await set({ starAmount: 0 }), "starAmount").toEqual(await set({ starIntensity: 0 }));
    world.remove(sky, Sky);
    expect(await frame()).toEqual(none);
});
