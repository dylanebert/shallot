import { expect, test } from "bun:test";
import { expectWarning } from "../../../scripts/test-console";
import {
    AmbientLight,
    DirectionalLight,
    GlobalAmbientLight,
    PointLight,
    SpotLight,
    SunDisk,
} from "../../core/rendering";
import { GlobalTransform, TransformPlugin } from "../../core/transform";
import { type Component, createApp, type World } from "../../engine";
import { distanceAttenuation, shadowDirectionalLight, warnLightInputs } from "./lighting";

const Lights = {
    name: "Lights",
    components: [AmbientLight, DirectionalLight, SunDisk, PointLight, SpotLight],
};
const spawn = (world: World, light: Component, values = {}) => {
    const eid = world.create();
    world.add(eid, GlobalTransform);
    world.add(eid, light, values);
    return eid;
};

test("default light values match Bevy's photometric and shadow defaults", async () => {
    const { world } = await createApp({ defaults: false, plugins: [TransformPlugin, Lights] });
    const eid = world.create();
    const added = (light: Component) => {
        world.add(eid, light);
        return world.get(eid, light);
    };
    const f32 = Math.fround;
    expect(world.resource(GlobalAmbientLight)).toEqual({ color: 0xffffff, brightness: 80 });
    expect(added(AmbientLight)).toEqual({ color: 0xffffff, brightness: 80 });
    expect(added(DirectionalLight)).toEqual({
        color: 0xffffff,
        illuminance: 10_000,
        shadowMapsEnabled: 0,
        maximumDistance: 150,
        numCascades: 4,
        firstCascadeFarBound: 10,
        overlapProportion: f32(0.2),
        depthBias: f32(0.02),
        shadowNormalBias: f32(1.8),
    });
    expect(added(SunDisk)).toEqual({ angularSize: f32(0.00930842), intensity: 1, glow: 0.5 });
    const bulb = {
        color: 0xffffff,
        intensity: 1_000_000,
        range: 20,
        radius: 0,
        shadowMapsEnabled: 0,
    };
    expect(added(PointLight)).toEqual({
        ...bulb,
        depthBias: f32(0.08),
        shadowNormalBias: f32(0.6),
    });
    expect(added(SpotLight)).toEqual({
        ...bulb,
        innerAngle: 0,
        outerAngle: f32(Math.PI / 4),
        depthBias: f32(0.02),
        shadowNormalBias: f32(1.8),
    });
});

test("the brightest casting sun casts, the lower entity on a tie, and a second request warns once until it goes", async () => {
    const { world } = await createApp({ defaults: false, plugins: [TransformPlugin, Lights] });
    const light = world.storage(DirectionalLight);
    expect(shadowDirectionalLight(world)).toBe(-1);
    const [low, tie, bright, off] = [5000, 5000, 8000, 9000].map((illuminance) =>
        spawn(world, DirectionalLight, { illuminance, shadowMapsEnabled: 1 }),
    ) as [number, number, number, number];
    light.shadowMapsEnabled.set(off, 0);
    const warning = (enabled: number, eid: number) =>
        expectWarning(
            new RegExp(
                `^shallot: ${enabled} directional lights request shadows; entity ${eid} casts \\(brightest illuminance, then lower eid\\)$`,
            ),
        );
    warning(3, bright);
    for (let i = 0; i < 2; i++) expect(shadowDirectionalLight(world)).toBe(bright);
    light.illuminance.set(bright, 5000);
    expect(shadowDirectionalLight(world)).toBe(low);
    for (const eid of [low, bright]) light.shadowMapsEnabled.set(eid, 0);
    expect(shadowDirectionalLight(world)).toBe(tie);
    light.shadowMapsEnabled.set(low, 1);
    warning(2, low);
    expect(shadowDirectionalLight(world)).toBe(low);
});

test("lights past the cap and a cone too wide to draw each warn once until they go", async () => {
    const { world } = await createApp({ defaults: false, plugins: [TransformPlugin, Lights] });
    const lights = Array.from({ length: 256 }, () => spawn(world, PointLight));
    const spot = lights[0]!;
    // A light that is both counts once, as the spot it is drawn as.
    world.add(spot, SpotLight);
    warnLightInputs(world);
    for (let episode = 0; episode < 2; episode++) {
        const extra = spawn(world, SpotLight);
        world.storage(SpotLight).outerAngle.set(spot, Math.PI / 2);
        expectWarning(/^shallot: SpotLight outerAngle >= π\/2; rendering clamps it to π\/2 - 1e-4/);
        expectWarning(/^shallot: 257 point lights exceed the 256 cap; 1 ignored$/);
        for (let i = 0; i < 2; i++) warnLightInputs(world);
        world.destroy(extra);
        world.storage(SpotLight).outerAngle.set(spot, 1);
        warnLightInputs(world);
    }
});

test("light falls by the square of its distance, to nothing at its range, and no brighter inside its source", () => {
    const at = (distance: number, range = 10, radius = 0.5) =>
        distanceAttenuation(distance ** 2, 1 / range ** 2, radius ** 2);
    expect(at(1, 1e6)).toBeCloseTo(1, 6);
    expect(at(4, 1e6)).toBeCloseTo(1 / 16, 6);
    expect(at(5)).toBeCloseTo((1 - 0.5 ** 4) ** 2 / 25, 6);
    expect(at(10)).toBeCloseTo(0, 6);
    expect(at(11)).toBe(0);
    expect(at(0.1, 1e6)).toBeCloseTo(4, 6);
});

test("which sun casts does not depend on the order they took the light", async () => {
    const { world } = await createApp({ defaults: false, plugins: [TransformPlugin, Lights] });
    const [low, high] = [world.create(), world.create()];
    for (const [eid, illuminance] of [
        [high, 5000],
        [low, 4000],
    ] as const) {
        world.add(eid, GlobalTransform);
        world.add(eid, DirectionalLight, { illuminance, shadowMapsEnabled: 1 });
    }
    expectWarning(/entity 2 casts/);
    expect(shadowDirectionalLight(world)).toBe(high);
    world.storage(DirectionalLight).illuminance.set(low, 5000);
    expect(shadowDirectionalLight(world)).toBe(low);
});
