import { expect, test } from "bun:test";
import { unpackColorInto, World } from "../../engine";
import { Fog } from "./index";
import { FOG_FLOATS, FOG_PARAMS } from "./medium";
import { packFog } from "./pack";

test("fog packs coefficient extinction and scattering albedo independently of light intensity", () => {
    const world = new World();
    const eid = world.create();
    world.add(eid, Fog, {
        density: 0.25,
        absorption: 2,
        scattering: 6,
        lightIntensity: 3,
        viewDistance: 64,
    });
    const out = new Float32Array(FOG_FLOATS);
    packFog(world, eid, out);
    expect(out[FOG_PARAMS.medium]).toBe(2);
    expect(out[FOG_PARAMS.medium + 3]).toBe(64);
    world.storage(Fog).viewDistance.set(eid, 120);
    packFog(world, eid, out);
    expect(out[FOG_PARAMS.medium + 3]).toBe(120);
    expect(out[FOG_PARAMS.extra + 2]).toBe(0.75);
    expect(out[FOG_PARAMS.extra + 3]).toBe(3);
    world.storage(Fog).scattering.set(eid, 0);
    packFog(world, eid, out);
    expect(out[FOG_PARAMS.medium]).toBe(0.5);
    expect(out[FOG_PARAMS.extra + 2]).toBe(0);
    world.storage(Fog).absorption.set(eid, 0);
    packFog(world, eid, out);
    expect(out[FOG_PARAMS.medium]).toBe(0);
    expect(out[FOG_PARAMS.extra + 2]).toBe(0);
    world.dispose();
});

test("each Fog field packs alone into its own lanes", () => {
    const world = new World();
    const eid = world.create();
    const fields = {
        density: 0.5,
        color: 0x102030,
        brightness: 8,
        absorption: 1,
        scattering: 3,
        scatteringAsymmetry: 0.25,
        heightBase: 2,
        heightFalloff: 0.125,
        viewDistance: 32,
        maxDistance: 100,
        lightIntensity: 0.75,
    };
    world.add(eid, Fog, fields);
    const packed = () => {
        const out = new Float32Array(FOG_FLOATS).fill(9);
        packFog(world, eid, out);
        return out;
    };
    const { color, medium, extra } = FOG_PARAMS;
    const expected = (values: typeof fields) => {
        const out = new Float32Array(FOG_FLOATS);
        unpackColorInto(values.color, out, color);
        for (let i = 0; i < 3; i++) out[color + i]! *= values.brightness;
        const extinction = values.absorption + values.scattering;
        out.set(
            [
                values.density * extinction,
                values.heightBase,
                values.heightFalloff,
                values.viewDistance,
            ],
            medium,
        );
        out.set(
            [
                Math.max(0, values.maxDistance),
                values.scatteringAsymmetry,
                values.scattering / extinction,
                values.lightIntensity,
            ],
            extra,
        );
        return out;
    };
    expect(packed()).toEqual(expected(fields));
    for (const [field, value] of Object.entries({
        density: 2,
        color: 0xffffff,
        brightness: 2,
        absorption: 5,
        scattering: 7,
        scatteringAsymmetry: -0.5,
        heightBase: -3,
        heightFalloff: 0.5,
        viewDistance: 16,
        maxDistance: -1,
        lightIntensity: 4,
    }) as [keyof typeof fields, number][]) {
        world.storage(Fog)[field].set(eid, value);
        expect(packed(), field).toEqual(expected({ ...fields, [field]: value }));
        world.storage(Fog)[field].set(eid, fields[field]);
    }
    world.dispose();
});
