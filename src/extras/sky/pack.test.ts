import { expect, test } from "bun:test";
import { unpackColorInto, World } from "../../engine";
import { Sky } from "./index";
import { packSky } from "./pack";
import { SKY_AT, SKY_FLOATS } from "./shader";

const lane = (at: number) => (value: number) => [[at, value]];
const color = (at: number) => (value: number) => {
    const rgb = new Float32Array(3);
    unpackColorInto(value, rgb, 0);
    return [...rgb].map((channel, i) => [at + i, channel]);
};

test("each Sky field packs alone into its own lanes", () => {
    const world = new World();
    const eid = world.create();
    world.add(eid, Sky);
    const packed = () => {
        const out = new Float32Array(SKY_FLOATS).fill(9);
        packSky(world, eid, out);
        return out;
    };
    const defaults = packed();
    for (const [field, value, lanes] of [
        ["brightness", 7, lane(SKY_AT.brightness)],
        ["zenith", 0x102030, color(SKY_AT.skyZenith)],
        ["horizon", 0x102030, color(SKY_AT.skyHorizon)],
        ["band", 0.5, lane(SKY_AT.horizonBand)],
        ["cloudColor", 0x102030, color(SKY_AT.cloudColor)],
        ["cloudCoverage", 0.25, lane(SKY_AT.cloudParams)],
        ["cloudDensity", 0.25, lane(SKY_AT.cloudParams + 1)],
        ["cloudHeight", 2, lane(SKY_AT.cloudParams + 2)],
        ["starIntensity", 0.25, lane(SKY_AT.starParams)],
        ["starAmount", 0.25, lane(SKY_AT.starParams + 1)],
        ["hazeColor", 0x102030, color(SKY_AT.hazeColor)],
        ["hazeDensity", 0.25, lane(SKY_AT.hazeDensity)],
    ] as const) {
        const column = world.storage(Sky)[field];
        const original = column.get(eid);
        column.set(eid, value);
        const want = defaults.slice();
        for (const [at, channel] of lanes(value)) want[at!] = channel!;
        expect(packed(), field).toEqual(want);
        column.set(eid, original);
    }
    world.dispose();
});
