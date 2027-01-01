import { expect, test } from "bun:test";
import { linearToSrgb, packColor, srgbToLinear, unpackColor, unpackColorInto } from "./color";

test("unpackColorInto writes the same linear channels as unpackColor at its offset", () => {
    for (const packed of [0x000000, 0x804020, 0xffffff]) {
        const color = unpackColor(packed);
        const out = new Float32Array(5).fill(-1);
        unpackColorInto(packed, out, 1);

        expect([...out]).toEqual([
            -1,
            Math.fround(color.r),
            Math.fround(color.g),
            Math.fround(color.b),
            -1,
        ]);
        expect(unpackColor(packed)).toEqual(color);
    }
});

test("a hex color keeps its bytes beside a rounded, clamped opacity", () => {
    for (const [hex, opacity, want] of [
        [0x804020, 1, 0xff204080],
        [0xffffff, 0, 0x00ffffff],
        [0x000001, 0.5, 0x80010000],
        [0x010000, 2, 0xff000001],
        [0x000100, -1, 0x00000100],
    ] as const)
        expect(packColor(hex, opacity)).toBe(want);
    expect(() => packColor(0, Number.NaN)).toThrow("packColor received non-finite opacity: NaN");
    expect(unpackColor(0xff0000)).toEqual({ r: 1, g: 0, b: 0 });
});

test("the sRGB transfer meets its published points, joins its two parts, and inverts", () => {
    // IEC 61966-2-1: mid-gray 0.5 is 0.21404 in linear light.
    expect(srgbToLinear(0.5)).toBeCloseTo(0.21404, 5);
    expect([0, 1].map(srgbToLinear)).toEqual([0, 1]);
    expect(srgbToLinear(0.0404)).toBeCloseTo(0.0404 / 12.92, 12);
    expect(srgbToLinear(0.0405)).toBeCloseTo(0.0405 / 12.92, 6);
    for (let i = 0; i <= 255; i++)
        expect(linearToSrgb(srgbToLinear(i / 255))).toBeCloseTo(i / 255, 6);
});
