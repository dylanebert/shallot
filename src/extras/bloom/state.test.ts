import { expect, test } from "bun:test";
import { BloomCompositeMode, blendFactor } from "./state";

test("blend factors equal compute_blend_factor at NATURAL and SCREEN_BLUR", () => {
    for (const blur of [false, true]) {
        const settings = {
            intensity: blur ? 1 : 0.15,
            lowFrequencyBoost: blur ? 0 : 0.7,
            lowFrequencyBoostCurvature: blur ? 0 : 0.95,
            highPassFrequency: blur ? 1 / 3 : 1,
            compositeMode: BloomCompositeMode.EnergyConserving,
        };
        for (let mip = 0; mip < 8; mip++) {
            const angle = mip / 7;
            const boost =
                (1 - (1 - angle) ** (blur ? 1 : 20)) * (blur ? 0 : 0.7) * (blur ? 0 : 0.85);
            const cutoff =
                1 -
                Math.max(
                    0,
                    Math.min(1, (angle - settings.highPassFrequency) / settings.highPassFrequency),
                );
            expect(blendFactor(settings, mip, 7)).toBeCloseTo(
                (settings.intensity + boost) * cutoff,
                14,
            );
        }
    }
});

test("every setting at the end of its range gives each mip a finite factor, the limit of those near it", () => {
    const natural = {
        intensity: 0.15,
        lowFrequencyBoost: 0.7,
        lowFrequencyBoostCurvature: 0.95,
        highPassFrequency: 1,
        compositeMode: BloomCompositeMode.Additive as number,
    };
    const factors = (change: Partial<typeof natural>, mips = 3) =>
        Array.from({ length: mips }, (_, mip) =>
            Number(blendFactor({ ...natural, ...change }, mip, mips - 1).toFixed(6)),
        );
    expect(factors({ lowFrequencyBoostCurvature: 0 })).toEqual([0.15, 0.5, 0.85]);
    expect(factors({ lowFrequencyBoostCurvature: 1 })).toEqual([0.15, 0.85, 0.85]);
    expect(factors({ highPassFrequency: 0 })).toEqual([0.15, 0, 0]);
    expect(factors({ highPassFrequency: 0.5 })).toEqual([0.15, 0.849999, 0]);
    expect(factors({}, 1)).toEqual([0.15]);
    expect(factors({ compositeMode: BloomCompositeMode.EnergyConserving })[2]).toBe(0.745);
});
