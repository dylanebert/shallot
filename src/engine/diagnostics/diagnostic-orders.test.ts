import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { Diagnostic, DiagnosticsStore } from "./index";

test("over generated samples, a diagnostic keeps its latest history and the average and smoothing of all it was given", () => {
    for (let seed = 1; seed <= 100; seed++) {
        const draw = randomFrom(seed);
        const maxHistoryLength = 1 + draw(6);
        const smoothingFactor = [undefined, 0, 0.5][draw(3)];
        const diagnostic = new Diagnostic("test", { maxHistoryLength, smoothingFactor });
        let given: { time: number; value: number }[] = [];
        let smoothed = 0;
        let time = draw(100);
        const log: string[] = [];
        const close = (what: string, got: number | undefined, want: number | undefined) => {
            const same =
                got === undefined || want === undefined
                    ? got === want
                    : Math.abs(got - want) < 1e-9;
            if (!same) expect(got, `${what}; seed ${seed}, after ${log.join(", ")}`).toBe(want!);
        };
        const sample = (value: number) => {
            const last = given.at(-1);
            const factor = smoothingFactor ?? 2 / 21;
            if (!Number.isNaN(value)) {
                const share = !last || factor === 0 ? 1 : (time - last.time) / factor;
                smoothed += Math.min(1, Math.max(0, share)) * (value - smoothed);
            }
            given.push({ time, value });
        };
        for (let step = 0; step < 40; step++) {
            const action = draw(12);
            // Time can stand still, and a clock can step back.
            time += (draw(40) - 4) / 100;
            const value = draw(8) ? draw(1000) / 10 : Number.NaN;
            log.push(`${action} ${time} ${value}`);
            if (action === 0) diagnostic.isEnabled = !diagnostic.isEnabled;
            else if (action === 1 && draw(3) === 0) {
                diagnostic.clearHistory();
                given = [];
                smoothed = 0;
            } else if (action === 2) {
                // Zeros that will all leave the history, folded into one: their last time and their decay.
                const sample64 = new Float64Array([time, 0.5]);
                const before = smoothed;
                diagnostic.foldZeroMeasurements(sample64);
                if (diagnostic.isEnabled) {
                    sample(0);
                    smoothed = before * 0.5;
                }
            } else {
                diagnostic.addMeasurement(time, value);
                if (diagnostic.isEnabled) sample(value);
            }
            const kept = given.slice(-maxHistoryLength);
            expect([...diagnostic.measurements()]).toEqual(kept);
            expect(diagnostic.measurement()).toEqual(kept.at(-1));
            expect(diagnostic.value()).toBe(kept.at(-1)?.value);
            expect(diagnostic.historyLength).toBe(kept.length);
            const sum = kept.reduce((all, { value }) => all + (Number.isNaN(value) ? 0 : value), 0);
            close("average", diagnostic.average(), kept.length ? sum / kept.length : undefined);
            close("smoothed", diagnostic.smoothed(), kept.length ? smoothed : undefined);
        }
    }
});

test("a store registers a path at its first record, on the page's clock unless given a time, and forgets it on removal", () => {
    const store = DiagnosticsStore.create();
    const before = performance.now() / 1000;
    store.record("a", 1, undefined, "ms");
    store.record("a", 2, 7, "ignored");
    store.record("b", 3, 8);
    const [clocked, timed] = [...store.get("a")!.measurements()];
    expect(clocked!.time).toBeWithin(before, performance.now() / 1000 + 1e-9);
    expect([clocked!.value, timed]).toEqual([1, { time: 7, value: 2 }]);
    expect([...store.iter()].map(({ path, suffix }) => [`${path}`, suffix])).toEqual([
        ["a", "ms"],
        ["b", ""],
    ]);
    store.remove("a");
    expect(store.get("a")).toBeUndefined();
});

test("a diagnostic refuses a history or smoothing that means nothing", () => {
    for (const maxHistoryLength of [0, -1, 1.5, Number.NaN])
        expect(() => new Diagnostic("a", { maxHistoryLength })).toThrow(
            "Diagnostic history length must be positive",
        );
    for (const smoothingFactor of [-1, Number.NaN, Infinity])
        expect(() => new Diagnostic("a", { smoothingFactor })).toThrow(
            "Diagnostic smoothing factor must be finite and nonnegative",
        );
});
