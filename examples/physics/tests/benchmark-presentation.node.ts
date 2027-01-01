import { expect, setDefaultTimeout, test } from "bun:test";
import { createApp, StandardPhysicsPlugin } from "@dylanebert/shallot";
import { DiagnosticsOverlayPlugin, profilerBounds, showProfiler } from "@dylanebert/shallot/extras";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { BenchmarkSamplePlugin } from "../src/benchmarks";
import { EventSamplePlugin } from "../src/events";
import { profilerFits, sceneSwitcher } from "../src/sample";

setDefaultTimeout(TIMEOUT.node);
const plugins = [StandardPhysicsPlugin, EventSamplePlugin, BenchmarkSamplePlugin];
test("Benchmark entry shows the profiler, F3 overrides it, and leaving restores either prior state", async () => {
    const window = new EventTarget();
    const previous = Object.getOwnPropertyDescriptor(globalThis, "window");
    Object.defineProperty(globalThis, "window", { configurable: true, value: window });
    const app = await createApp({ defaults: false, plugins });
    try {
        DiagnosticsOverlayPlugin.initialize!(app.world);
        expect(profilerBounds(app.world)).toBeUndefined();
        let fits = true;
        const select = sceneSwitcher(app.world, undefined, () =>
            profilerFits({ left: 0, top: 0, right: 100, bottom: 100 }, [
                { left: 10, top: 10, right: 10, bottom: 10 },
                fits
                    ? { left: 100, top: 0, right: 200, bottom: 100 }
                    : { left: 50, top: 50, right: 150, bottom: 150 },
            ]),
        );
        for (const visible of [false, true]) {
            fits = false;
            showProfiler(app.world, visible);
            select("hull");
            expect(showProfiler(app.world, visible)).toBe(visible);
            select("boxStack");
            expect(showProfiler(app.world, visible)).toBe(visible);
            fits = true;
            showProfiler(app.world, visible);
            select("hull");
            expect(showProfiler(app.world)).toBe(true);
            fits = false;
            select.reconcileProfiler();
            expect(showProfiler(app.world, visible)).toBe(visible);
            fits = true;
            select("hull");
            expect(showProfiler(app.world)).toBe(true);
            const key = new Event("keydown", { cancelable: true });
            Object.assign(key, { key: "F3", code: "F3" });
            const release = Object.assign(new Event("keyup", { cancelable: true }), {
                key: "F3",
                code: "F3",
            });
            window.dispatchEvent(key);
            window.dispatchEvent(release);
            expect(key.defaultPrevented).toBe(true);
            expect(showProfiler(app.world, false)).toBe(false);
            window.dispatchEvent(key);
            window.dispatchEvent(release);
            fits = false;
            select.reconcileProfiler();
            expect(showProfiler(app.world, false)).toBe(true);
            select("heightField");
            expect(showProfiler(app.world, visible)).toBe(visible);
            fits = true;
            select("hull");
            select("heightField");
            expect(showProfiler(app.world, false)).toBe(true);
            select("boxStack");
            expect(showProfiler(app.world, false)).toBe(visible);
        }
    } finally {
        app.dispose();
        if (previous) Object.defineProperty(globalThis, "window", previous);
        else Reflect.deleteProperty(globalThis, "window");
    }
});
