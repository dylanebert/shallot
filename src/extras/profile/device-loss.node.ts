import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { losableDevice } from "../../../scripts/device-loss.fixture";
import { expectError, expectWarning } from "../../../scripts/test-console";
import { GpuError, type Plugin } from "../../engine";
import { createApp } from "../../engine/app";
import { ProfilePlugin } from "./index";

setDefaultTimeout(TIMEOUT.node);
await setupGlobals();

test("a device lost while the profiler starts fails the build with the loss, and no unhandled rejection", async () => {
    const { device, destroy } = await losableDevice(["timestamp-query"], true);
    expect(device.features.has("timestamp-query")).toBe(true);
    expectWarning(/adapter with no identity/);
    expectError(/GpuDeviceLostError.*driver hung/);
    // The profiler's probe starts before any initialize, and an earlier plugin can outlast it.
    // Bun fails a test on an unhandled rejection.
    const slow: Plugin = { name: "Slow", initialize: () => Bun.sleep(20) };
    const shown: unknown[] = [];
    try {
        const error = await createApp({
            defaults: false,
            device,
            plugins: [slow, ProfilePlugin],
            loading: { show() {}, update() {}, error: (error) => shown.push(error) },
        }).then(
            () => undefined,
            (error: unknown) => error,
        );
        expect(error).toBeInstanceOf(GpuError);
        expect((error as GpuError).name).toBe("GpuDeviceLostError");
        expect(shown).toEqual([error]);
    } finally {
        destroy();
    }
});
