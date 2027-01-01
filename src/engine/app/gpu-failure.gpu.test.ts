import { beforeAll, expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { losableDevice } from "../../../scripts/device-loss.fixture";
import { expectError, expectWarning } from "../../../scripts/test-console";
import { GpuError } from "../runtime";
import { createApp } from "./index";

setDefaultTimeout(TIMEOUT.gpu);
beforeAll(setupGlobals);

/** Builds one plugin's warm on device; returns what the build threw and what loading showed. */
async function warmFailure(device: GPUDevice, warm: () => void) {
    const shown: unknown[] = [];
    const error = await createApp({
        defaults: false,
        device,
        plugins: [{ name: "Warmed", gpu: {}, warm }],
        loading: { show() {}, update() {}, error: (error) => shown.push(error) },
    }).then(
        () => undefined,
        (error: unknown) => error as Error,
    );
    return { error, shown };
}

test("a device lost during warm fails the build with the loss, not the pipeline warm", async () => {
    const { device, arm, destroy } = await losableDevice([], false);
    expectWarning(/adapter with no identity/);
    expectError(/GpuDeviceLostError.*driver hung/);
    try {
        const { error, shown } = await warmFailure(device, arm);
        expect(error).toBeInstanceOf(GpuError);
        expect(error!.name).toBe("GpuDeviceLostError");
        expect(shown).toEqual([error]);
    } finally {
        destroy();
    }
});

test("a pipeline that fails validation while the device lives still names itself, at once", async () => {
    const { device, destroy } = await losableDevice([], false);
    expectWarning(/adapter with no identity/);
    const timers = spyOn(globalThis, "setTimeout");
    try {
        const { error, shown } = await warmFailure(device, () => {
            const module = device.createShaderModule({
                label: "broken-module",
                code: "@compute @workgroup_size(1) fn main() {}",
            });
            device.createComputePipeline({
                label: "broken-pipeline",
                layout: "auto",
                compute: { module, entryPoint: "absent" },
            });
        });
        expect(error!.name).toBe("GpuDiagnosticError");
        expect(error!.message).toContain("broken-pipeline");
        expect(shown).toEqual([error]);
        // The device's verdict window is the build's only possible wait.
        expect(timers.mock.calls.filter(([, delay]) => delay === 250)).toEqual([]);
    } finally {
        timers.mockRestore();
        destroy();
    }
});
