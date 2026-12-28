import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { expectError } from "../../../scripts/test-console";
import type { World } from "../../engine";
import { deviceRejected, retire } from "../../engine/runtime";
import { acquireCanvasTexture, type View } from "./view";

setDefaultTimeout(TIMEOUT.node);

const dropped = () => new DOMException("Instance dropped in popErrorScope", "OperationError");

/** A device whose pending promises all reject; lose resolves its loss. */
function rejectingDevice() {
    let resolve!: (info: GPUDeviceLostInfo) => void;
    const lost = new Promise<GPUDeviceLostInfo>((yes) => {
        resolve = yes;
    });
    const device = {
        lost,
        limits: { maxTextureDimension2D: 8192 },
        pushErrorScope() {},
        popErrorScope: () => Promise.reject(dropped()),
        queue: { onSubmittedWorkDone: () => Promise.reject(dropped()) },
    } as unknown as GPUDevice;
    return {
        device,
        lose: () => resolve({ reason: "unknown", message: "driver hung" } as GPUDeviceLostInfo),
    };
}

function acquire(device: GPUDevice): void {
    const texture = { width: 320, height: 200 } as GPUTexture;
    const context = { getCurrentTexture: () => texture } as unknown as GPUCanvasContext;
    const view = { context, canvas: { width: 320, height: 200 }, width: 320, height: 200 };
    const world = { gpu: { device } } as World;
    expect(acquireCanvasTexture(world, view as unknown as View)).toBe(texture);
}

// Bun fails a test on an unhandled rejection, so each waits past the 250 ms a loss may trail.
for (const order of ["before", "after"] as const) {
    test(`a canvas acquisition rejected ${order} its device's loss is not unhandled`, async () => {
        expectError(/GpuDeviceLostError.*driver hung/);
        const { device, lose } = rejectingDevice();
        if (order === "after") lose();
        acquire(device);
        if (order === "before") setTimeout(lose, 5);
        await Bun.sleep(300);
    });

    test(`a buffer retirement rejected ${order} its device's loss is not unhandled`, async () => {
        expectError(/GpuDeviceLostError.*driver hung/);
        const { device, lose } = rejectingDevice();
        if (order === "after") lose();
        retire(device, { destroy() {} });
        if (order === "before") setTimeout(lose, 5);
        await Bun.sleep(300);
    });
}

test("a rejection on a device that is not lost keeps its reason", async () => {
    const { device } = rejectingDevice();
    const reason = dropped();
    const surfaced = await deviceRejected(device)(reason).then(
        () => undefined,
        (error: unknown) => error,
    );
    expect(surfaced).toBe(reason);
});

test("a retired buffer is destroyed once submitted work completes", async () => {
    let complete!: () => void;
    const done = new Promise<void>((resolve) => {
        complete = resolve;
    });
    const device = { queue: { onSubmittedWorkDone: () => done } } as unknown as GPUDevice;
    let destroyed = 0;
    retire(device, { destroy: () => destroyed++ });
    await Promise.resolve();
    expect(destroyed).toBe(0);
    complete();
    await done;
    await Promise.resolve();
    expect(destroyed).toBe(1);
});
