import { afterEach, beforeEach, expect, jest, spyOn, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { fakeDevice } from "./device.fixture";
import {
    deviceFailure,
    deviceLost,
    deviceRejected,
    type GpuError,
    type GpuErrorKind,
    observeDevice,
    observedDeviceError,
} from "./gpu";

beforeEach(() => {
    jest.useFakeTimers();
});
afterEach(() => {
    jest.useRealTimers();
});

const turn = () => new Promise((resolve) => setImmediate(resolve));

// The browser's classes, which errors are told apart by.
class GPUValidationError {
    message = "invalid";
}
class GPUOutOfMemoryError {
    message = "out of memory";
}
class GPUInternalError {
    message = "internal";
}
const ERRORS = [GPUValidationError, GPUOutOfMemoryError, GPUInternalError];
/** From the least to the most telling cause. */
const KINDS: GpuErrorKind[] = ["validation", "device-lost", "internal", "out-of-memory"];
const NAMES: Record<GpuErrorKind, string> = {
    validation: "GpuValidationError",
    "device-lost": "GpuDeviceLostError",
    internal: "GpuInternalError",
    "out-of-memory": "GpuOutOfMemoryError",
};

/** Plays one device's errors, loss and orphaned rejections over time, against the one report it owes. */
async function play(seed: number, reports: () => unknown[], paths: Record<string, number>) {
    const draw = randomFrom(seed);
    const log: string[] = [];
    const did = (path: string) => {
        paths[path] = (paths[path] ?? 0) + 1;
        log.push(path);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed ${seed}, after ${log.slice(-16).join(", ")}`).toEqual(want);
    };
    // Dawn has events; an older host has only the handler, which may already be the page's.
    const events = draw(3) > 0;
    const heard: unknown[] = [];
    const fake = fakeDevice(
        events
            ? {}
            : {
                  addEventListener: undefined,
                  onuncapturederror: (event: GPUUncapturedErrorEvent) => heard.push(event.error),
              },
    );
    const { device } = fake;
    const raise = (error: object) => {
        if (events) return fake.raise(error);
        device.onuncapturederror!(
            Object.assign(new Event("uncapturederror"), { error }) as GPUUncapturedErrorEvent,
        );
    };
    check("an unobserved device has no error", observedDeviceError(device), undefined);
    const state = observeDevice(device);
    check("a device is observed once", observeDevice(device), state);
    let resolved: GpuError | undefined;
    void state.error.then((error) => {
        resolved = error;
    });

    let now = 0;
    let lost = false;
    let raised = 0;
    const accepted: GpuErrorKind[] = [];
    let since: number | undefined;
    /** Promises the device dropped: when, and whether its loss came in time to explain them. */
    const orphans: { at: number; outcome?: string; explained?: boolean }[] = [];
    for (let step = 0; step < 16; step++) {
        const action = draw(8);
        if (action < 2) {
            const choice = draw(3);
            const open = since === undefined || now < since + 250;
            did(open ? "error" : "late error");
            raise(new ERRORS[choice]!());
            raised++;
            if (open)
                accepted.push((["validation", "out-of-memory", "internal"] as const)[choice]!);
            since ??= now;
        } else if (action === 2 && !lost) {
            const destroyed = draw(3) === 0;
            did(destroyed ? "destroyed" : "lost");
            fake.lose(destroyed ? "destroyed" : "unknown", "driver hung");
            lost = true;
            for (const orphan of orphans) orphan.explained ??= now < orphan.at + 250;
            if (!destroyed) {
                if (since === undefined || now < since + 250) accepted.push("device-lost");
                since ??= now;
            }
        } else if (action === 3) {
            did(lost ? "orphan of a lost device" : "orphan");
            const orphan: (typeof orphans)[number] = { at: now };
            if (lost) orphan.explained = true;
            orphans.push(orphan);
            deviceRejected(device)("dropped").then(
                () => {
                    orphan.outcome = "explained";
                },
                (reason) => {
                    orphan.outcome = reason;
                },
            );
        } else {
            const ms = draw(200);
            now += ms;
            jest.advanceTimersByTime(ms);
        }
        await turn();
        check("loss is observed at once", deviceLost(device), lost);
        check("the first failure stops the device", state.stopped, since !== undefined);
        check("and is kept", deviceFailure(device)?.kind, accepted[0]);
        const settled = since !== undefined && now >= since + 250;
        const verdict = [...accepted].sort((a, b) => KINDS.indexOf(b) - KINDS.indexOf(a))[0];
        check("one verdict is raised, 250 ms on", resolved?.kind, settled ? verdict : undefined);
        check("and logged once", reports(), settled ? [resolved] : []);
        if (settled) check("under its own name", resolved!.name, NAMES[verdict!]);
        for (const { at, outcome, explained } of orphans)
            check(
                "a dropped promise is explained by a loss, or thrown",
                outcome,
                explained ? "explained" : now >= at + 250 ? "dropped" : undefined,
            );
    }
    if (!events) check("the page's own handler still hears each error", heard.length, raised);
}

test("over generated orders, a device stops at its first error, raises the most telling one once, and explains dropped promises by its loss", async () => {
    const errors = spyOn(console, "error").mockImplementation(() => {});
    const warnings = spyOn(console, "warn").mockImplementation(() => {});
    const paths: Record<string, number> = {};
    try {
        for (let seed = 1; seed <= 200; seed++) {
            errors.mockClear();
            await play(seed, () => errors.mock.calls.map(([error]) => error), paths);
            jest.clearAllTimers();
        }
    } finally {
        errors.mockRestore();
        warnings.mockRestore();
    }
    for (const path of ["error", "late error", "destroyed", "lost", "orphan"])
        expect(paths[path], path).toBeGreaterThan(20);
    expect(paths["orphan of a lost device"]).toBeGreaterThan(20);
});
