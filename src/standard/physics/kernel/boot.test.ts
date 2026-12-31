import { afterEach, expect, spyOn, test } from "bun:test";
import { World } from "../../../engine";
import { createTestWorld, destroyTestWorld, stepTestWorld } from "../testing";
import {
    advanceStep,
    artifact,
    COOP_COEP_HINT,
    init,
    KernelAllocationError,
    kernel,
    kernelState,
    shutdown,
    threads,
    workers,
} from "./kernel";
import { actAsPage, FakeWorker } from "./page.fixture";

actAsPage();
const worlds: World[] = [];
const fresh = () => {
    const world = new World();
    worlds.push(world);
    return world;
};
const isolated = (value: boolean) =>
    Object.defineProperty(globalThis, "crossOriginIsolated", { configurable: true, value });
afterEach(async () => {
    Reflect.deleteProperty(globalThis, "crossOriginIsolated");
    for (const world of worlds.splice(0)) {
        await shutdown(world);
        world.dispose();
    }
});
/** What a page's console says while `run` does its work. */
async function logged(run: () => Promise<unknown>): Promise<string[]> {
    const log = spyOn(console, "log").mockImplementation(() => {});
    try {
        await run();
        return log.mock.calls.map(([line]) => String(line));
    } finally {
        log.mockRestore();
    }
}

test("a page without isolation says why it is single-threaded, unless it asked for that", async () => {
    isolated(false);
    const world = fresh();
    expect(await logged(() => init(world))).toEqual([COOP_COEP_HINT]);
    expect([artifact(world), threads(world), workers(world)]).toEqual(["single", 1, null]);
    const quiet = fresh();
    expect(await logged(() => init(quiet, { threads: 0 }))).toEqual([]);
    expect(artifact(quiet)).toBe("single");
});

test("an isolated page runs the workers it asked for, and keeps stepping once they are released", async () => {
    isolated(true);
    const world = fresh();
    expect(await logged(() => init(world, { threads: 3.9 }))).toEqual([]);
    expect([artifact(world), threads(world), workers(world)?.size]).toEqual(["shared", 3, 2]);
    await shutdown(world);
    expect([artifact(world), threads(world), workers(world)]).toEqual(["shared", 1, null]);
    expect(FakeWorker.made.map(({ terminated }) => terminated)).toEqual([1, 1]);
    const solver = createTestWorld({}, world);
    stepTestWorld(solver, 1 / 60);
    expect(solver.stepIndex).toBe(1);
    destroyTestWorld(solver);
});

test("a page that blocks its workers falls back to one thread and says so", async () => {
    isolated(true);
    FakeWorker.boot = (worker) => queueMicrotask(() => worker.onerror!());
    const world = fresh();
    expect(await logged(() => init(world, { threads: 2 }))).toEqual([
        "physics: running single-threaded. The host blocked the worker pool: worker 0 failed to boot",
    ]);
    expect([artifact(world), threads(world), workers(world)]).toEqual(["single", 1, null]);
});

test("a thread count below one, or not a number, asks for one thread", async () => {
    isolated(true);
    for (const count of [0, 0.5, -2, Number.NaN, Number.POSITIVE_INFINITY]) {
        const world = fresh();
        await init(world, { threads: count });
        expect([artifact(world), threads(world)]).toEqual(["single", 1]);
    }
});

test("a kernel boots once, and is refused while it boots", async () => {
    isolated(false);
    const world = fresh();
    const booting = init(world, { threads: 0 });
    expect(() => kernel(world)).toThrow(new Error("await init() before stepping"));
    expect(init(world, { threads: 4 })).toBe(booting);
    await booting;
    const instance = kernel(world);
    await init(world);
    expect(kernel(world)).toBe(instance);
    // One used before it was asked to boot keeps the kernel its views belong to.
    const lazy = fresh();
    const early = kernel(lazy);
    await init(lazy, { threads: 0 });
    expect(kernel(lazy)).toBe(early);
});

test("a maximum memory that is not whole pages up to 4 GiB is refused", () => {
    for (const maximumMemory of [0, 65535, 65537, 4294967296 + 65536, Number.NaN])
        expect(() => init(fresh(), { maximumMemory })).toThrow(
            new Error(
                "PhysicsWorldDefinition.maximumMemory must be a multiple of 65536 bytes, at most 4294967296 bytes (4 GiB).",
            ),
        );
});

test("a worker's fault poisons its kernel and stops the pool", async () => {
    isolated(true);
    const world = fresh();
    await init(world, { threads: 2 });
    const state = kernelState(world);
    const k = kernel(world);
    const solver = createTestWorld({}, world);
    expect(solver.bodyStore.stateF).toBeInstanceOf(Float32Array);
    // The fake workers run nothing, so the step is the caller's alone.
    state.instance = Object.create(k, { stepAdvance: { value: () => 0 } });
    expect(advanceStep(world)).toBe(0);
    new Int32Array(k.memory.buffer, k.schedulerFaultPtr() >>> 0, 1)[0] = 1;
    expect(() => advanceStep(world)).toThrow(new Error("a physics worker faulted"));
    expect(FakeWorker.made.map(({ terminated }) => terminated)).toEqual([1]);
    expect(workers(world)).toBeNull();
    const dead = new Error(
        "physics kernel is dead: a worker trapped mid-step, so the shared columns hold a partial one",
    );
    expect(() => kernel(world)).toThrow(dead);
    // Nor do views taken before the fault show the partial step.
    expect(() => solver.bodyStore.stateF).toThrow(dead);
});

test("a kernel out of memory names its ceiling and the field that raises it", async () => {
    const world = fresh();
    const maximumMemory = 16 * 1024 * 1024;
    isolated(true);
    await init(world, { threads: 1, maximumMemory });
    expect(artifact(world)).toBe("shared");
    expect(() => kernel(world).hullBuildInputPtr(maximumMemory)).toThrow(
        new KernelAllocationError(
            `physics: shared kernel allocation failed at the ${maximumMemory} byte ceiling; increase PhysicsWorldDefinition.maximumMemory (up to 4294967296 bytes).`,
        ),
    );
});
