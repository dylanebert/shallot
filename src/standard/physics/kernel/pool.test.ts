import { expect, test } from "bun:test";
import { actAsPage, FakeWorker, urls } from "./page.fixture";
import { createPool, maxWorkers } from "./pool";

actAsPage();

const SLICE = 1 << 18;
const stackSize = 1 << 22;
const stackTop = 1 << 23;
function subject() {
    const memory = new WebAssembly.Memory({ initial: 1, maximum: 2, shared: true });
    const calls: string[] = [];
    const scheduler = {
        schedulerStart: () => void calls.push("start"),
        schedulerStop: () => void calls.push("stop"),
        schedulerFaultPtr: () => 64,
    };
    const module = {} as WebAssembly.Module;
    const create = () => createPool(module, memory, 3, stackTop, stackSize, scheduler, false, 5);
    return { memory, calls, module, create };
}

test("a page's workers each boot on their own stack slice, and their script's URL is released once they run", async () => {
    const { memory, calls, module, create } = subject();
    const pool = await create();
    const base = stackTop - stackSize;
    expect(FakeWorker.made.map(({ posted }) => posted)).toEqual(
        [0, 1, 2].map((index) => [
            {
                module,
                memory,
                index,
                stackTop: base + (index + 2) * SLICE,
                tlsBase: base + (index + 1) * SLICE,
                testFault: false,
                memoryMaximum: 5,
            },
        ]),
    );
    expect(pool.ready.map(({ index }) => index)).toEqual([0, 1, 2]);
    expect([pool.size, pool.alive]).toEqual([3, true]);
    expect([...urls.values()]).toEqual([false, false, false]);
    expect(calls).toEqual(["start"]);
    pool.checkFault();
    await pool.terminate();
    expect(calls).toEqual(["start", "stop"]);
    expect(pool.alive).toBe(false);
    expect(FakeWorker.made.map(({ terminated }) => terminated)).toEqual([1, 1, 1]);
});

test("a worker that fails to boot stops the others and releases every URL", async () => {
    const { calls, create } = subject();
    FakeWorker.boot = (worker, message) =>
        message.index === 1 ? queueMicrotask(() => worker.onerror!()) : undefined;
    expect(await create().catch((error: Error) => error)).toEqual(
        new Error("worker 1 failed to boot"),
    );
    expect(calls).toEqual(["start", "stop"]);
    expect(FakeWorker.made.map(({ terminated }) => terminated)).toEqual([1, 1, 1]);
    expect([...urls.values()]).toEqual([false, false, false]);
});

test("a worker the page refuses to make stops those already made", async () => {
    const { calls, create } = subject();
    globalThis.Worker = class extends FakeWorker {
        constructor() {
            if (FakeWorker.made.length === 2) throw new Error("refused");
            super();
        }
    } as never;
    expect(await create().catch((error: Error) => error)).toEqual(new Error("refused"));
    expect(calls).toEqual(["start", "stop"]);
    expect(FakeWorker.made.map(({ terminated }) => terminated)).toEqual([1, 1]);
});

test("a fault a worker raises marks the pool dead", async () => {
    const { memory, create } = subject();
    const pool = await create();
    new Int32Array(memory.buffer)[16] = 1;
    expect(() => pool.checkFault()).toThrow(new Error("a physics worker faulted"));
    expect(pool.alive).toBe(false);
});

test("the stack holds the main thread's MiB, a guard slice and a slice for each worker, up to seven", () => {
    expect([0, 1 << 20, (1 << 20) + SLICE, (1 << 20) + 3 * SLICE, 1 << 24].map(maxWorkers)).toEqual(
        [0, 0, 0, 2, 7],
    );
});
