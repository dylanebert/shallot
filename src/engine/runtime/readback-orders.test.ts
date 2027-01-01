import { afterEach, beforeEach, expect, jest, spyOn, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { observeDevice } from "./gpu";
import { type ControlledSlot, controlledReadback } from "./readback.fixture";

beforeEach(() => {
    jest.useFakeTimers();
});
afterEach(() => {
    jest.useRealTimers();
});

const turn = () => new Promise((resolve) => setImmediate(resolve));

interface Staging {
    slot: ControlledSlot;
    size: number;
    /** The request it serves, until that settles. */
    request?: Request;
    idleSince: number;
}
interface Request {
    label: string;
    stamp: { frame: number; fixedTick: number };
    settled: Promise<{ bytes: ArrayBuffer; frame: number; fixedTick: number } | string>;
}

/** Plays one pool through random requests, mappings, frames and failures, against the staging and results it owes. */
async function play(seed: number, paths: Record<string, number>) {
    const draw = randomFrom(seed);
    const log: string[] = [];
    const did = (path: string, detail: unknown = "") => {
        paths[path] = (paths[path] ?? 0) + 1;
        log.push(`${path} ${detail}`);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed ${seed}, after ${log.slice(-16).join(", ")}`).toEqual(want);
    };
    await controlledReadback(async (world, slots, fake) => {
        const observed = draw(3) > 0;
        if (observed) observeDevice(fake.device);
        const pool = world.readback;
        let staging: Staging[] = [];
        /** Results already given, which later use of their staging must not change. */
        const given: { bytes: ArrayBuffer; want: number[] }[] = [];
        let unused = 10;
        let named = 0;
        /** The observer's first error, which each later request is refused with. */
        let stopped: string | undefined;
        let over = false;

        const failed = ({ label, stamp }: Pick<Request, "label" | "stamp">, cause: string) =>
            `${label}: frame ${stamp.frame} tick ${stamp.fixedTick} readback failed: ${cause}`;
        const stampNow = () => ({ frame: world.gpu.frame, fixedTick: world.time.fixedTick });
        const send = (size: number, label: string, encode = () => {}) =>
            pool.request(size, label, encode).catch((error: Error) => error.message);
        const release = (entries: Staging[]) => {
            for (const { slot } of entries)
                check("released staging is destroyed", slot.destroyed, true);
            staging = staging.filter((entry) => !entries.includes(entry));
        };
        const reject = async (entries: Staging[], cause: string) => {
            for (const { request } of entries)
                check("a request rejects", await request!.settled, failed(request!, cause));
            release(entries);
            if (entries.length > 0 && unused === 0) expire();
        };
        const busy = () => staging.filter(({ request }) => request);
        const expire = () =>
            release(
                staging.filter(
                    ({ request, idleSince }) => !request && world.gpu.frame - idleSince >= unused,
                ),
            );
        const finish = async (entry: Staging, want: number[]) => {
            const { request } = entry;
            const result = await request!.settled;
            if (typeof result === "string") return check("a mapped request resolves", result, "");
            const { bytes, ...stamp } = result;
            check("a result is stamped with its copy", stamp, request!.stamp);
            given.push({ bytes, want });
            entry.request = undefined;
            entry.idleSince = world.gpu.frame;
            if (unused === 0) expire();
        };

        for (let step = 0; step < 30; step++) {
            const action = draw(24);
            const entry = busy()[draw(Math.max(busy().length, 1))];
            const label = `r${named++}`;
            const stamp = stampNow();
            if (action < 8) {
                const size = 4 << draw(2);
                const reused = staging.find((other) => !other.request && other.size === size);
                const count = slots.length;
                const settled = send(size, label);
                if (stopped || over) {
                    did(stopped ? "refused after an error" : "refused after disposal");
                    check(
                        "a stopped pool refuses",
                        await settled,
                        stopped && !world.disposed
                            ? failed({ label, stamp }, stopped)
                            : `${label}: readback world or device is disposed`,
                    );
                    check("a refusal allocates nothing", slots.length, count);
                    continue;
                }
                did(reused ? "reuse" : "allocate", label);
                check("idle staging of its size is reused", slots.length, count + (reused ? 0 : 1));
                const held = reused ?? { slot: slots.at(-1)!, size, idleSince: 0 };
                if (!reused) staging.push(held);
                held.request = { label, stamp, settled };
            } else if (action < 13 && entry) {
                did("map", entry.request!.label);
                const bytes = Array.from({ length: entry.size }, () => draw(256));
                entry.slot.resolve(bytes);
                await finish(entry, bytes);
            } else if (action === 13 && entry) {
                did("map rejected");
                entry.slot.reject(new Error("unmappable"));
                await reject([entry], "unmappable");
            } else if (action < 18) {
                did("frame");
                world.step(draw(2) / 60);
                if (!over) expire();
            } else if (action === 18) {
                expect(() => world.step(-1)).toThrow("deltaTime");
            } else if (action === 19) {
                unused = draw(4);
                pool.maxUnusedFrames = unused;
            } else if (action === 20 && !over && !stopped) {
                did("encode throws");
                const count = staging.length;
                check(
                    "a failed copy rejects",
                    await send(12, label, () => {
                        throw new Error("encode");
                    }),
                    failed({ label, stamp }, "encode"),
                );
                check("its staging is destroyed", slots.at(-1)!.destroyed, true);
                if (unused === 0) expire();
                else check("and leaves the pool", pool.allocated, count);
            } else if (action === 21 && draw(3) === 0) {
                // A mapping that lands in the same turn does not save a request from the error.
                did("error");
                entry?.slot.resolve(Array(entry.size).fill(0));
                fake.raise({ message: `error ${step}` });
                await reject(busy(), `error ${step}`);
                if (observed) stopped ??= `error ${step}`;
            } else if (action === 22 && draw(4) === 0 && !over) {
                const reason = draw(2) ? "destroyed" : "unknown";
                const message = draw(2) ? "driver hung" : "";
                did("loss", reason);
                fake.lose(reason, message);
                await turn();
                await reject(busy(), message || "GPU device lost");
                release(staging);
                if (observed && reason !== "destroyed")
                    stopped ??= `GPU device lost ${reason}: ${message}`;
                over = true;
            } else if (action === 23 && step > 20 && !world.disposed) {
                did("disposal");
                entry?.slot.resolve(Array(entry.size).fill(0));
                world.dispose();
                if (!over) {
                    await reject(busy(), "readback world disposed");
                    release(staging);
                }
                over = true;
                // A disposed World runs no more frames.
                break;
            }
            await turn();
            check("the pool counts its staging", pool.allocated, staging.length);
            for (const { slot } of staging) check("held staging is live", slot.destroyed, false);
        }
        if (over) {
            const settled = await send(4, "last");
            if (world.disposed)
                check("disposal refuses", settled, "last: readback world or device is disposed");
        }
        for (const { bytes, want } of given)
            check("a result keeps its bytes", [...new Uint8Array(bytes)], want);
        world.dispose();
        await Promise.all(busy().map(({ request }) => request!.settled));
        for (const { slot } of staging) check("disposal frees staging", slot.destroyed, true);
    });
}

test("over generated orders, each readback gets its own bytes and stamp or one named error, and staging is reused, idles out and is freed", async () => {
    const errors = spyOn(console, "error").mockImplementation(() => {});
    const warnings = spyOn(console, "warn").mockImplementation(() => {});
    const paths: Record<string, number> = {};
    try {
        for (let seed = 1; seed <= 100; seed++) await play(seed, paths);
    } finally {
        errors.mockRestore();
        warnings.mockRestore();
    }
    for (const path of [
        ...["reuse", "map", "map rejected", "encode throws", "error", "loss", "disposal"],
        ...["refused after an error", "refused after disposal"],
    ])
        expect(paths[path], path).toBeGreaterThan(10);
});

test("a request or an idle count outside its range is refused", async () => {
    await controlledReadback(async (world, slots) => {
        const pool = world.readback;
        for (const size of [0, -4, 2, 6, 4.5, Number.NaN, 2 ** 20 + 4])
            await expect(pool.request(size, "sized", () => {})).rejects.toThrow(
                "sized: readback size must be a positive multiple of 4 within device.limits.maxBufferSize",
            );
        for (const count of [-1, 0.5, Number.NaN])
            expect(() => {
                pool.maxUnusedFrames = count;
            }).toThrow("readback maxUnusedFrames must be a non-negative integer");
        expect(pool.maxUnusedFrames).toBe(10);
        expect(slots).toEqual([]);
    });
});
