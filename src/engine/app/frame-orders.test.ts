import { afterAll, beforeAll, expect, spyOn, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { fakeDevice, fakeGpuWorld } from "../runtime/device.fixture";
import { type App, runApp } from "./index";

/** The clock, timers and page events the loop reads, driven by hand. */
const host = {
    now: 0,
    frames: [] as ((timestamp?: number) => void)[],
    timers: [] as { at: number; run: () => void }[],
    startups: [] as { kind: string }[],
};
const replaced: [object, string, unknown][] = [
    [performance, "now", () => host.now],
    [
        globalThis,
        "setTimeout",
        (run: () => void, delay = 0) => {
            if (delay === 0) host.frames.push(run);
            else host.timers.push({ at: host.now + delay, run });
        },
    ],
    [
        globalThis,
        "window",
        { dispatchEvent: (event: CustomEvent) => void host.startups.push(event.detail) },
    ],
];
const previous = replaced.map(([owner, name]) => Object.getOwnPropertyDescriptor(owner, name));
beforeAll(() => {
    for (const [owner, name, value] of replaced)
        Object.defineProperty(owner, name, { configurable: true, writable: true, value });
});
afterAll(() => {
    for (const [i, [owner, name]] of replaced.entries())
        if (previous[i]) Object.defineProperty(owner, name, previous[i]);
        else Reflect.deleteProperty(owner, name);
});

const turn = () => new Promise((resolve) => setImmediate(resolve));

/** Plays one running app through random frames, fences, failures and disposal, against the steps and waits it owes. */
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
    Object.assign(host, { now: 1000 + draw(1000), frames: [], timers: [], startups: [] });
    const hasGpu = draw(4) > 0;
    const fake = fakeDevice();
    const shown: unknown[] = [];
    /** What the next step does. */
    let during: (() => void) | undefined;
    const steps: number[] = [];
    const waits: number[] = [];
    const sink = (ms: number) => void waits.push(ms);
    /** The fences the device has not settled, oldest first. */
    const fences: { issued?: number; fence: PromiseWithResolvers<void> }[] = [];
    let latest: Promise<void> | undefined;

    const building = runApp({
        defaults: false,
        plugins: [
            {
                name: "Fake",
                initialize(world) {
                    if (!hasGpu) return;
                    const { gpu } = fakeGpuWorld(fake.device);
                    world.attachGpu({
                        ...gpu,
                        pending: () => fences.length,
                        sync() {
                            throw new Error("the loop waits on the World's fence, not its own");
                        },
                    });
                },
            },
        ],
        loading: { show() {}, update() {}, error: (error) => shown.push(error) },
    });
    const app: App = await building;
    const { world } = app;
    world.step = (dt) => {
        steps.push(dt!);
        during?.();
    };
    Object.defineProperty(world, "frameFence", { get: () => latest });

    let last: number | undefined;
    let wait = 0;
    let started = false;
    let stopped = false;
    let disposed = false;
    let failure: { at: number; message: string } | undefined;
    /** What the screen owes, once the failure's verdict settles. */
    let owed: string[] | undefined;
    for (let step = 0; step < 40; step++) {
        const action = draw(20);
        host.now += draw(30);
        if (action < 11) {
            const callback = host.frames.shift();
            if (!callback) {
                check("only a stopped loop schedules no frame", stopped, true);
                continue;
            }
            steps.length = waits.length = 0;
            // A page's timestamp is its frame's start, so it can precede the clock or the last one.
            const timestamp = draw(4) ? host.now - draw(40) : undefined;
            const t = timestamp ?? host.now;
            const held = fences.length >= 6;
            const kind = draw(10);
            const issues = hasGpu && draw(4) > 0;
            const fence = Promise.withResolvers<void>();
            let ran = 0;
            during = () => {
                ran++;
                host.now += draw(5);
                // A nested event loop runs the next frame inside this one.
                if (kind === 0) host.frames.shift()!(host.now);
                if (kind === 1) throw new Error("step");
                latest = issues ? fence.promise : undefined;
            };
            let thrown: unknown;
            try {
                callback(timestamp);
            } catch (error) {
                thrown = error;
            }
            if (stopped) {
                did("frame after the end");
                check("a stopped loop ends", [steps, host.frames.length], [[], 0]);
                continue;
            }
            check("each frame schedules one more", host.frames.length, 1);
            if (held) {
                did("held");
                check("six frames in flight hold the next", [steps, waits], [[], []]);
                continue;
            }
            did(kind === 0 ? "nested" : kind === 1 ? "throws" : "frame", t);
            check("a frame steps by the time since the last one", steps, [
                last === undefined ? 0 : Math.max(0, t - last) / 1000,
            ]);
            check(
                "the sink gets the latest fence's wait",
                waits,
                world.fenceWaitSink ? [wait] : [],
            );
            check("the step ran once", ran, 1);
            wait = 0;
            last = t;
            if (kind === 1) {
                check("a throw leaves the loop running", (thrown as Error).message, "step");
                continue;
            }
            started ||= steps[0]! > 0;
            if (issues) fences.push({ issued: world.fenceWaitSink && host.now, fence });
        } else if (action < 15 && fences.length > 0) {
            const { fence, issued } = fences.shift()!;
            if (draw(5)) {
                did("fence");
                fence.resolve();
                if (issued !== undefined) wait = host.now - issued;
            } else {
                did("fence rejected");
                fence.promise.catch(() => {});
                fence.reject(new Error("fence"));
            }
            await turn();
        } else if (action === 15) {
            world.fenceWaitSink = world.fenceWaitSink ? undefined : sink;
        } else if (action === 16 && (failure || draw(4) === 0)) {
            did("disposed");
            if (draw(2)) app.dispose();
            else world.dispose();
            stopped = disposed = true;
        } else if (action === 17 && draw(4) === 0 && hasGpu) {
            did("error");
            fake.raise({ message: `error ${step}` });
            failure ??= { at: host.now, message: `error ${step}` };
            stopped = true;
        } else if (action === 18 && draw(4) === 0 && hasGpu && !stopped) {
            did("destroyed");
            fake.lose("destroyed", "");
            await turn();
            stopped = true;
        } else if (action === 19) {
            host.now += 250;
        }
        for (const timer of host.timers.splice(0))
            if (timer.at <= host.now) timer.run();
            else host.timers.push(timer);
        await turn();
        if (failure && host.now >= failure.at + 250) owed ??= disposed ? [] : [failure.message];
        if (owed?.length === 0) did("failed after disposal");
        check(
            "a live app's screen shows its first failure once its verdict settles",
            shown.map((error) => (error as Error).message),
            owed ?? [],
        );
        check(
            "the first frame that advances time reports startup",
            host.startups.map(({ kind }) => kind),
            started ? ["app"] : [],
        );
    }
    app.dispose();
}

test("over generated orders, runApp steps by frame timestamps, holds at six frames in flight, and stops on disposal or a GPU failure", async () => {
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
        ...["frame", "held", "nested", "throws", "fence", "fence rejected"],
        ...["disposed", "error", "destroyed", "frame after the end"],
        "failed after disposal",
    ])
        expect(paths[path], path).toBeGreaterThan(5);
});
