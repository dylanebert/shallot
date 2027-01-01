import { expect, spyOn, test } from "bun:test";
import { Clips, play, registerClip, Sound } from "../../core/audio";
import { AudioOutput } from "../../core/audio/output";
import { Devices } from "../../core/input";
import { createApp, World } from "../../engine";
import * as headless from "./host.headless";
import { decodeClip, disposeAudio, initializeAudio, startAudio } from "./host.web";
import { reconcileAudio } from "./runtime";
import { SAMPLE_RATE, type Worklet, webAudio } from "./web-audio.fixture";

const settled = (pending: Promise<unknown>) =>
    Promise.race([pending.then(() => true), Bun.sleep(200).then(() => false)]);

/** Runs over a World and the fake Web Audio, and returns what was logged as an error. */
async function withAudio(
    run: (world: World, host: ReturnType<typeof webAudio>) => Promise<void>,
    worklet: Worklet = "runs",
): Promise<string[]> {
    const host = webAudio(worklet);
    const world = new World();
    world.registry.register(Sound);
    const errors: string[] = [];
    const log = spyOn(console, "error").mockImplementation((...args) => {
        errors.push(args.map(String).join(" "));
    });
    try {
        await run(world, host);
        return errors;
    } finally {
        if (!world.disposed) world.dispose();
        log.mockRestore();
        host.restore();
    }
}

const level = (value: number, length = 48000) => new Float32Array(length).fill(value);

test("a World's audio is its own context and bus while it runs, and leaves nothing behind", async () => {
    const clear = spyOn(globalThis, "clearInterval");
    const errors = await withAudio(async (world, host) => {
        await startAudio(world);
        const { context } = host;
        const output = world.resource(AudioOutput);
        expect(output).toEqual({ context, bus: context.node } as never);
        expect(context.node!.outputs).toEqual([context.destination]);
        expect(context.sources).toBe(1);
        const { audio } = world.resource(Devices);
        expect(audio.context).toBe("running");

        // What another node feeds the bus is heard with the clips.
        play(world, registerClip(world, level(0.25), SAMPLE_RATE), { loop: true });
        reconcileAudio(world);
        const [left, right] = context.node!.render(40, [level(0.1, 128), level(0.2, 128)]);
        expect(left).toBeCloseTo(0.35, 4);
        expect(right).toBeCloseTo(0.45, 4);

        clear.mockClear();
        world.dispose();
        expect(context.closes).toBe(1);
        expect(output).toEqual({ context: null, bus: null });
        expect(audio.context).toBe("closed");
        expect(context.node!.outputs).toEqual([]);
        expect(context.sources).toBe(0);
        expect(clear).toHaveBeenCalledTimes(1);
        host.document.dispatchEvent(new Event("keydown"));
        host.document.dispatchEvent(new Event("visibilitychange"));
        host.mediaDevices.dispatchEvent(new Event("devicechange"));
        context.node!.reply({ type: "heartbeat" });
        expect(context.resumes).toBe(0);
        expect(context.node!.outputs).toEqual([]);
    });
    clear.mockRestore();
    expect(errors).toEqual([]);
});

test("audio that cannot start says why, closes its context and drops once Sounds, and the app runs on", async () => {
    const failed = "audio initialization failed: Error: ";
    for (const [worklet, message] of [
        ["refuses", `${failed}audio worklet initialization failed: Error: no memory`],
        ["crashes", `${failed}audio worklet processor failed`],
        ["garbles", `${failed}audio worklet message failed to deserialize`],
        ["module", `${failed}no module`],
    ] as const) {
        const errors = await withAudio(
            async (world, host) => {
                if (worklet === "module")
                    host.module = async () => {
                        throw new Error("no module");
                    };
                await startAudio(world);
                expect(host.context.closes).toBe(1);
                expect(world.resource(AudioOutput)).toEqual({ context: null, bus: null });
                expect(world.resource(Devices).audio.context).toBe("closed");
                const clip = registerClip(world, level(0.25));
                const [once, loop] = [play(world, clip), play(world, clip, { loop: true })];
                reconcileAudio(world);
                expect([once, loop].map((eid) => world.exists(eid))).toEqual([false, true]);
            },
            worklet === "module" ? "runs" : worklet,
        );
        expect(errors).toEqual([message]);
    }
});

test("without Web Audio nothing starts or plays, and once Sounds do not pile up", async () => {
    const errors = await withAudio(async (world, host) => {
        host.restore();
        await startAudio(world);
        await headless.startAudio(world);
        expect(host.contexts).toEqual([]);
        expect(world.resource(Devices).audio.context).toBe("none");
        const clip = registerClip(world, level(0.25));
        play(world, clip, { loop: true });
        for (let i = 0; i < 3; i++) play(world, clip);
        reconcileAudio(world);
        expect([...world.query([Sound])]).toHaveLength(1);
        const refusal = new Error("AudioContext is not available to decode clips");
        expect(await decodeClip(world, "/a.wav").catch((error) => error)).toEqual(refusal);
        expect(await headless.decodeClip(world, "/a.wav").catch((error) => error)).toEqual(refusal);
    });
    expect(errors).toEqual([]);
});

test("a World disposed while its audio starts, or fails to, ends the wait and closes the context once", async () => {
    for (const when of ["module loads", "module fails", "worklet answers", "it closes"] as const) {
        const errors = await withAudio(
            async (world, host) => {
                const module = Promise.withResolvers<void>();
                if (when.startsWith("module")) host.module = () => module.promise;
                const starting = startAudio(world);
                while (!host.contexts.length || (when === "worklet answers" && !host.context.node))
                    await Bun.sleep(0);
                const { context } = host;
                const close = context.close.bind(context);
                if (when === "it closes")
                    context.close = async () => {
                        const closing = close();
                        world.dispose();
                        return closing;
                    };
                else {
                    await Bun.sleep(1);
                    world.dispose();
                }
                if (when === "module loads") module.resolve();
                if (when === "module fails") module.reject(new Error("context closed"));
                expect(await settled(starting)).toBe(true);
                expect(context.closes).toBe(1);
                expect(context.node === undefined).toBe(when.startsWith("module"));
                await Bun.sleep(0);
            },
            when === "it closes" ? "crashes" : when === "worklet answers" ? "silent" : "runs",
        );
        expect(errors).toEqual(
            when === "it closes"
                ? ["audio initialization failed: Error: audio worklet processor failed"]
                : [],
        );
    }
});

test("an app whose World is disposed before its worklet answers does not hold up the next", async () => {
    await withAudio(async (_, host) => {
        let world!: World;
        const first = createApp({
            defaults: false,
            plugins: [
                {
                    name: "Audio",
                    initialize(built) {
                        world = built;
                        return startAudio(built);
                    },
                },
            ],
        });
        while (!host.contexts.length || !host.context.node) await Bun.sleep(0);
        world.dispose();
        expect(await settled(first.catch(() => {}))).toBe(true);
        const next = await createApp({ defaults: false, plugins: [] });
        next.dispose();
    }, "silent");
});

test("a suspended context resumes on each gesture a browser accepts, and only while suspended", async () => {
    await withAudio(async (world, host) => {
        host.initialState = "suspended";
        await initializeAudio(world);
        const { context } = host;
        const { audio } = world.resource(Devices);
        const gesture = (type: string, pointerType?: string) => {
            const before = context.resumes;
            host.document.dispatchEvent(Object.assign(new Event(type), { pointerType }));
            return context.resumes - before;
        };
        const gestures = [
            ["pointerdown", "mouse", 1],
            ["pointerdown", "touch", 0],
            ["pointerup", "touch", 1],
            ["touchend", undefined, 1],
            ["keydown", undefined, 1],
            ["click", "mouse", 1],
        ] as const;
        const resumed = () => gestures.map(([type, pointer]) => gesture(type, pointer));
        const all = gestures.map(([, , want]) => want);
        const none = gestures.map(() => 0);
        expect(audio.context).toBe("suspended");
        expect(resumed()).toEqual(all);
        context.become("running");
        expect(audio.context).toBe("running");
        expect(resumed()).toEqual(none);
        // An interrupted context, as iOS reports one, is suspended to a game.
        context.become("interrupted" as AudioContextState);
        expect(audio.context).toBe("suspended");
        expect(resumed()).toEqual(all);
        await disposeAudio(world);
        expect(resumed()).toEqual(none);
    });
});

test("a context that suspends drops its once Sounds before the next frame", async () => {
    await withAudio(async (world, host) => {
        await initializeAudio(world);
        const clip = registerClip(world, level(0.25));
        const [once, loop] = [play(world, clip), play(world, clip, { loop: true })];
        host.context.become("suspended");
        expect([once, loop].map((eid) => world.exists(eid))).toEqual([false, true]);
    });
});

test("the mix is reconnected, once, when the page shows, a device changes or the worklet falls silent", async () => {
    const beats: (() => void)[] = [];
    const interval = spyOn(globalThis, "setInterval").mockImplementation(((beat: () => void) => {
        beats.push(beat);
        return 1;
    }) as never);
    let now = 1000;
    const clock = spyOn(performance, "now").mockImplementation(() => now);
    try {
        await withAudio(async (world, host) => {
            await initializeAudio(world);
            const { context } = host;
            const node = context.node!;
            const reconnects = (act: () => void) => {
                // A route the browser dropped.
                node.outputs = [];
                act();
                return node.outputs;
            };
            const on = [context.destination];
            const visibility = (state: string) => () => {
                host.document.visibilityState = state;
                host.document.dispatchEvent(new Event("visibilitychange"));
            };
            expect(reconnects(visibility("hidden"))).toEqual([]);
            expect(context.resumes).toBe(0);
            expect(reconnects(visibility("visible"))).toEqual(on);
            expect(context.resumes).toBe(1);
            const change = () => host.mediaDevices.dispatchEvent(new Event("devicechange"));
            expect(reconnects(change)).toEqual(on);
            change();
            expect(node.outputs).toEqual(on);

            const beat = () => beats[0]!();
            now += 3000;
            expect(reconnects(beat)).toEqual([]);
            now += 1;
            expect(reconnects(beat)).toEqual(on);
            expect(reconnects(beat)).toEqual([]);
            now += 3001;
            node.reply({ type: "heartbeat" });
            expect(reconnects(beat)).toEqual([]);
            now += 3001;
            context.become("suspended");
            expect(reconnects(beat)).toEqual([]);
        });
    } finally {
        interval.mockRestore();
        clock.mockRestore();
    }
});

test("an error the worklet reports while it runs is logged", async () => {
    const errors = await withAudio(async (world, host) => {
        await initializeAudio(world);
        host.context.node!.reply({ type: "error", message: "trap" });
    });
    expect(errors).toEqual(["audio worklet error: trap"]);
});

test("a decoded clip keeps its channels and rate, on the World's context or one closed after it", async () => {
    await withAudio(async (world, host) => {
        let fetched = spyOn(globalThis, "fetch");
        const decode = async (response: Response, decoded: () => unknown) => {
            fetched = spyOn(globalThis, "fetch").mockImplementation(
                (async () => response) as never,
            );
            Object.assign(globalThis.AudioContext.prototype, {
                decodeAudioData: async () => decoded(),
            });
            return decodeClip(world, "/a.wav").catch((error) => String(error));
        };
        const channels = [new Float32Array([0.5]), new Float32Array([0.25])];
        const audio = () => ({
            numberOfChannels: 2,
            sampleRate: 22050,
            getChannelData: (i: number) => channels[i],
        });
        const bytes = () => new Response(new ArrayBuffer(4));
        const missing = () => new Response("", { status: 404, statusText: "Not Found" });
        const corrupt = () => {
            throw new Error("corrupt");
        };
        try {
            for (const own of [false, true]) {
                if (own) {
                    fetched.mockRestore();
                    await initializeAudio(world);
                }
                const made = host.contexts.length;
                const clip = (await decode(bytes(), audio)) as number;
                const { sampleRate, channels: kept } = world.resource(Clips)[clip]!;
                expect({ sampleRate, kept: [...kept] }).toEqual({
                    sampleRate: 22050,
                    kept: channels,
                });
                expect(await decode(missing(), audio)).toBe(
                    "Error: failed to fetch clip: 404 Not Found",
                );
                expect(await decode(bytes(), corrupt)).toBe("Error: corrupt");
                expect(host.contexts.length - made).toBe(own ? 0 : 3);
                expect(host.contexts.slice(0, 3).map(({ closes }) => closes)).toEqual([1, 1, 1]);
            }
            expect(host.context.closes).toBe(0);
        } finally {
            fetched.mockRestore();
        }
    });
});
