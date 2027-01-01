import { expect, test } from "bun:test";
import { Listener, play, registerClip, Sound } from "../../core/audio";
import { Devices } from "../../core/input";
import { VisualCorrection } from "../../core/rendering";
import { GlobalTransform, Transform } from "../../core/transform";
import { createApp, World } from "../../engine";
import { initializeAudio } from "./host.web";
import { AudioRuntime, cachedClipLoader, reconcileAudio, StandardAudioPlugin } from "./runtime";
import { SAMPLE_RATE, webAudio } from "./web-audio.fixture";
import { MAX_VOICES, STRIDE } from "./worklet";

const level = (value: number, length = 48000) => new Float32Array(length).fill(value);

/** A World whose sounds are heard through the real worklet and kernel. */
async function heard(run: (world: World, frame: (blocks?: number) => [number, number]) => void) {
    const host = webAudio();
    const world = new World();
    for (const component of [GlobalTransform, Transform, Sound, Listener, VisualCorrection])
        world.registry.register(component);
    try {
        await initializeAudio(world);
        run(world, (blocks = 32) => {
            reconcileAudio(world);
            return host.context.node!.render(blocks);
        });
    } finally {
        world.dispose();
        host.restore();
    }
}

test("with every voice taken, a new once Sound ends the oldest once Sound and only it, and never a loop", async () => {
    await heard((world, frame) => {
        const clip = registerClip(world, level(2 ** -12, 480000), SAMPLE_RATE);
        const loops = [0, 1].map(() => play(world, clip, { loop: true }));
        const once = Array.from({ length: MAX_VOICES - 2 }, () => play(world, clip));
        frame();
        const alive = (eids: number[]) => eids.filter((eid) => world.exists(eid));
        const refs = once.map((eid) => world.ref(eid));
        const ended = () => refs.flatMap((ref, i) => (world.resolve(ref) ? [] : [i]));
        for (let added = 1; added <= 3; added++) {
            const next = play(world, clip);
            for (let i = 0; i < 4; i++) frame();
            expect(ended()).toEqual(Array.from({ length: added }, (_, i) => i));
            const voice = world.resource(AudioRuntime).slots.find((slot) => slot?.eid === next);
            expect(voice?.stopping).toBe(false);
        }
        // Several at once still take one voice each.
        for (let i = 0; i < 3; i++) play(world, clip);
        for (let i = 0; i < 12; i++) frame();
        expect(ended()).toEqual([0, 1, 2, 3, 4, 5]);
        expect(alive(loops)).toEqual(loops);
    });
});

test("a clip at another rate plays at its own speed, interpolated", async () => {
    await heard((world, frame) => {
        const ramp = Float32Array.from({ length: 4800 }, (_, i) => i / 9600);
        for (const rate of [SAMPLE_RATE / 2, SAMPLE_RATE * 2]) {
            const eid = play(world, registerClip(world, ramp, rate));
            const [left] = frame(16);
            expect(left).toBeCloseTo(((16 * 128 - 1) * rate) / SAMPLE_RATE / 9600, 3);
            world.destroy(eid);
            for (let i = 0; i < 3; i++) frame();
        }
    });
});

test("a volume that is negative or not a number is silent", async () => {
    await heard((world, frame) => {
        const clip = registerClip(world, level(0.25));
        for (const volume of [-1, Number.NaN, Infinity]) play(world, clip, { loop: true, volume });
        expect(frame()).toEqual([0, 0]);
    });
});

test("a positioned Sound is heard from where it is drawn, relative to where the Listener is drawn and faces", async () => {
    const half = Math.SQRT1_2;
    /** The Listener's position, rotation and scale; the Sound's position; and its offset along the Listener's right, up and back. */
    const cases = [
        [
            [0, 0, 0],
            [0, 0, 0, 1],
            [1, 1, 1],
            [-1, 0, 0],
            [-1, 0, 0],
        ],
        [
            [0, 0, 0],
            [0, 0, 0, 1],
            [1, 1, 1],
            [0, 0, -2],
            [0, 0, -2],
        ],
        [
            [1, 2, 3],
            [0, 0, 0, 1],
            [1, 1, 1],
            [4, 6, 3],
            [3, 4, 0],
        ],
        // Turned a quarter left, pitched a quarter up, then rolled.
        [
            [0, 0, 0],
            [0, half, 0, half],
            [1, 1, 1],
            [-3, 0, 0],
            [0, 0, -3],
        ],
        [
            [0, 0, 0],
            [half, 0, 0, half],
            [1, 1, 1],
            [0, 3, 0],
            [0, 0, -3],
        ],
        [
            [0, 0, 0],
            [0, 0, half, half],
            [1, 1, 1],
            [0, 3, 0],
            [3, 0, 0],
        ],
        // Its scale moves nothing.
        [
            [0, 0, 0],
            [0, 0, 0, 1],
            [2, 2, 2],
            [3, 4, 0],
            [3, 4, 0],
        ],
        [
            [0, 0, 0],
            [0, half, 0, half],
            [1, 5, 0.1],
            [-3, 4, 1],
            [-1, 4, -3],
        ],
        // At the Listener there is no direction.
        [
            [1, 1, 1],
            [0, 0, 0, 1],
            [1, 1, 1],
            [1, 1, 1],
            [0, 0, 0],
        ],
    ] as const;
    await heard((world) => {
        const clip = registerClip(world, level(0.25));
        const runtime = world.resource(AudioRuntime);
        const buffer = runtime.buffer!;
        for (const corrected of [false, true])
            for (const [translation, rotation, scale, at, [x, y, z]] of cases) {
                const listener = world.create();
                world.add(listener, Listener);
                world.add(listener, GlobalTransform, { translation, rotation, scale });
                const source = play(world, clip, { position: at });
                world.storage(GlobalTransform).translation.set(source, at[0], at[1], at[2]);
                if (corrected) {
                    const shift = { translation: [5, 6, 7], rotation: [0, 0, 0, 1] } as const;
                    world.add(source, VisualCorrection, shift);
                    world.add(listener, VisualCorrection, shift);
                }
                reconcileAudio(world);
                runtime.buffer = buffer;
                const last = 2 + (buffer[0]! - 1) * STRIDE;
                const distance = Math.hypot(x, y, z);
                const [spatial, azimuth, elevation, far] = buffer.subarray(last + 5, last + 9);
                const label = `${at} from ${translation} turned ${rotation}`;
                expect(spatial, label).toBe(1);
                expect(far, label).toBeCloseTo(distance, 5);
                // Azimuth has no meaning straight up or at the Listener.
                const across = Math.hypot(x, z);
                if (across > 0) {
                    expect(Math.sin(azimuth!), label).toBeCloseTo(x / across, 5);
                    expect(Math.cos(azimuth!), label).toBeCloseTo(z / across, 5);
                }
                expect(elevation, label).toBeCloseTo(distance ? Math.asin(y / distance) : 0, 5);
                world.destroy(source);
                world.destroy(listener);
                runtime.slots.fill(null);
            }
    });
});

test("a Sound to the Listener's left is louder in the left ear, and quieter far away", async () => {
    await heard((world, frame) => {
        const noise = Float32Array.from({ length: 9600 }, (_, i) => Math.sin(i * i * 0.37) / 4);
        const clip = registerClip(world, noise, SAMPLE_RATE);
        const listener = world.create();
        world.add(listener, Listener);
        world.add(listener, GlobalTransform);
        const energy = (x: number) => {
            const eid = play(world, clip, { loop: true, position: [x, 0, 0] });
            world.storage(GlobalTransform).translation.set(eid, x, 0, 0);
            frame();
            const sum: [number, number] = [0, 0];
            for (let i = 0; i < 64; i++) {
                const [left, right] = frame(1);
                sum[0] += left ** 2;
                sum[1] += right ** 2;
            }
            world.destroy(eid);
            for (let i = 0; i < 3; i++) frame();
            return sum;
        };
        const left = energy(-2);
        const right = energy(2);
        const far = energy(-60);
        expect(left[0]).toBeGreaterThan(2 * left[1]);
        expect(right[1]).toBeGreaterThan(2 * right[0]);
        expect(far[0]).toBeLessThan(left[0] / 50);
    });
});

test("Worlds hold their own clips, each sent once to its own worklet", () => {
    const worlds = [0.25, 0.75].map((value) => {
        const world = new World();
        world.registry.register(Sound);
        const sent: [number, number][] = [];
        const runtime = world.resource(AudioRuntime);
        const buffer = runtime.buffer;
        runtime.output = {
            sampleRate: SAMPLE_RATE,
            port: {
                postMessage(message) {
                    const clip = message as { type: string; id: number; channels: Float32Array[] };
                    if (clip.type === "clip") sent.push([clip.id, clip.channels[0]![0]!]);
                },
            },
        };
        world.resource(Devices).audio.context = "running";
        const frame = () => {
            reconcileAudio(world);
            runtime.buffer = buffer;
        };
        return { world, sent, frame, add: () => registerClip(world, level(value), SAMPLE_RATE) };
    });
    for (const { add, frame } of worlds) {
        add();
        frame();
        frame();
    }
    worlds[0]!.add();
    for (const { frame } of worlds) frame();
    expect(worlds.map(({ sent }) => sent)).toEqual([
        [
            [0, 0.25],
            [1, 0.25],
        ],
        [[0, 0.75]],
    ]);
    for (const { world } of worlds) world.dispose();
});

test("StandardAudioPlugin plays a Sound from the placement its frame derived, and recovers it", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardAudioPlugin] });
    try {
        const { world } = app;
        const runtime = world.resource(AudioRuntime);
        const buffer = runtime.buffer!;
        runtime.output = { sampleRate: SAMPLE_RATE, port: { postMessage() {} } };
        world.resource(Devices).audio.context = "running";
        const clip = registerClip(world, level(0.25));
        const listener = world.create();
        world.add(listener, Transform);
        world.add(listener, Listener);
        const before = world.snapshot();
        const source = play(world, clip, { position: [0, 0, 7] });
        const during = world.snapshot();
        world.step(1 / 60);
        expect(buffer[0]).toBe(1);
        expect(buffer[2 + 8]).toBeCloseTo(7);
        world.restore(during);
        expect(world.has(source, Sound)).toBe(true);
        world.restore(before);
        expect(world.exists(source)).toBe(false);
        runtime.slots.fill(null);
        world.restore(during);
        expect(world.exists(source)).toBe(false);
    } finally {
        app.dispose();
    }
});

test("a URL loads once per World, whoever asks and when, and a load that failed is tried again", async () => {
    const worlds = [new World(), new World()] as const;
    const asked: string[] = [];
    const results = new Map<string, (number | Error)[]>([
        ["/a", [3, 4]],
        ["/full", [-1, 5]],
        ["/broken", [new Error("offline"), 6]],
    ]);
    const load = cachedClipLoader(async (_, url) => {
        asked.push(url);
        const result = results.get(url)!.shift()!;
        if (result instanceof Error) throw result;
        return result;
    });
    const [world, other] = worlds;
    expect(await Promise.all([load(world, "/a"), load(world, "/a")])).toEqual([3, 3]);
    expect(await load(world, "/a")).toBe(3);
    expect(await load(other, "/a")).toBe(4);
    expect([await load(world, "/full"), await load(world, "/full")]).toEqual([-1, 5]);
    expect(await load(world, "/broken").catch((error) => error)).toEqual(new Error("offline"));
    expect(await load(world, "/broken")).toBe(6);
    expect(asked).toEqual(["/a", "/a", "/full", "/full", "/broken", "/broken"]);
    for (const each of worlds) each.dispose();
});

test("what the worklet says of a voice from before a resume does not end the one after it", async () => {
    const host = webAudio();
    const world = new World();
    world.registry.register(Sound);
    try {
        await initializeAudio(world);
        const { context } = host;
        const node = context.node!;
        const clip = registerClip(world, level(0.25, 3000), SAMPLE_RATE);
        play(world, clip);
        reconcileAudio(world);
        node.render(40);
        reconcileAudio(world);
        // The reply that it ended is still on its way when the context stops and starts.
        const late: { data: unknown }[] = [];
        const receive = node.port.onmessage!;
        node.port.onmessage = (event) => void late.push(event);
        node.render(1);
        node.port.onmessage = receive;
        context.become("suspended");
        context.become("running");
        const next = play(world, clip);
        reconcileAudio(world);
        expect(late).toHaveLength(1);
        for (const event of late) receive(event);
        expect(world.exists(next)).toBe(true);
        expect(world.resource(AudioRuntime).slots.filter(Boolean)).toHaveLength(1);
        expect(node.render(8)[0]).toBeGreaterThan(0.2);
    } finally {
        world.dispose();
        host.restore();
    }
});
