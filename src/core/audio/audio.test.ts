import { expect, test } from "bun:test";
import { createApp, World } from "../../engine";
import { GlobalTransform, Transform } from "../transform";
import { AudioPlugin, Clips, Listener, play, registerClip, Sound } from "./index";

const pcm = (...values: number[]) => new Float32Array(values);

function inWorld(run: (world: World) => void): void {
    const world = new World();
    for (const component of [GlobalTransform, Transform, Sound]) world.registry.register(component);
    try {
        run(world);
    } finally {
        world.dispose();
    }
}

test("a clip keeps its name, rate and a copy of its one or two channels, and mixes more down to one", () =>
    inWorld((world) => {
        const left = pcm(0.5, -0.5);
        const cases = [
            [registerClip(world, left), [[0.5, -0.5]], 48000, ""],
            [registerClip(world, [left], 24000, "mono"), [[0.5, -0.5]], 24000, "mono"],
            [
                registerClip(world, [left, pcm(1, 0)], 44100, "mono"),
                [
                    [0.5, -0.5],
                    [1, 0],
                ],
                44100,
                "mono",
            ],
            [
                registerClip(world, [left, pcm(1, 0), pcm(0, 2), pcm(0.5, 0.5)]),
                [[0.5, 0.5]],
                48000,
                "",
            ],
        ] as const;
        left.fill(9);
        cases.forEach(([handle, channels, sampleRate, name], i) => {
            expect(handle).toBe(i);
            const clip = world.resource(Clips)[handle]!;
            expect({ ...clip, channels: clip.channels.map((channel) => [...channel]) }).toEqual({
                name,
                channels: channels.map((channel) => [...channel]),
                sampleRate,
            });
        });
    }));

test("a malformed clip is refused by what is wrong with it, and registers nothing", () =>
    inWorld((world) => {
        const good = pcm(1);
        const rate = "sampleRate must be positive";
        const channel = "clip PCM must contain at least one Float32Array channel";
        for (const [source, sampleRate, message] of [
            [good, 0, rate],
            [good, -1, rate],
            [good, Number.NaN, rate],
            [good, Infinity, rate],
            [[], 48000, channel],
            [[[1]], 48000, channel],
            [pcm(), 48000, "clip PCM must not be empty"],
            [[good, pcm(1, 2)], 48000, "clip PCM channels must have equal lengths"],
        ] as [Float32Array, number, string][])
            expect(() => registerClip(world, source, sampleRate)).toThrow(new Error(message));
        expect(world.resource(Clips)).toEqual([]);
    }));

test("a World holds 256 clips and answers -1 for the next", () =>
    inWorld((world) => {
        for (let i = 0; i < 256; i++) expect(registerClip(world, pcm(i))).toBe(i);
        expect(registerClip(world, pcm(1))).toBe(-1);
        expect(world.resource(Clips)).toHaveLength(256);
    }));

test("play creates one Sound as asked, placed only when it has a position, and refuses an unknown clip", () =>
    inWorld((world) => {
        registerClip(world, pcm(1));
        const clip = registerClip(world, pcm(1));
        for (const unknown of [-1, 2, 0.5]) expect(play(world, unknown)).toBe(-1);
        expect(world.entities()).toHaveLength(0);
        const fields = world.storage(Sound);
        for (const [options, want] of [
            [undefined, { loop: 0, volume: 1 }],
            [{ loop: false }, { loop: 0, volume: 1 }],
            [{ loop: true }, { loop: 1, volume: 1 }],
            [{ volume: 0 }, { loop: 0, volume: 0 }],
            [{ volume: 0.5 }, { loop: 0, volume: 0.5 }],
            [{ position: [1, 2, 3] as const }, { loop: 0, volume: 1, position: [1, 2, 3] }],
        ] as const) {
            const eid = play(world, clip, options);
            const at = world.storage(Transform).translation;
            expect({
                clip: fields.clip.get(eid),
                loop: fields.loop.get(eid),
                volume: fields.volume.get(eid),
                paused: fields.paused.get(eid),
                ...(world.has(eid, Transform) && {
                    position: [at.x.get(eid), at.y.get(eid), at.z.get(eid)],
                }),
            } as object).toEqual({ clip, paused: 0, ...want });
            expect(world.has(eid, GlobalTransform)).toBe("position" in want);
        }
    }));

test("AudioPlugin brings Sound, Listener and placement without an implementation", async () => {
    const app = await createApp({ defaults: false, plugins: [AudioPlugin] });
    try {
        const { world } = app;
        const names = [...world.registry.entries()].map(({ key }) => key);
        expect(names).toEqual(expect.arrayContaining(["Sound", "Listener", "Transform"]));
        const eid = play(world, registerClip(world, pcm(1)), { position: [4, 0, 0] });
        world.add(eid, Listener);
        world.step(0);
        expect(world.storage(GlobalTransform).translation.x.get(eid)).toBe(4);
        expect(world.exists(eid)).toBe(true);
    } finally {
        app.dispose();
    }
});
