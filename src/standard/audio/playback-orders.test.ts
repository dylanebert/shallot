import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { play, registerClip, Sound } from "../../core/audio";
import { type EntityRef, World } from "../../engine";
import { initializeAudio } from "./host.web";
import { installAudioRestore, reconcileAudio } from "./runtime";
import { SAMPLE_RATE, webAudio } from "./web-audio.fixture";

const BLOCK = 128;
/** Blocks in a frame, long enough for every fade and gain change to settle by its last one. */
const FRAME = 32;
/** A pause fades over about this many samples before the playhead holds. */
const PAUSE_FADE = 240;
/** Steady levels, left and right, so what is heard is a sum. The short ones end in their third frame. */
const CLIPS = [
    { left: 0.031, right: 0.031, length: 400 * FRAME * BLOCK },
    { left: 0.047, right: 0.013, length: 2.5 * FRAME * BLOCK },
    { left: 0.0191, right: 0.0191, length: 2.5 * FRAME * BLOCK },
];

interface ModelSound {
    eid: number;
    clip: number;
    loop: boolean;
    volume: number;
    paused: boolean;
}
interface ModelVoice extends ModelSound {
    ref: EntityRef;
    /** Samples played. */
    position: number;
    /** Whether the pause in force has faded. */
    held: boolean;
    fading: boolean;
    /** Whether the worklet has stopped playing it, which it says with the next batch. */
    ended: boolean;
}

async function playOrder(seed: number, steps: number): Promise<Set<string>> {
    const draw = randomFrom(seed);
    const log: string[] = [];
    const reached = new Set<string>();
    const host = webAudio();
    const world = new World();
    try {
        installAudioRestore(world);
        await initializeAudio(world);
        const { context } = host;
        const node = context.node!;
        for (const { left, right, length } of CLIPS) {
            const level = (value: number) => new Float32Array(length).fill(value);
            registerClip(world, [level(left), level(right)], SAMPLE_RATE);
        }
        let sounds = new Map<EntityRef, ModelSound>();
        let voices: ModelVoice[] = [];
        let inFlight = false;
        let running = true;
        let image: { world: ReturnType<World["snapshot"]>; sounds: typeof sounds } | undefined;
        const fields = world.storage(Sound);
        const destroy = (ref: EntityRef) => sounds.delete(ref);
        const dropOnce = () => {
            for (const [ref, sound] of sounds) if (!sound.loop) destroy(ref);
        };

        const reconcile = () => {
            reconcileAudio(world);
            if (!running) return dropOnce();
            if (inFlight) return void reached.add("a frame before the last batch returned");
            inFlight = true;
            for (const voice of voices) {
                const sound = sounds.get(voice.ref);
                if (voice.fading) continue;
                if (sound?.clip !== voice.clip) voice.fading = true;
                else {
                    if (sound.loop && voice.ended) reached.add("a loop set as its sound ended");
                    if (sound.paused && voice.ended) reached.add("a pause set as its sound ended");
                    Object.assign(voice, sound);
                }
            }
            for (const [ref, sound] of sounds) {
                if (sound.paused || voices.some((voice) => voice.eid === sound.eid)) continue;
                voices.push({
                    ...sound,
                    ref,
                    position: 0,
                    held: false,
                    fading: false,
                    ended: false,
                });
            }
        };

        const render = () => {
            let blocks = FRAME;
            const advance = (voice: ModelVoice) =>
                !voice.paused ? blocks * BLOCK : voice.held ? 0 : PAUSE_FADE;
            // Several pauses leave the model some samples off, so no sound may end just as a frame does.
            const close = (voice: ModelVoice) =>
                Math.abs(voice.position + advance(voice) - CLIPS[voice.clip]!.length) < BLOCK;
            while (voices.some((voice) => !voice.loop && !voice.ended && close(voice))) blocks += 2;
            const heard = node.render(blocks);
            if (inFlight) {
                for (const voice of voices.filter(({ ended }) => ended)) {
                    const sound = sounds.get(voice.ref);
                    if (!voice.fading && !voice.loop && sound?.clip === voice.clip && !sound.loop)
                        destroy(voice.ref);
                }
                voices = voices.filter(({ ended }) => !ended);
            }
            inFlight = false;
            const want = [0, 0];
            for (const voice of voices) {
                const clip = CLIPS[voice.clip]!;
                voice.position += advance(voice);
                voice.held = voice.paused;
                if (voice.fading || (!voice.loop && voice.position >= clip.length))
                    voice.ended = true;
                else if (voice.loop) voice.position %= clip.length;
                if (voice.ended || voice.paused) continue;
                want[0]! += clip.left * voice.volume;
                want[1]! += clip.right * voice.volume;
            }
            for (const side of [0, 1])
                if (Math.abs(heard[side]! - want[side]!) > 1e-4)
                    expect(heard, `seed ${seed}, after ${log.slice(-14).join(", ")}`).toEqual(
                        want as [number, number],
                    );
        };

        for (let step = 0; step < steps; step++) {
            const action = draw(24);
            const live = [...sounds];
            const chosen = live[draw(Math.max(1, live.length))];
            if (action < 5 && sounds.size < 12) {
                const clip = draw(CLIPS.length);
                const loop = draw(3) === 0;
                const volume = [0.25, 0.5, 1][draw(3)]!;
                const eid = play(world, clip, { loop, volume });
                log.push(`play ${eid} clip ${clip}${loop ? " loop" : ""}`);
                sounds.set(world.ref(eid), { eid, clip, loop, volume, paused: false });
            } else if (action < 12 && chosen) {
                const [ref, sound] = chosen;
                const edit = draw(7);
                log.push(
                    `${["pause", "pause", "loop", "volume", "clip", "remove", "destroy"][edit]} ${sound.eid}`,
                );
                if (edit < 2) {
                    sound.paused = !sound.paused;
                    fields.paused.set(sound.eid, sound.paused ? 1 : 0);
                } else if (edit === 2) {
                    sound.loop = !sound.loop;
                    fields.loop.set(sound.eid, sound.loop ? 1 : 0);
                } else if (edit === 3) {
                    sound.volume = draw(3) / 2;
                    fields.volume.set(sound.eid, sound.volume);
                } else if (edit === 4) {
                    sound.clip = draw(CLIPS.length);
                    fields.clip.set(sound.eid, sound.clip);
                } else {
                    if (edit === 5) world.remove(sound.eid, Sound);
                    else world.destroy(sound.eid);
                    destroy(ref);
                }
            } else if (action === 12) {
                log.push("snapshot");
                image = { world: world.snapshot(), sounds: structuredClone(sounds) };
            } else if (action === 13 && image) {
                log.push("restore");
                world.restore(image.world);
                sounds = structuredClone(image.sounds);
                for (const [ref, sound] of sounds) {
                    const voice = voices.find((entry) => entry.ref === ref && !entry.fading);
                    const kept = running && voice && !voice.loop && voice.clip === sound.clip;
                    if (!sound.loop && !kept) destroy(ref);
                    else if (!sound.loop) reached.add("a once sound kept by a restore");
                }
            } else if (action === 14) {
                log.push(running ? "suspend" : "resume");
                context.become(running ? "suspended" : "running");
                running = !running;
                if (running) {
                    if (voices.length > 1) reached.add("a resume over several voices");
                    voices = [];
                    inFlight = false;
                } else dropOnce();
            } else if (action < 17) {
                log.push("reconcile");
                reconcile();
            } else {
                log.push("frame");
                reconcile();
                if (running) render();
            }
            const held = [...world.query([Sound])].sort((a, b) => a - b);
            const want = [...sounds.values()].map(({ eid }) => eid).sort((a, b) => a - b);
            if (!Bun.deepEquals(held, want))
                expect(held, `seed ${seed}, after ${log.slice(-14).join(", ")}`).toEqual(want);
        }
        return reached;
    } finally {
        world.dispose();
        host.restore();
    }
}

test("over generated orders, what is heard is each playing Sound at its volume, and a once Sound goes when it ends", async () => {
    const reached = new Set<string>();
    for (let seed = 1; seed <= 10; seed++)
        for (const path of await playOrder(seed, 200)) reached.add(path);
    expect([...reached].sort()).toEqual([
        "a frame before the last batch returned",
        "a loop set as its sound ended",
        "a once sound kept by a restore",
        "a pause set as its sound ended",
        "a resume over several voices",
    ]);
});
