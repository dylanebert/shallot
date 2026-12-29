import { decodeClip, startAudio } from "#audio-host";
import { AudioPlugin, Clips, Listener, Sound } from "../../core/audio";
import { Devices } from "../../core/input";
import {
    composeRenderGlobalTransform,
    observeRenderTransformHistory,
    RenderTransformHistoryPlugin,
    readRenderGlobalTransform,
} from "../../core/rendering";
import { GlobalTransform, PrepareGlobalTransformSystem } from "../../core/transform";
import type { EntityRef, Plugin, Resource, System, World } from "../../engine";
import { FINISHED_OFFSET, MAX_VOICES, PAUSE, PLAY, STOP, STRIDE, UPDATE } from "./worklet";

const BUFFER_LENGTH = FINISHED_OFFSET + MAX_VOICES;
const MATRIX = new Float32Array(16);
const SPATIAL_POSE = new Float32Array(12);
const SOUND_QUERY = [Sound];
const LISTENER_QUERY = [Listener, GlobalTransform];

interface Voice {
    eid: number;
    ref: EntityRef;
    handle: number;
    started: number;
    clip: number;
    loop: boolean;
    volume: number;
    stopping: boolean;
}

interface Runtime {
    output: {
        sampleRate: number;
        port: { postMessage(message: unknown, transfer: ArrayBuffer[]): void };
    } | null;
    free: number[];
    generations: Uint32Array;
    voicePool: Voice[];
    slots: (Voice | null)[];
    sentClips: number;
    buffer: Float64Array | null;
    batchMessage: { type: "batch"; buffer: Float64Array | null };
    batchTransfer: ArrayBuffer[];
    lastHeartbeat: number;
    serial: number;
}

export const AudioRuntime: Resource<Runtime> = {
    create: () => ({
        output: null,
        free: freeSlots(),
        generations: new Uint32Array(MAX_VOICES),
        voicePool: createVoicePool(),
        slots: Array.from({ length: MAX_VOICES }, () => null),
        sentClips: 0,
        buffer: new Float64Array(BUFFER_LENGTH),
        batchMessage: { type: "batch", buffer: null },
        batchTransfer: [new ArrayBuffer(0)],
        lastHeartbeat: 0,
        serial: 0,
    }),
};

function freeSlots(): number[] {
    const free: number[] = [];
    for (let slot = MAX_VOICES - 1; slot >= 0; slot--) free.push(slot);
    return free;
}

function createVoicePool(): Voice[] {
    const voices: Voice[] = [];
    for (let slot = 0; slot < MAX_VOICES; slot++) {
        voices.push({
            eid: 0,
            ref: 0 as EntityRef,
            handle: 0,
            started: 0,
            clip: -1,
            loop: false,
            volume: 1,
            stopping: false,
        });
    }
    return voices;
}

function ownedVoice(runtime: Runtime, eid: number): Voice | undefined {
    for (let slot = 0; slot < MAX_VOICES; slot++) {
        const voice = runtime.slots[slot];
        if (voice?.eid === eid) return voice;
    }
    return undefined;
}

function restoredOnceHasVoice(world: World, runtime: Runtime, eid: number): boolean {
    const voice = ownedVoice(runtime, eid);
    return (
        world.resource(Devices).audio.context === "running" &&
        world.storage(Sound).loop.get(eid) === 0 &&
        voice !== undefined &&
        voice.ref === world.ref(eid) &&
        voice.clip === world.storage(Sound).clip.get(eid) &&
        !voice.loop &&
        !voice.stopping &&
        runtime.slots[voice.handle % MAX_VOICES] === voice
    );
}

function discardRestoredOnceSounds(world: World, runtime: Runtime): void {
    for (const eid of world.query(SOUND_QUERY)) {
        if (world.storage(Sound).loop.get(eid) === 0 && !restoredOnceHasVoice(world, runtime, eid))
            world.destroy(eid);
    }
}

// A suspended context cannot play a once sound, so it is discarded rather than started late.
export function discardOnceSounds(world: World): void {
    for (const eid of world.query(SOUND_QUERY)) {
        if (world.storage(Sound).loop.get(eid) === 0) world.destroy(eid);
    }
}

/** Observe restores without snapshotting voice state; only once sounds with a live owner,
 * including paused voices, survive. Restore does not rewind a surviving voice's playhead. */
export function installAudioRestore(world: World, runtime = world.resource(AudioRuntime)): void {
    world.storage(Sound);
    world.registerRecovery("StandardAudio", {
        snapshot: () => undefined,
        restore: () => discardRestoredOnceSounds(world, runtime),
    });
}

export function resetAudioTransport(runtime: Runtime, resetClips = true): void {
    runtime.slots.fill(null);
    runtime.free = freeSlots();
    runtime.buffer = new Float64Array(BUFFER_LENGTH);
    if (resetClips) runtime.sentClips = 0;
}

function uploadClips(world: World, runtime: Runtime): void {
    const output = runtime.output!;
    const clips = world.resource(Clips);
    for (let id = runtime.sentClips; id < clips.length; id++) {
        const clip = clips[id];
        const channels = clip.channels.map((channel) =>
            resample(channel, clip.sampleRate, output.sampleRate),
        );
        const transfer = channels.map((channel) => channel.buffer as ArrayBuffer);
        output.port.postMessage({ type: "clip", id, channels }, transfer);
        runtime.sentClips = id + 1;
    }
}

function resample(pcm: Float32Array, sourceRate: number, targetRate: number): Float32Array {
    if (sourceRate === targetRate || pcm.length === 0) return pcm.slice();
    const length = Math.max(1, Math.round((pcm.length * targetRate) / sourceRate));
    const output = new Float32Array(length);
    const step = sourceRate / targetRate;
    for (let i = 0; i < length; i++) {
        const position = i * step;
        const left = Math.min(Math.floor(position), pcm.length - 1);
        const right = Math.min(left + 1, pcm.length - 1);
        const mix = position - left;
        output[i] = pcm[left] * (1 - mix) + pcm[right] * mix;
    }
    return output;
}

function polar(
    world: World,
    eid: number,
    listener: number,
    buffer: Float64Array,
    offset: number,
): void {
    const listenerMatrix = composeRenderGlobalTransform(world, listener, MATRIX);
    readRenderGlobalTransform(world, eid, SPATIAL_POSE);
    const dx = SPATIAL_POSE[0] - listenerMatrix[12];
    const dy = SPATIAL_POSE[1] - listenerMatrix[13];
    const dz = SPATIAL_POSE[2] - listenerMatrix[14];
    const x = dx * listenerMatrix[0] + dy * listenerMatrix[1] + dz * listenerMatrix[2];
    const y = dx * listenerMatrix[4] + dy * listenerMatrix[5] + dz * listenerMatrix[6];
    const z = dx * listenerMatrix[8] + dy * listenerMatrix[9] + dz * listenerMatrix[10];
    const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
    buffer[offset] = Math.atan2(x, z);
    buffer[offset + 1] = distance > 0.001 ? Math.asin(Math.max(-1, Math.min(1, y / distance))) : 0;
    buffer[offset + 2] = distance;
}

function push(
    buffer: Float64Array,
    count: number,
    op: number,
    voice: Voice,
    spatial: boolean,
    az = 0,
    el = 0,
    distance = 0,
): number {
    const offset = 2 + count * STRIDE;
    buffer[offset] = op;
    buffer[offset + 1] = voice.handle;
    buffer[offset + 2] = voice.clip;
    buffer[offset + 3] = voice.loop ? 1 : 0;
    buffer[offset + 4] = voice.volume;
    buffer[offset + 5] = spatial ? 1 : 0;
    buffer[offset + 6] = az;
    buffer[offset + 7] = el;
    buffer[offset + 8] = distance;
    return count + 1;
}

function pushSpatial(
    world: World,
    buffer: Float64Array,
    count: number,
    op: number,
    voice: Voice,
    eid: number,
    listener: number,
): number {
    const spatial = listener >= 0 && world.has(eid, GlobalTransform);
    const next = push(buffer, count, op, voice, spatial);
    if (spatial) polar(world, eid, listener, buffer, 2 + count * STRIDE + 6);
    return next;
}

function soundVolume(world: World, eid: number): number {
    const value = world.storage(Sound).volume.get(eid);
    return Number.isFinite(value) ? Math.max(0, value) : 0;
}

function allocate(
    runtime: Runtime,
    eid: number,
    ref: EntityRef,
    clip: number,
    loop: boolean,
    volume: number,
): Voice | undefined {
    const slot = runtime.free.pop();
    if (slot === undefined) return undefined;
    const generation = (runtime.generations[slot] + 1) & 0x1ffffff;
    runtime.generations[slot] = generation;
    const voice = runtime.voicePool[slot]!;
    voice.eid = eid;
    voice.ref = ref;
    voice.handle = generation * MAX_VOICES + slot;
    voice.started = ++runtime.serial;
    voice.clip = clip;
    voice.loop = loop;
    voice.volume = volume;
    voice.stopping = false;
    runtime.slots[slot] = voice;
    return voice;
}

function stopVoice(voice: Voice, buffer: Float64Array, count: number): number {
    if (voice.stopping) return count;
    voice.stopping = true;
    return push(buffer, count, STOP, voice, false);
}

function stealOldest(world: World, runtime: Runtime, buffer: Float64Array, count: number): number {
    let victim: Voice | undefined;
    for (let slot = 0; slot < MAX_VOICES; slot++) {
        const voice = runtime.slots[slot];
        if (!voice || voice.stopping || voice.loop) continue;
        if (!victim || voice.started < victim.started) victim = voice;
    }
    if (!victim) return count;
    count = stopVoice(victim, buffer, count);
    if (world.ref(victim.eid) === victim.ref) world.destroy(victim.eid);
    return count;
}

/** Reconcile presentation voices against current ECS data; run after derived transforms each draw. */
export function reconcileAudio(world: World): void {
    const runtime = world.resource(AudioRuntime);
    const state = world.resource(Devices).audio.context;
    if (state !== "running") {
        if (state === "suspended") discardOnceSounds(world);
        return;
    }
    if (!runtime.output || !runtime.buffer) return;
    uploadClips(world, runtime);

    const buffer = runtime.buffer;
    buffer[0] = 0;
    buffer[1] = 0;
    let count = 0;
    const listener = world.only(LISTENER_QUERY);

    for (let slot = 0; slot < MAX_VOICES; slot++) {
        const voice = runtime.slots[slot];
        if (!voice) continue;
        const eid = voice.eid;
        const ref = world.ref(eid);
        if (ref !== voice.ref || !world.has(eid, Sound)) {
            count = stopVoice(voice, buffer, count);
            continue;
        }
        const sounds = world.storage(Sound);
        const clip = sounds.clip.get(eid);
        const loop = sounds.loop.get(eid) !== 0;
        const paused = sounds.paused.get(eid) !== 0;
        if (clip !== voice.clip) {
            count = stopVoice(voice, buffer, count);
            continue;
        }
        if (voice.stopping) continue;
        voice.loop = loop;
        const volume = soundVolume(world, eid);
        voice.volume = volume;
        count = pushSpatial(world, buffer, count, paused ? PAUSE : UPDATE, voice, eid, listener);
    }

    const sounds = world.storage(Sound);
    let stoleOneShot = false;
    for (const eid of world.query(SOUND_QUERY)) {
        const ref = world.ref(eid);
        if (ownedVoice(runtime, eid)) continue;
        const clip = sounds.clip.get(eid);
        if (!world.resource(Clips)[clip]) continue;
        const loop = sounds.loop.get(eid) !== 0;
        if (sounds.paused.get(eid) !== 0) continue;
        const voice = allocate(runtime, eid, ref, clip, loop, soundVolume(world, eid));
        if (!voice) {
            if (!stoleOneShot) {
                const next = stealOldest(world, runtime, buffer, count);
                stoleOneShot = next !== count;
                count = next;
            }
            continue;
        }
        count = pushSpatial(world, buffer, count, PLAY, voice, eid, listener);
    }

    buffer[0] = count;
    runtime.buffer = null;
    runtime.batchMessage.buffer = buffer;
    runtime.batchTransfer[0] = buffer.buffer as ArrayBuffer;
    runtime.output.port.postMessage(runtime.batchMessage, runtime.batchTransfer);
}

function releaseFinished(world: World, runtime: Runtime, handle: number): void {
    const slot = handle % MAX_VOICES;
    const voice = runtime.slots[slot];
    if (!voice || voice.handle !== handle) return;
    runtime.slots[slot] = null;
    runtime.free.push(slot);
    const eid = world.resolve(voice.ref);
    if (
        eid > 0 &&
        !voice.stopping &&
        !voice.loop &&
        world.has(eid, Sound) &&
        world.storage(Sound).clip.get(eid) === voice.clip &&
        world.storage(Sound).loop.get(eid) === 0 &&
        world.storage(Sound).paused.get(eid) === 0
    ) {
        world.destroy(eid);
    }
}

export function receiveAudioMessage(world: World, data: any, ownedRuntime?: Runtime): void {
    if (world.disposed) return;
    const runtime = ownedRuntime ?? world.resource(AudioRuntime);
    if (data?.type === "recycle") {
        const buffer = data.buffer as Float64Array;
        const finished = buffer[1];
        for (let i = 0; i < finished; i++)
            releaseFinished(world, runtime, buffer[FINISHED_OFFSET + i]);
        runtime.buffer = buffer;
    } else if (data?.type === "heartbeat") {
        runtime.lastHeartbeat = performance.now();
    } else if (data?.type === "error" || data?.type === "init-error") {
        console.error(`audio worklet error: ${data.message}`);
    }
}

/** Build a returned-buffer event for a host test without a browser processor. */
export function returnAudioBuffer(
    world: World,
    buffer: Float64Array,
    finished: readonly number[] = [],
): void {
    buffer[1] = Math.min(finished.length, MAX_VOICES);
    for (let i = 0; i < buffer[1]; i++) buffer[FINISHED_OFFSET + i] = finished[i];
    receiveAudioMessage(world, { type: "recycle", buffer });
}

const AudioFrameSystem: System = {
    name: "audio-frame",
    group: "draw",
    after: [PrepareGlobalTransformSystem],
    update: reconcileAudio,
};

export const StandardAudioPlugin: Plugin = {
    name: "StandardAudio",
    dependencies: [AudioPlugin, RenderTransformHistoryPlugin],
    systems: [AudioFrameSystem],
    async initialize(world) {
        observeRenderTransformHistory(world, Sound);
        observeRenderTransformHistory(world, Listener);
        world.resource(Devices);
        installAudioRestore(world);
        await startAudio(world);
    },
};

const ClipLoads: Resource<Map<string, Promise<number>>> = { create: () => new Map() };

/** Load a URL once per World, sharing its handle and in-flight fetch. Failed loads may be retried.
 * Rejects without an AudioContext or on fetch/decode failure; closes a temporary decoding context,
 * never the World's output context. For bytes, pass a URL created with URL.createObjectURL. */
export const loadClip = cachedClipLoader(decodeClip);

export function cachedClipLoader(decode: (world: World, url: string) => Promise<number>) {
    return (world: World, url: string): Promise<number> => {
        const loads = world.resource(ClipLoads);
        const existing = loads.get(url);
        if (existing) return existing;
        const pending = decode(world, url).then(
            (handle) => {
                if (handle < 0) loads.delete(url);
                return handle;
            },
            (error) => {
                loads.delete(url);
                throw error;
            },
        );
        loads.set(url, pending);
        return pending;
    };
}
