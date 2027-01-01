import loadAudioWasm from "../../../crates/audio/pkg/shallot_audio.js";
import { registerClip } from "../../core/audio";
import { AudioOutput } from "../../core/audio/output";
import { type AudioContextState, Devices } from "../../core/input";
import type { Resource, World } from "../../engine";
import {
    AudioRuntime,
    discardOnceSounds,
    receiveAudioMessage,
    resetAudioTransport,
} from "./runtime";
import { createWorkletURL } from "./worklet";

interface WebAudio {
    context: AudioContext | null;
    node: AudioWorkletNode | null;
    keepalive: ConstantSourceNode | null;
    resume: ((event: Event) => void) | null;
    onState: (() => void) | null;
    onVisibility: (() => void) | null;
    onDevice: (() => void) | null;
    heartbeat: ReturnType<typeof setInterval> | null;
    suspended: boolean;
}

const WebAudioState: Resource<WebAudio> = {
    create: () => ({
        context: null,
        node: null,
        keepalive: null,
        resume: null,
        onState: null,
        onVisibility: null,
        onDevice: null,
        heartbeat: null,
        suspended: false,
    }),
};

export async function startAudio(world: World): Promise<void> {
    const host = world.resource(WebAudioState);
    const runtime = world.resource(AudioRuntime);
    const output = world.resource(AudioOutput);
    const devices = world.resource(Devices);
    world.onDispose(() => {
        void disposeAudio(world, host, runtime, output, devices);
    });
    try {
        await initializeAudio(world);
    } catch (error) {
        if (world.disposed) return;
        console.error("audio initialization failed:", error);
        await disposeAudio(world, host, runtime, output, devices);
    }
}

function stateOf(context: globalThis.AudioContextState): AudioContextState {
    return context === "running" || context === "closed" ? context : "suspended";
}

function browserAudioContext(): typeof AudioContext | undefined {
    const globals = globalThis as typeof globalThis & { webkitAudioContext?: typeof AudioContext };
    return globals.AudioContext ?? globals.webkitAudioContext;
}

function connectOutput(world: World, runtime: WebAudio): void {
    if (world.disposed || !runtime.context || !runtime.node) return;
    try {
        runtime.node.disconnect(runtime.context.destination);
    } catch {}
    runtime.node.connect(runtime.context.destination);
    const output = world.resource(AudioOutput);
    output.context = runtime.context;
    output.bus = runtime.node;
}

function installResume(runtime: WebAudio): void {
    if (
        runtime.resume ||
        !runtime.context ||
        stateOf(runtime.context.state) !== "suspended" ||
        typeof document === "undefined"
    )
        return;
    const context = runtime.context;
    const resume = (event: Event) => {
        if (event.type === "pointerdown" && (event as PointerEvent).pointerType !== "mouse") return;
        void context
            .resume()
            .catch((error) => console.error("audio context resume failed:", error));
    };
    document.addEventListener("pointerdown", resume);
    document.addEventListener("keydown", resume);
    document.addEventListener("click", resume);
    document.addEventListener("pointerup", resume);
    document.addEventListener("touchend", resume);
    runtime.resume = resume;
}

function removeResume(runtime: WebAudio): void {
    if (!runtime.resume || typeof document === "undefined") return;
    document.removeEventListener("pointerdown", runtime.resume);
    document.removeEventListener("keydown", runtime.resume);
    document.removeEventListener("click", runtime.resume);
    document.removeEventListener("pointerup", runtime.resume);
    document.removeEventListener("touchend", runtime.resume);
    runtime.resume = null;
}

/** Starts a World-owned context and worklet; silently does nothing without Web Audio globals. */
export async function initializeAudio(world: World): Promise<void> {
    const runtime = world.resource(WebAudioState);
    const voices = world.resource(AudioRuntime);
    const Ctor = browserAudioContext();
    if (!Ctor || typeof AudioWorkletNode === "undefined") return;
    await disposeAudio(world, runtime, voices);

    const context = new Ctor();
    runtime.context = context;
    const devices = world.resource(Devices).audio;
    devices.context = stateOf(context.state);
    const bytes = await loadAudioWasm();
    const module = await WebAssembly.compile(bytes);
    const url = createWorkletURL();
    try {
        await context.audioWorklet.addModule(url);
    } finally {
        URL.revokeObjectURL(url);
    }
    if (world.disposed) return;

    const node = new AudioWorkletNode(context, "shallot-audio", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        channelCount: 2,
        channelCountMode: "explicit",
        processorOptions: { module },
    });
    runtime.node = node;
    voices.output = { sampleRate: context.sampleRate, port: node.port };
    const keepalive = context.createConstantSource();
    keepalive.offset.value = 0;
    keepalive.connect(node);
    keepalive.start();
    runtime.keepalive = keepalive;
    connectOutput(world, runtime);
    await new Promise<void>((resolve, reject) => {
        world.onDispose(resolve); // Disposal removes the handlers that would settle this wait.
        node.onprocessorerror = () => reject(new Error("audio worklet processor failed"));
        node.port.onmessageerror = () =>
            reject(new Error("audio worklet message failed to deserialize"));
        node.port.onmessage = (event: MessageEvent) => {
            if (event.data?.type === "ready") {
                node.port.onmessage = (message: MessageEvent) =>
                    receiveAudioMessage(world, message.data, voices);
                resolve();
                return;
            }
            if (event.data?.type === "init-error") {
                reject(new Error(`audio worklet initialization failed: ${event.data.message}`));
                return;
            }
            receiveAudioMessage(world, event.data, voices);
        };
    });
    if (world.disposed) return;

    runtime.suspended = context.state !== "running";
    devices.context = stateOf(context.state);
    installResume(runtime);
    runtime.onState = () => {
        if (world.disposed) return;
        const next = stateOf(context.state);
        world.resource(Devices).audio.context = next;
        if (next === "suspended") discardOnceSounds(world);
        if (next === "running" && runtime.suspended) {
            node.port.postMessage({ type: "reset" });
            resetAudioTransport(voices, false);
            connectOutput(world, runtime);
        }
        runtime.suspended = next !== "running";
        if (next === "running") removeResume(runtime);
        if (next === "suspended") installResume(runtime);
    };
    context.addEventListener("statechange", runtime.onState);
    runtime.onVisibility = () => {
        if (world.disposed) return;
        if (document.visibilityState === "visible") {
            void context.resume();
            connectOutput(world, runtime);
        }
    };
    if (typeof document !== "undefined")
        document.addEventListener("visibilitychange", runtime.onVisibility);
    runtime.onDevice = () => connectOutput(world, runtime);
    if (typeof navigator !== "undefined")
        navigator.mediaDevices?.addEventListener("devicechange", runtime.onDevice);
    voices.lastHeartbeat = performance.now();
    runtime.heartbeat = setInterval(() => {
        if (world.disposed || context.state !== "running") return;
        if (performance.now() - voices.lastHeartbeat > 3000) {
            connectOutput(world, runtime);
            voices.lastHeartbeat = performance.now();
        }
    }, 2000);
}

export async function disposeAudio(
    world: World,
    runtime = world.resource(WebAudioState),
    voices: ReturnType<typeof AudioRuntime.create> = world.resource(AudioRuntime),
    output = world.resource(AudioOutput),
    devices = world.resource(Devices),
): Promise<void> {
    const context = runtime.context;
    const node = runtime.node;
    if (runtime.heartbeat !== null) clearInterval(runtime.heartbeat);
    runtime.heartbeat = null;
    removeResume(runtime);
    if (runtime.onState && context) context.removeEventListener("statechange", runtime.onState);
    if (runtime.onVisibility && typeof document !== "undefined")
        document.removeEventListener("visibilitychange", runtime.onVisibility);
    if (runtime.onDevice && typeof navigator !== "undefined")
        navigator.mediaDevices?.removeEventListener("devicechange", runtime.onDevice);
    runtime.resume = runtime.onState = runtime.onVisibility = runtime.onDevice = null;
    runtime.keepalive?.disconnect();
    try {
        runtime.keepalive?.stop();
    } catch {}
    runtime.keepalive = null;
    if (node) {
        node.port.onmessage = null;
        node.port.onmessageerror = null;
        node.onprocessorerror = null;
        node.disconnect();
    }
    // Forgotten before the wait, since a World disposed during it comes here again.
    runtime.context = null;
    runtime.node = null;
    voices.output = null;
    resetAudioTransport(voices);
    output.context = null;
    output.bus = null;
    if (context) {
        devices.audio.context = "closed";
        if (context.state !== "closed") await context.close();
    }
}

export async function decodeClip(world: World, url: string): Promise<number> {
    const output = world.resource(AudioOutput);
    const Ctor = browserAudioContext();
    if (!output.context && !Ctor) throw new Error("AudioContext is not available to decode clips");
    const context = output.context ?? new Ctor!();
    const owned = context !== output.context;
    try {
        const response = await fetch(url);
        if (!response.ok)
            throw new Error(`failed to fetch clip: ${response.status} ${response.statusText}`);
        const bytes = await response.arrayBuffer();
        const decoded = await context.decodeAudioData(bytes);
        const channels: Float32Array[] = [];
        for (let channel = 0; channel < decoded.numberOfChannels; channel++)
            channels.push(decoded.getChannelData(channel).slice());
        return registerClip(world, channels, decoded.sampleRate);
    } finally {
        if (owned) await context.close();
    }
}
