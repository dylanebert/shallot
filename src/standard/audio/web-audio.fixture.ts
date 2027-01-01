import { runInNewContext } from "node:vm";
import { WORKLET_CODE } from "./worklet";

const BLOCK = 128;

/** Clips and worlds in these tests share the context's rate, so nothing is resampled unless a clip says so. */
export const SAMPLE_RATE = 48000;

type Port = {
    onmessage: ((event: { data: unknown }) => void) | null;
    onmessageerror: (() => void) | null;
    postMessage(data: unknown): void;
};

/** How the worklet answers: it runs the real processor over the real kernel, or fails as named. */
export type Worklet = "runs" | "silent" | "refuses" | "crashes" | "garbles";

/**
 * Web Audio's globals over the real worklet and kernel, without a browser. Nothing is heard until
 * `render`, which hands the worklet its messages in order and runs its blocks; replies arrive at once.
 * `worklet` and `module` are read as each context starts.
 */
export function webAudio(worklet: Worklet = "runs") {
    const globals = globalThis as Record<string, unknown>;
    const names = ["AudioContext", "AudioWorkletNode", "document", "navigator"] as const;
    const previous = names.map((name) => Object.getOwnPropertyDescriptor(globalThis, name));
    const document = Object.assign(new EventTarget(), { visibilityState: "visible" });
    const mediaDevices = new EventTarget();
    const host = {
        worklet,
        /** What `addModule` waits for. */
        module: async (): Promise<void> => {},
        /** What a context starts as. */
        initialState: "running" as AudioContextState,
        document,
        mediaDevices,
        contexts: [] as FakeContext[],
        get context() {
            return host.contexts.at(-1)!;
        },
        restore() {
            names.forEach((name, i) => {
                if (previous[i]) Object.defineProperty(globalThis, name, previous[i]);
                else Reflect.deleteProperty(globals, name);
            });
        },
    };

    class FakeNode {
        /** What this node feeds, by connection. */
        outputs: unknown[] = [];
        connect(target: unknown) {
            this.outputs.push(target);
        }
        disconnect(target?: unknown) {
            this.outputs = target === undefined ? [] : this.outputs.filter((to) => to !== target);
        }
    }
    class FakeContext extends EventTarget {
        state = host.initialState;
        sampleRate = SAMPLE_RATE;
        destination = new FakeNode();
        audioWorklet = { addModule: () => host.module() };
        node: FakeWorkletNode | undefined;
        resumes = 0;
        closes = 0;
        sources = 0;
        private _closing = false;
        constructor() {
            super();
            host.contexts.push(this);
        }
        createConstantSource() {
            this.sources++;
            return Object.assign(new FakeNode(), {
                offset: { value: 1 },
                start() {},
                stop: () => void this.sources--,
            });
        }
        /** Moves the context as the browser does, telling its listeners. */
        become(state: AudioContextState) {
            this.state = state;
            this.dispatchEvent(new Event("statechange"));
        }
        async resume() {
            this.resumes++;
        }
        async close() {
            if (this._closing) throw new DOMException("closed", "InvalidStateError");
            this._closing = true;
            this.closes++;
            await Bun.sleep(0);
            this.become("closed");
        }
    }
    class FakeWorkletNode extends FakeNode {
        onprocessorerror: (() => void) | null = null;
        readonly port: Port;
        private readonly _queue: unknown[] = [];
        private readonly _processor: {
            port: Port;
            process(i: unknown, o: unknown): boolean;
        } | null;
        private readonly _left = new Float32Array(BLOCK);
        private readonly _right = new Float32Array(BLOCK);

        constructor(context: FakeContext, _name: string, options: unknown) {
            super();
            context.node = this;
            this.port = {
                onmessage: null,
                onmessageerror: null,
                postMessage: (data) => void this._queue.push(data),
            };
            const inner: Port = {
                onmessage: null,
                onmessageerror: null,
                postMessage: (data) => this.port.onmessage?.({ data }),
            };
            let Processor!: new (options: unknown) => NonNullable<FakeWorkletNode["_processor"]>;
            runInNewContext(WORKLET_CODE, {
                AudioWorkletProcessor: class {
                    port = inner;
                },
                registerProcessor: (_: string, processor: typeof Processor) => {
                    Processor = processor;
                },
                sampleRate: context.sampleRate,
                WebAssembly:
                    host.worklet === "refuses"
                        ? { instantiate: async () => Promise.reject(new Error("no memory")) }
                        : WebAssembly,
                Float32Array,
                Float64Array,
            });
            const answers = host.worklet === "runs" || host.worklet === "refuses";
            this._processor = answers ? new Processor(options) : null;
            if (host.worklet === "crashes") queueMicrotask(() => this.onprocessorerror?.());
            if (host.worklet === "garbles") queueMicrotask(() => this.port.onmessageerror?.());
        }

        /** Runs `blocks` and returns the last one's level before the limiter, left and right. */
        render(blocks: number, input?: [Float32Array, Float32Array]): [number, number] {
            for (const data of this._queue.splice(0)) this._processor!.port.onmessage?.({ data });
            for (let block = 0; block < blocks; block++)
                this._processor!.process([input ?? []], [[this._left, this._right]]);
            return [Math.atanh(this._left[BLOCK - 1]!), Math.atanh(this._right[BLOCK - 1]!)];
        }

        /** A message from the worklet, as its thread posts it. */
        reply(data: unknown) {
            this.port.onmessage?.({ data });
        }
    }

    const define = (name: string, value: unknown) =>
        Object.defineProperty(globalThis, name, { configurable: true, writable: true, value });
    define("AudioContext", FakeContext);
    define("AudioWorkletNode", FakeWorkletNode);
    define("document", document);
    define("navigator", { mediaDevices });
    return host;
}
