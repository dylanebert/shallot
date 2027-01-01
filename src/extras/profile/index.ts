import { collectViewport, measureProfiler, mountProfiler } from "#profile-host";
import type { Plugin, System, World } from "../../engine";
import { Diagnostic, DiagnosticsStore } from "../../engine";
import { deviceRejected } from "../../engine/runtime";
import { cpuTotal } from "./cpu";
import { EmptyFrames } from "./empty";
import { FrameTimings, TIMING_FLOOR_MS } from "./frames";

const MB = 1024 * 1024;

// Bevy joins span names as path components. WebGPU labels need not be valid components:
// escape separators and percent signs, reserving a lone percent sign for the empty label.
function encodeLabel(label: string): string {
    return label.replaceAll("%", "%25").replaceAll("/", "%2F") || "%";
}

function decodeLabel(label: string): string {
    if (label === "%") return "(unlabeled)";
    return label.replace(/%25|%2F/g, (code) => (code === "%25" ? "%" : "/"));
}

interface LabelPaths {
    cpu: string;
    gpu: string;
    indirect: string;
    compile: string;
}

interface ResourceAlloc {
    destroy: () => void;
}

// One timestamp result plus the pass names and count captured at its request. Staging belongs to the
// world's readback pool; this metadata lets the shared `_passes` scratch be reused next frame.
interface ReadSlot {
    bytes: ArrayBuffer;
    passes: string[];
    count: number;
    time: number;
    ready: boolean;
    empty: EmptyFrames;
}

// Bound the number of timestamp requests in flight. Metadata returns after the result is drained;
// the world's pool owns mapping and staging reuse. Saturation skips a profiling sample, not gameplay.
const READ_RING = 4;

// GPU timings are optional; CPU timings and resource tracking work without them.
const TIMESTAMP: readonly GPUFeatureName[] = ["timestamp-query"];
const recorder = {
    create: () => new DiagnosticsRecorder(),
};

class DiagnosticsRecorder {
    store!: DiagnosticsStore;
    ready: Promise<void> = Promise.resolve();
    private _cpu!: FrameTimings;
    private _gpu!: FrameTimings;
    private readonly _gpuClock = new Float64Array(1);
    private readonly _intervalOrder: number[] = [];
    // Per-frame CPU-counted indirect draws for the overlay's validation-floor estimate.
    readonly indirect = new Map<string, number>();
    readonly sizes = new Map<object, ResourceAlloc>();
    readonly measurement = new Float64Array(2);

    private readonly _paths = new Map<string, LabelPaths>();
    private _allocationId = 0;
    private _compileEarliest = Infinity;
    private _compileLatest = -Infinity;

    private _querySet: GPUQuerySet | null = null;
    private _resolveBuffer: GPUBuffer | null = null;
    private _capacity = 0;
    private _nextSlot = 0;
    private readonly _passes: string[] = [];
    private readonly _slotCache: GPUComputePassTimestampWrites[] = [];
    private _readbackError: unknown;
    private _readbackFailed = false;
    // Bounded timestamp metadata: `_free` can accept a request; `_reads` preserves request order,
    // including empty frames. Ready results cannot overtake pending ones. Neither owns staging.
    private readonly _free: ReadSlot[] = [];
    private readonly _reads: (ReadSlot | undefined)[] = new Array(READ_RING);
    private _head = 0;
    private _tail = 0;
    private _pending = 0;
    private _unsampled = 0;
    private readonly _restorePatches: (() => void)[] = [];
    private _disposed = false;

    private paths(label: string): LabelPaths {
        return this._paths.get(label) ?? this.createPaths(label);
    }

    private createPaths(label: string): LabelPaths {
        const component = encodeLabel(label);
        const paths = {
            cpu: `render/${component}/elapsed_cpu`,
            gpu: `render/${component}/elapsed_gpu`,
            indirect: `render/${component}/indirect`,
            compile: `compile/${component}/elapsed`,
        };
        this._paths.set(label, paths);
        return paths;
    }

    attach(device: GPUDevice, capacity = 2048): void {
        if (this._querySet) return;
        const retire = (path: string) => {
            if (!path.startsWith("render/")) return;
            const label = path.slice(7, path.lastIndexOf("/"));
            this._paths.delete(label === "%" ? "" : decodeLabel(label));
        };
        this._cpu = new FrameTimings(this.store, retire);
        this._gpu = new FrameTimings(this.store, retire);
        this.store.record("render/timestamp_query", 0);
        this.store.record("render/gpu_unsampled_frames", 0, 0);
        for (const path of ["fps", "frame_time", "fixed_steps", "pending", "throttled"]) {
            if (!this.store.get(path))
                this.store.add(new Diagnostic(path, { suffix: path === "frame_time" ? "ms" : "" }));
        }
        const origCompute = device.createComputePipelineAsync.bind(device);
        device.createComputePipelineAsync = async (desc: GPUComputePipelineDescriptor) => {
            const start = performance.now();
            const pipeline = await origCompute(desc);
            this.recordCompile(desc.label ?? "", start, performance.now());
            return pipeline;
        };
        this._restorePatches.push(() => {
            device.createComputePipelineAsync = origCompute;
        });
        const origRender = device.createRenderPipelineAsync.bind(device);
        device.createRenderPipelineAsync = async (desc: GPURenderPipelineDescriptor) => {
            const start = performance.now();
            const pipeline = await origRender(desc);
            this.recordCompile(desc.label ?? "", start, performance.now());
            return pipeline;
        };
        this._restorePatches.push(() => {
            device.createRenderPipelineAsync = origRender;
        });

        // The synchronous constructor returns before the driver finishes compiling. A precompile scope
        // can record the later completion under the pipeline's own label.
        const origComputeSync = device.createComputePipeline.bind(device);
        device.createComputePipeline = (desc: GPUComputePipelineDescriptor) => {
            const start = performance.now();
            const pipeline = origComputeSync(desc);
            this.recordCompile(desc.label ?? "", start, performance.now());
            return pipeline;
        };
        this._restorePatches.push(() => {
            device.createComputePipeline = origComputeSync;
        });
        const origRenderSync = device.createRenderPipeline.bind(device);
        device.createRenderPipeline = (desc: GPURenderPipelineDescriptor) => {
            const start = performance.now();
            const pipeline = origRenderSync(desc);
            this.recordCompile(desc.label ?? "", start, performance.now());
            return pipeline;
        };
        this._restorePatches.push(() => {
            device.createRenderPipeline = origRenderSync;
        });

        const origCreateBuffer = device.createBuffer.bind(device);
        device.createBuffer = (desc) =>
            this.trackAlloc(origCreateBuffer(desc), desc.label ?? "", desc.size, "buffer");
        this._restorePatches.push(() => {
            device.createBuffer = origCreateBuffer;
        });

        const origCreateTexture = device.createTexture.bind(device);
        device.createTexture = (desc) =>
            this.trackAlloc(
                origCreateTexture(desc),
                desc.label ?? "",
                textureByteSize(desc),
                "texture",
            );
        this._restorePatches.push(() => {
            device.createTexture = origCreateTexture;
        });

        if (device.features.has("timestamp-query")) {
            this.ready = this.enableTimestamps(device, capacity);
            // initialize awaits it, but a loss can reject it before then.
            this.ready.catch(deviceRejected(device));
        }
    }

    private async enableTimestamps(device: GPUDevice, capacity: number): Promise<void> {
        device.pushErrorScope("validation");
        const count = capacity * 2;
        const bytes = count * 8;
        const querySet = device.createQuerySet({ type: "timestamp", count });
        const buffer = device.createBuffer({
            label: "profile-resolve",
            size: bytes,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
        });
        const staging = device.createBuffer({
            label: "profile-probe-staging",
            size: bytes,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        const target = device.createTexture({
            label: "profile-probe-target",
            size: [1, 1],
            format: "rgba8unorm",
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        let error: GPUError | null;
        try {
            for (let frame = 0; frame < 2; frame++) {
                const encoder = device.createCommandEncoder({ label: "profile-probe" });
                for (const first of [0, count - 4]) {
                    encoder
                        .beginRenderPass({
                            colorAttachments: [
                                { view: target.createView(), loadOp: "clear", storeOp: "store" },
                            ],
                            timestampWrites: {
                                querySet,
                                beginningOfPassWriteIndex: first,
                                endOfPassWriteIndex: first + 1,
                            },
                        })
                        .end();
                    encoder
                        .beginComputePass({
                            timestampWrites: {
                                querySet,
                                beginningOfPassWriteIndex: first + 2,
                                endOfPassWriteIndex: first + 3,
                            },
                        })
                        .end();
                }
                device.queue.submit([encoder.finish()]);
                const resolve = device.createCommandEncoder({ label: "profile-probe-resolve" });
                resolve.resolveQuerySet(querySet, 0, count, buffer, 0);
                resolve.copyBufferToBuffer(buffer, 0, staging, 0, bytes);
                device.queue.submit([resolve.finish()]);
            }
        } finally {
            error = await device.popErrorScope();
            target.destroy();
            staging.destroy();
        }
        if (!error && !this._disposed) {
            this.store.record("render/timestamp_query", 1);
            this._capacity = capacity;
            this._querySet = querySet;
            this._resolveBuffer = buffer;
            for (let i = 0; i < READ_RING; i++) {
                this._free.push({
                    bytes: new ArrayBuffer(0),
                    passes: [],
                    count: 0,
                    time: 0,
                    ready: false,
                    empty: new EmptyFrames(),
                });
            }
        } else {
            querySet.destroy();
            buffer.destroy();
        }
    }

    private trackAlloc<T extends GPUBuffer | GPUTexture>(
        obj: T,
        label: string,
        bytes: number,
        kind: "buffer" | "texture",
    ): T {
        const totals = kind === "buffer" ? "bufferBytes" : "textureBytes";
        const origDestroy = obj.destroy.bind(obj);
        const path = `memory/allocations/${kind}/${encodeLabel(label)}#${this._allocationId++}`;
        const allocation: ResourceAlloc = { destroy: origDestroy };
        this.store.record(path, bytes, undefined, "B");
        const totalPath = `memory/${totals}`;
        this.store.record(
            totalPath,
            (this.store.get(totalPath)?.value() ?? 0) + bytes,
            undefined,
            "B",
        );
        this.sizes.set(obj, allocation);
        (obj as { destroy: () => void }).destroy = () => {
            if (this.sizes.get(obj) !== allocation) return;
            this.store.record(
                totalPath,
                this.store.get(totalPath)!.value()! - bytes,
                undefined,
                "B",
            );
            this.sizes.delete(obj);
            this.store.remove(path);
            origDestroy();
        };
        return obj;
    }

    dispose(): void {
        this._disposed = true;
        this._readbackFailed = false;
        this._readbackError = undefined;
        for (const restore of this._restorePatches.reverse()) restore();
        this._restorePatches.length = 0;
        this._querySet?.destroy();
        this._querySet = null;
        this._resolveBuffer?.destroy();
        this._resolveBuffer = null;
        this._free.length = 0;
        this._reads.fill(undefined);
        this._head = this._tail = this._pending = 0;
        for (const [resource, allocation] of this.sizes) {
            (resource as { destroy: () => void }).destroy = allocation.destroy;
        }
        this.sizes.clear();
        for (const diagnostic of this.store.iter()) {
            if (diagnostic.path.path.startsWith("memory/allocations/"))
                this.store.remove(diagnostic.path);
        }
        this.indirect.clear();
        this._paths.clear();
        this._slotCache.length = 0;
        this._passes.length = 0;
        this._capacity = 0;
        this.store.record("memory/bufferBytes", 0, undefined, "B");
        this.store.record("memory/textureBytes", 0, undefined, "B");
    }

    record(name: string, measurement: Readonly<Float64Array>): void {
        this._cpu.add(this.paths(name).cpu, measurement[1]);
    }

    recordIndirect(name: string, count: number): void {
        this.indirect.set(name, (this.indirect.get(name) ?? 0) + count);
        this.store.record(this.paths(name).indirect, this.indirect.get(name)!);
    }

    reset(world: World): void {
        this._cpu.finish(this.measurement);
        this.measurement[0] += world.time.rawDeltaTime;
        if (this.indirect.size) this.indirect.clear();
        this._nextSlot = 0;
    }

    span(name: string): GPUComputePassTimestampWrites | undefined {
        if (!this._querySet) return undefined;
        const slot = this._nextSlot;
        if (slot >= this._capacity) return undefined;
        this._passes[slot] = name;
        this._nextSlot = slot + 1;
        let cached = this._slotCache[slot];
        if (!cached) {
            cached = {
                querySet: this._querySet,
                beginningOfPassWriteIndex: slot * 2,
                endOfPassWriteIndex: slot * 2 + 1,
            };
            this._slotCache[slot] = cached;
        }
        return cached;
    }

    // Request prior-frame query timestamps at frame begin, before resetting query indices. Queue
    // order puts the resolve and copy after every prior submission and before the next frame's writes.
    // Capture pass names with the request so later frames cannot relabel an arriving result. The world
    // pool owns staging; READ_RING bounds only the profiling metadata in flight.
    resolve(world: World): void {
        const querySet = this._querySet;
        const resolveBuffer = this._resolveBuffer;
        if (!querySet || !resolveBuffer) return;
        const queryCount = this._nextSlot * 2;
        if (queryCount === 0) {
            if (this._pending > 0) {
                const last = (this._tail + READ_RING - 1) % READ_RING;
                this._reads[last]!.empty.push(this.measurement);
            } else {
                this._gpu.finish(this.measurement);
            }
            return;
        }
        const slot = this._free.pop();
        if (!slot) {
            // Bevy's diagnostic recorder finish_frame allocates a new FrameData when none has
            // finished mapping. This bounded ring instead leaves an explicit gap, never a zero.
            this.store.record(
                "render/gpu_unsampled_frames",
                ++this._unsampled,
                this.measurement[0],
            );
            return;
        }
        slot.count = this._nextSlot;
        slot.time = this.measurement[0];
        slot.ready = false;
        slot.empty.reset(slot.time);
        this._reads[this._tail] = slot;
        this._tail = (this._tail + 1) % READ_RING;
        this._pending++;
        for (let i = 0; i < this._nextSlot; i++) slot.passes[i] = this._passes[i];
        world.readback
            .request(queryCount * 8, "profile-timestamps", (encoder, staging) => {
                encoder.resolveQuerySet(querySet, 0, queryCount, resolveBuffer, 0);
                encoder.copyBufferToBuffer(resolveBuffer, 0, staging, 0, queryCount * 8);
            })
            .then(
                (result) => {
                    if (this._disposed) return;
                    slot.bytes = result.bytes;
                    slot.ready = true;
                },
                (error: unknown) => {
                    if (this._disposed) return;
                    this._free.push(slot);
                    this._readbackError = error;
                    this._readbackFailed = true;
                },
            );
    }

    drain(): void {
        if (this._readbackFailed)
            throw new Error("profile timestamp readback failed", { cause: this._readbackError });
        while (this._pending > 0 && this._reads[this._head]!.ready) {
            const slot = this._reads[this._head]!;
            this._reads[this._head] = undefined;
            this._head = (this._head + 1) % READ_RING;
            this._pending--;
            if (slot.count > 0) {
                const data = new BigUint64Array(slot.bytes);
                const order = this._intervalOrder;
                order.length = slot.count;
                // Godot's consecutive-timestamp delta, bounded by each WebGPU span: rows
                // measure progress beyond earlier submitted passes, not overlapping wait time.
                let maxEnd = 0n;
                for (let i = 0; i < slot.count; i++) {
                    order[i] = i;
                    const name = slot.passes[i];
                    const begin = data[i * 2];
                    const end = data[i * 2 + 1];
                    const start = begin > maxEnd ? begin : maxEnd;
                    this._gpu.add(
                        this.paths(name).gpu,
                        Number(end > start ? end - start : 0n) / 1e6,
                    );
                    if (end > maxEnd) maxEnd = end;
                }
                // Pass envelopes can overlap on tile GPUs. Count their union, not exclusive costs
                // or the first-to-last envelope, which would include gaps between passes.
                order.sort((a, b) => (data[a * 2] < data[b * 2] ? -1 : 1));
                let begin = data[order[0] * 2];
                let end = data[order[0] * 2 + 1];
                let total = 0n;
                for (let i = 1; i < order.length; i++) {
                    const nextBegin = data[order[i] * 2];
                    const nextEnd = data[order[i] * 2 + 1];
                    if (nextBegin > end) {
                        total += end - begin;
                        begin = nextBegin;
                    }
                    if (nextEnd > end) end = nextEnd;
                }
                // Frame diagnostics live outside Bevy's render/<span>/elapsed_gpu pass namespace.
                this._gpu.add("frame/elapsed_gpu", Number(total + end - begin) / 1e6);
            }
            this._free.push(slot);
            this._gpuClock[0] = slot.time;
            this._gpu.finish(this._gpuClock);
            slot.empty.drain(this._gpu);
        }
    }

    /** @internal — also the `world.gpu.precompiled` sink for typed pipelines. */
    recordCompile(label: string, start: number, end: number): void {
        this.store.record(this.paths(label).compile, end - start, end / 1000, "ms");
        if (start < this._compileEarliest) this._compileEarliest = start;
        if (end > this._compileLatest) this._compileLatest = end;
        this.store.record(
            "compile/elapsed",
            this._compileLatest - this._compileEarliest,
            end / 1000,
            "ms",
        );
    }
}

const CHANNELS: Readonly<Record<string, number>> = { r: 1, rg: 2, rgba: 4, bgra: 4 };
const TEXEL_BYTES: Readonly<Record<string, number>> = {
    stencil8: 1,
    depth16unorm: 2,
    "depth32float-stencil8": 5,
};

/** One format's block: its width and height in texels, and its bytes. */
function texelBlock(format: string): [number, number, number] {
    const astc = /^astc-(\d+)x(\d+)/.exec(format);
    if (astc) return [Number(astc[1]), Number(astc[2]), 16];
    if (/^(bc|etc2|eac)/.test(format))
        return [4, 4, /^(bc1|bc4|etc2-rgb8(a1)?unorm|eac-r11)/.test(format) ? 8 : 16];
    const sized = /^(rgba|bgra|rg|r)(8|16|32)(?=unorm|snorm|uint|sint|float)/.exec(format);
    // The rest, such as rgb10a2unorm and depth24plus, pack a texel in 4 bytes.
    return [
        1,
        1,
        sized ? (CHANNELS[sized[1]!]! * Number(sized[2])) / 8 : (TEXEL_BYTES[format] ?? 4),
    ];
}

/** The bytes a texture's texels take, over its mips, layers and samples. @internal */
export function textureByteSize(desc: GPUTextureDescriptor): number {
    const [width, height, layers] = normalizeSize(desc.size);
    const [blockWidth, blockHeight, bytes] = texelBlock(desc.format);
    let total = 0;
    for (let mip = 0; mip < (desc.mipLevelCount ?? 1); mip++) {
        const depth = desc.dimension === "3d" ? Math.max(1, layers >> mip) : layers;
        total +=
            Math.ceil(Math.max(1, width >> mip) / blockWidth) *
            Math.ceil(Math.max(1, height >> mip) / blockHeight) *
            depth *
            bytes;
    }
    return total * (desc.sampleCount ?? 1);
}

function normalizeSize(size: GPUExtent3DStrict): [number, number, number] {
    if (Array.isArray(size)) return [size[0], size[1] ?? 1, size[2] ?? 1];
    const dict = size as GPUExtent3DDictStrict;
    return [dict.width, dict.height ?? 1, dict.depthOrArrayLayers ?? 1];
}

export interface ViewportData {
    canvasWidth: number;
    canvasHeight: number;
    cssWidth: number;
    cssHeight: number;
    dpr: number;
    fullscreen: boolean;
}

interface OverlayData {
    fps: number;
    frameTime: number;
    fenceWaitMs: number;
    gapMs: number;
    fixedSteps: number;
    throttled: boolean;
    pending: number;
    memBuffers: number;
    memTextures: number;
    memTotal: number;
    memCount: number;
    memDetails: { kind: string; label: string; bytes: number }[];
    compileEntries: [string, number][];
    compileTotalMs: number;
    viewport: ViewportData | null;
}

export interface Overlay {
    bounds(): Readonly<{
        x: number;
        y: number;
        width: number;
        height: number;
        top: number;
        right: number;
        bottom: number;
        left: number;
    }>;
    update(store: DiagnosticsStore): void;
    destroy(): void;
}

/** @internal */
export function* diagnosticEntries(
    store: DiagnosticsStore,
    prefix: string,
    field: string,
): IterableIterator<[string, number]> {
    for (const diagnostic of store.iter()) {
        const path = diagnostic.path.path;
        // compile/elapsed, the total, overlaps the prefix and field of its rows.
        if (
            path.length >= prefix.length + field.length &&
            path.startsWith(prefix) &&
            path.endsWith(field)
        ) {
            const value = diagnostic.smoothed();
            if (value !== undefined && (!field.startsWith("/elapsed_") || value >= TIMING_FLOOR_MS))
                yield [decodeLabel(path.slice(prefix.length, -field.length)), value];
        }
    }
}

/** @internal */
export function collectStats(store: DiagnosticsStore): OverlayData {
    const value = (path: string) => store.get(path)?.value() ?? 0;
    const rawMs = store.get("frame_time")?.smoothed() ?? 0;
    const fenceWaitMs = store.get("frame/fence_wait")?.smoothed() ?? 0;
    const memDetails: OverlayData["memDetails"] = [];
    for (const diagnostic of store.iter()) {
        const path = diagnostic.path.path;
        const bytes = diagnostic.value() ?? 0;
        if (!path.startsWith("memory/allocations/") || bytes === 0) continue;
        const parts = path.slice(19).split("/");
        memDetails.push({
            kind: parts[0],
            label: decodeLabel(parts[1].replace(/#\d+$/, "")),
            bytes,
        });
    }
    return {
        fps: store.get("fps")?.smoothed() ?? 0,
        frameTime: rawMs,
        fenceWaitMs,
        gapMs: Math.max(
            0,
            rawMs - cpuTotal(new Map(diagnosticEntries(store, "render/", "/elapsed_cpu"))),
        ),
        fixedSteps: value("fixed_steps"),
        throttled: value("throttled") !== 0,
        pending: value("pending"),
        memBuffers: value("memory/bufferBytes") / MB,
        memTextures: value("memory/textureBytes") / MB,
        memTotal: (value("memory/bufferBytes") + value("memory/textureBytes")) / MB,
        memCount: memDetails.length,
        memDetails: memDetails.sort((a, b) => b.bytes - a.bytes),
        compileEntries: [...diagnosticEntries(store, "compile/", "/elapsed")],
        compileTotalMs: value("compile/elapsed"),
        viewport: collectViewport(),
    };
}

export const profileUi = {
    create: () => ({
        overlay: null as Overlay | null,
        visible: false,
        chords: new Map<string, () => void>(),
    }),
};

/** Register a physical KeyboardEvent.code under F3. Replaces any handler for that code.
 * Requires DiagnosticsOverlayPlugin. The registration lasts until replaced or the World is disposed.
 */
export function registerDebugChord(world: World, code: string, handler: () => void): void {
    world.resource(profileUi).chords.set(code, handler);
}

/** Measure the current profiler layout in viewport CSS pixels without changing visibility.
 * Returns undefined without a document. Closed overlays are measured synchronously and removed
 * before painting; an open overlay retains its expanded sections.
 */
export function profilerBounds(world: World): ReturnType<Overlay["bounds"]> | undefined {
    return measureProfiler(world);
}

/**
 * show or hide the profiler overlay — the same HUD F3 toggles, driven from code. Off by default; call
 * `showProfiler(world)` in a plugin `warm` to surface the numbers on open without a keypress. F3 still toggles
 * it alongside. Returns the previous visibility. Requires {@link DiagnosticsOverlayPlugin}.
 */
export function showProfiler(world: World, show = true): boolean {
    const _profileUi = world.resource(profileUi);
    const previous = _profileUi.visible;
    _profileUi.visible = show;
    if (!_profileUi.visible && _profileUi.overlay) {
        _profileUi.overlay.destroy();
        _profileUi.overlay = null;
    }
    return previous;
}

// Resolve prior-frame queries before reset clears their count, and before new GPU work overwrites them.
// Drain only completed readbacks; arrival may trail the sampled frame.
const ProfileFrameBeginSystem: System = {
    group: "setup",
    first: true,
    update(world: World) {
        const profiler = world.resource(recorder);
        profiler.drain();
        profiler.resolve(world);
        profiler.reset(world);
    },
};

const ProfileFrameStatsSystem: System = {
    group: "simulation",
    first: true,
    update(world) {
        const t = world.time;
        const store = world.resource(DiagnosticsStore);
        const measurement = world.resource(recorder).measurement;
        if (t.rawDeltaTime > 0) {
            measurement[1] = 1 / t.rawDeltaTime;
            store.get("fps")!.addMeasurementBuffer(measurement);
            measurement[1] = t.rawDeltaTime * 1000;
            store.get("frame_time")!.addMeasurementBuffer(measurement);
        }
        measurement[1] = t.fixedSteps;
        store.get("fixed_steps")!.addMeasurementBuffer(measurement);
        measurement[1] = world.gpu.pending();
        store.get("pending")!.addMeasurementBuffer(measurement);
        measurement[1] = Number(t.throttled);
        store.get("throttled")!.addMeasurementBuffer(measurement);
    },
};

// runs in the draw group's "last" bucket and refreshes the overlay from the drained per-frame state.
// Resolve lives at the frame's start, not here — capturing queries at the tail races the render submit.
const ProfileRenderSystem: System = {
    group: "draw",
    last: true,
    update(world: World) {
        const _profileUi = world.resource(profileUi);

        if (!_profileUi.visible) return;
        if (!_profileUi.overlay) _profileUi.overlay = mountProfiler();
        _profileUi.overlay?.update(world.resource(DiagnosticsStore));
    },
};

/**
 * Records CPU/GPU timings, memory and pipeline compilation into the World's DiagnosticsStore.
 * Add DiagnosticsOverlayPlugin separately for the F3 HUD.
 * Tracking starts at device acquisition, independent of plugin order. Composed systems
 * may record phase timings through the world's record sink; this plugin adds no simulation.
 * Each render/<span>/elapsed_gpu row measures its end minus the latest earlier pass end in
 * submission order, starting no earlier than its own begin and clamped to zero. Nonoverlapping
 * passes read their spans; contained passes read zero. frame/elapsed_gpu remains the span union.
 * Repeated labels sum per presented frame; missing spans sample zero. CPU publishes at the next
 * frame begin, GPU after readback in sampled-frame order. Smoothing uses unscaled frame time.
 * Saturated GPU readbacks leave unsampled gaps, counted cumulatively in render/gpu_unsampled_frames.
 */
export const ProfilePlugin: Plugin = {
    name: "Profile",
    gpu: { preferredFeatures: TIMESTAMP },
    systems: [ProfileFrameBeginSystem, ProfileFrameStatsSystem],
    dependencies: [],

    prepareGpu(world, compute) {
        const profiler = world.resource(recorder);
        profiler.store = world.resource(DiagnosticsStore);
        world.onDispose(() => profiler.dispose());
        profiler.attach(compute.device);

        compute.span = (name) => profiler.span(name);
        compute.indirect = (name, count) => profiler.recordIndirect(name, count);
        compute.precompiled = (label, start, end) => profiler.recordCompile(label, start, end);
        world.recordSink = (name, measurement) => profiler.record(name, measurement);
        world.fenceWaitSink = (ms) => {
            profiler.store.record("frame/fence_wait", ms, undefined, "ms");
        };
    },

    async initialize(world) {
        await world.resource(recorder).ready;
    },

    dispose(world: World) {
        const compute = world.gpu;
        compute.span = undefined;
        compute.indirect = undefined;
        compute.precompiled = undefined;
        world.recordSink = undefined;
        world.fenceWaitSink = undefined;
    },
};

/** Optional F3 overlay reading the diagnostics collected by ProfilePlugin. */
export const DiagnosticsOverlayPlugin: Plugin = {
    name: "DiagnosticsOverlay",
    dependencies: [ProfilePlugin],
    systems: [ProfileRenderSystem],
    initialize(world: World) {
        const ui = world.resource(profileUi);
        // World disposal must remove the DOM mount even without App.dispose().
        world.onDispose(() => {
            ui.overlay?.destroy();
            ui.overlay = null;
        });

        const { window } = globalThis as typeof globalThis & { window?: EventTarget };
        if (window) {
            let held = false;
            let chord = false;
            const consumed = new Set<string>();
            window.addEventListener(
                "keydown",
                (event) => {
                    const e = event as Event & { code: string };
                    if (e.code === "F3") {
                        e.preventDefault();
                        if (!held) chord = false;
                        held = true;
                        return;
                    }
                    if (consumed.has(e.code)) {
                        e.stopPropagation();
                        e.preventDefault();
                        return;
                    }
                    if (!held) return;
                    chord = true;
                    const handler = ui.chords.get(e.code);
                    if (!handler) return;
                    consumed.add(e.code);
                    e.stopPropagation();
                    e.preventDefault();
                    handler();
                },
                { capture: true, signal: world.signal },
            );
            window.addEventListener(
                "keyup",
                (event) => {
                    const e = event as Event & { code: string };
                    if (consumed.delete(e.code)) {
                        e.stopPropagation();
                        e.preventDefault();
                    }
                    if (e.code !== "F3") return;
                    e.preventDefault();
                    if (held && !chord) showProfiler(world, !ui.visible);
                    held = false;
                },
                { capture: true, signal: world.signal },
            );
            window.addEventListener(
                "blur",
                () => {
                    held = false;
                    consumed.clear();
                },
                { signal: world.signal },
            );
        }
    },
};
