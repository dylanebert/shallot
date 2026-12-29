import { existsSync, mkdtempSync, readdirSync, readFileSync, realpathSync } from "node:fs";
import { SourceMap } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { removeTestDirectory } from "../../scripts/test-directory";
import { type AdapterFacts, classifyAdapter } from "../../src/engine/runtime";
import { attribute, originalPosition, subjectSite } from "./allocation-sampler.mjs";
import { CAPTURE_CONTRACT } from "@dylanebert/shallot/rendering";
import { confirmOnDisplay, openOnDisplay } from "./display-seat";
import { launchPlan } from "./launch";
import { resolveViteCli } from "../../src/project/vite-command";
import { resolveSeat } from "./seat";
import { BROWSER_CONFIG } from "@dylanebert/shallot/testing";
import {
    type AllocationSample,
    type AllocationSite,
    type AllocationWindow,
    TIER_FLAGS,
} from "./allocation";
import { normalizePath } from "../../src/project/paths";

/** one collection in the steady windows, read from V8's GC trace over CDP */
export interface Collection {
    /** "minor" for a scavenge, "major" for a mark-compact */
    kind: "minor" | "major";
    /** trace clock microseconds at the start of the pause */
    at: number;
    /** pause milliseconds */
    pause: number;
    /** bytes promoted out of the young generation by this collection */
    promoted: number;
    /** V8's own reason for the collection */
    reason: string;
    /** true when this is the collection the harness forced before a window, not the page's own */
    forced: boolean;
}

/** one presented-frame interval above one and a half refresh periods, and the collection inside it */
export interface LongFrame {
    /** trace clock microseconds at the start of the frame that ran long */
    at: number;
    /** the interval in milliseconds */
    gap: number;
    /** the collection inside the interval, or null when none */
    collection: Collection | null;
}

/** the GC and frame-pacing evidence read from the trace over the steady windows */
export interface PlayTrace {
    /** the refresh period the long-frame threshold is derived from: the median frame interval, ms */
    period: number;
    /** presented-frame intervals seen over the traced span */
    frames: number;
    collections: readonly Collection[];
    longFrames: readonly LongFrame[];
}

/**
 * the monitor a page sample presented on: what the seat declared, what the compositor reports that monitor
 * runs at, and what the page actually presented at. A window's wall-clock length is its frame count over
 * the presented rate, so a reader can see from this which display a table came from.
 */
export interface DisplaySeat {
    /** the monitor named by `SHALLOT_DISPLAY_SEAT`, on which the page was placed and verified */
    declared: string;
    /** the declared monitor's current mode, Hz, as the compositor reports it */
    refreshRate: number;
    /** the rate the page presented at over the traced windows, Hz, from its own presented-frame intervals */
    presented: number;
}

/** a page window: its engine sites, and the bytes {@link browserAllocated} admits, which it does not list */
export interface PageWindow extends AllocationWindow {
    /** sampled bytes {@link browserAllocated} admits */
    browser: number;
}

/**
 * a page sample: the steady windows and control of {@link AllocationSample}, and the adapter it ran on. Windows and
 * survivors list only the sites {@link browserAllocated} does not admit.
 */
export interface PageSample extends AllocationSample {
    windows: readonly PageWindow[];
    /** the positively identified real adapter the display seat resolved on */
    adapter: string;
    /** the monitor the page was pinned to, and the rate it presented there */
    display: DisplaySeat;
    /** the run frame's own site, where the control's literal is credited */
    loopSite: string;
    /** sites of a fourth window's allocations still live after a full collection */
    survivors: readonly AllocationSite[];
    /** survivor bytes {@link browserAllocated} admits */
    survivorsBrowser: number;
    /** the control span, bracketed as the windows are */
    controlSpan: AllocationWindow;
    /** the GC trace and long-frame correlation over the steady windows */
    trace: PlayTrace;
}

type CallFrame = Parameters<typeof subjectSite>[0] & { url: string; scriptId: string };
type FrameCount = { __shallotFrames: number };

// The page's run frame: the engine's frame loop, `runApp`'s `frame` method in the app module. A method keeps its
// property name through minification, so a production build's profile still names it.
const FRAME_LOOP = {
    source: resolve(import.meta.dir, "../../src/engine/app/index.ts"),
    name: "frame",
};

/** the name of the harness's frame at each WebGPU method and at the `devicePixelRatio` getter */
const BROWSER_BOUNDARY = "shallotBrowserBoundary";

/**
 * The harness's frame at the WebGPU API, injected into every document before the page's scripts. The sampler
 * charges an allocation to the outermost optimized JavaScript frame, so what Blink allocates inside a WebGPU call
 * would land on whichever engine function inlined the call. Each `GPU*` prototype method is replaced by a
 * forwarding function V8 never optimizes, and so never inlines, which stays on the stack between the engine's
 * caller and the browser. It forwards exactly the caller's arguments, so every call behaves as it does
 * unwrapped; its arguments object is allocated beneath the boundary and admitted with the browser's work. The
 * engine's argument expressions still run in the engine's frame. The `devicePixelRatio` getter takes the same
 * frame: at a fractional ratio, each read returns a heap number the browser allocates.
 */
const BROWSER_BOUNDARY_SCRIPT = `(() => {
    const forward = (original) =>
        function ${BROWSER_BOUNDARY}(a, b, c, d, e, f, g) {
            switch (arguments.length) {
                case 0: return original.call(this);
                case 1: return original.call(this, a);
                case 2: return original.call(this, a, b);
                case 3: return original.call(this, a, b, c);
                case 4: return original.call(this, a, b, c, d);
                case 5: return original.call(this, a, b, c, d, e);
                case 6: return original.call(this, a, b, c, d, e, f);
                case 7: return original.call(this, a, b, c, d, e, f, g);
                default: return Reflect.apply(original, this, arguments);
            }
        };
    let methods = 0;
    for (const name of Object.getOwnPropertyNames(globalThis)) {
        const constructor = globalThis[name];
        if (!name.startsWith("GPU") || typeof constructor !== "function" || !constructor.prototype) continue;
        const prototype = constructor.prototype;
        for (const key of Object.getOwnPropertyNames(prototype)) {
            const descriptor = Object.getOwnPropertyDescriptor(prototype, key);
            if (key === "constructor" || typeof descriptor?.value !== "function") continue;
            const boundary = forward(descriptor.value);
            %NeverOptimizeFunction(boundary);
            Object.defineProperty(prototype, key, { ...descriptor, value: boundary });
            methods++;
        }
    }
    const ratio = Object.getOwnPropertyDescriptor(window, "devicePixelRatio");
    const get = forward(ratio.get);
    %NeverOptimizeFunction(get);
    Object.defineProperty(window, "devicePixelRatio", { ...ratio, get });
    window.__shallotBoundaryMethods = methods;
})();
`;

/**
 * True for a sample admitted as the browser's: one whose frames from the innermost browser boundary down are all
 * native, so the harness's boundary frame is admitted with the browser call it wraps, or whose innermost frame is
 * any native `then`.
 */
export function browserAllocated(row: AllocationSite): boolean {
    const stack = row.stack ?? [];
    const last = stack[stack.length - 1];
    if (last?.native && last.functionName === "then") return true;
    const boundary = stack.findLastIndex(
        (frame) => frame.native && frame.functionName === BROWSER_BOUNDARY,
    );
    return boundary >= 0 && stack.slice(boundary + 1).every((frame) => frame.native);
}

/** `sites` split into the engine's, which are listed, and the bytes {@link browserAllocated} admits. */
function admitBrowser(sites: readonly AllocationSite[]): { sites: AllocationSite[]; browser: number } {
    const engine: AllocationSite[] = [];
    let browser = 0;
    for (const row of sites) {
        if (browserAllocated(row)) browser += row.bytes;
        else engine.push(row);
    }
    return { sites: engine, browser };
}

/**
 * The harness's frame counter, injected into every document. It is read over CDP to step and bracket
 * windows; it is deliberately not an allocation.
 */
const FRAME_TICK_SCRIPT = `(() => {
    const counter = window;
    counter.__shallotFrames = 0;
    const tick = () => {
        counter.__shallotFrames++;
        requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
})();
`;

/** frames the control span steps under the breakpoint. */
const CONTROL_FRAMES = 60;

/** one span the page's presented rate is read over. Each rate is the lower of two of them. */
const RATE_SPAN_MS = 250;

/** how often a frame wait re-reads the page's frame count; each wait can overshoot by this much. */
const ADVANCE_POLL_MS = 50;

/** the trace categories the GC, frame-pacing and optimization evidence is read from. */
const TRACE_CATEGORIES = [
    "devtools.timeline",
    "disabled-by-default-v8.gc",
    "disabled-by-default-v8.compile",
];

/**
 * V8's events for installing new code for a function. The code's metadata is heap-allocated, and the sampler
 * charges it to the function or its caller, so a window holding one is no reading of what the page allocates.
 */
const TIER_EVENTS = [
    "V8.OptimizeCode",
    "V8.MaglevPrepare",
    "V8.FinalizeBaselineConcurrentCompilation",
];

/** how many times a window is taken before a page that compiles in every one fails. */
const WINDOW_ATTEMPTS = 24;

/** a long frame is a presentation interval above this multiple of the measured refresh period. */
const LONG_FRAME = 1.5;

/**
 * the trace's name for one presented animation frame. The page runs more than one rAF callback (the
 * harness's frame counter beside the engine's loop), and Chromium emits `FireAnimationFrame` per
 * callback, so the callback event does not count frames; the presentation event is emitted once per
 * frame that reached the display, which is also what a dropped frame is missing.
 */
const FRAME_EVENT = "AnimationFrame::Presentation";

/**
 * V8's reasons for the collections the harness's own CDP calls cause: `HeapProfiler.collectGarbage`
 * before each window, and the sampling profiler's own start and stop. Neither is steady play's, so both
 * are reported apart from play's own collections.
 */
const FORCED_REASONS = ["low memory notification", "sampling profiler"];

/** one raw trace event, as `Tracing.dataCollected` delivers it. */
type TraceEvent = {
    name: string;
    ts: number;
    dur?: number;
    pid?: number;
    tid?: number;
    args?: Record<string, unknown>;
};

/**
 * the collections, presented frames and long frames in `segments`, each one unbroken trace. `MinorGC` and
 * `MajorGC` carry the pause on the devtools timeline; `V8.GCTraceGCNVP` carries the same collection's reason and promoted bytes,
 * matched by order. {@link FRAME_EVENT} is the page's own presented frame, in the same trace clock, so a
 * long frame and a collection are compared without crossing clocks. Every read is restricted to the one
 * thread the collections ran on, so another process's frames never enter the correlation.
 */
function readTrace(segments: readonly (readonly TraceEvent[])[]): PlayTrace {
    const events = segments.flat();
    const gc = events.find((event) => event.name === "MinorGC" || event.name === "MajorGC");
    const onThread = (event: TraceEvent) =>
        gc === undefined || (event.pid === gc.pid && event.tid === gc.tid);
    const nvp: { reason: string; promoted: number }[] = [];
    for (const event of events) {
        if (event.name !== "V8.GCTraceGCNVP" || !onThread(event)) continue;
        const value = (event.args as { value?: string } | undefined)?.value;
        if (typeof value !== "string") continue;
        const parsed = JSON.parse(value) as { promoted?: number; reason?: string };
        nvp.push({ reason: parsed.reason ?? "", promoted: parsed.promoted ?? 0 });
    }
    const collections: Collection[] = [];
    let index = 0;
    for (const event of events
        .filter(
            (event) => (event.name === "MinorGC" || event.name === "MajorGC") && onThread(event),
        )
        .sort((a, b) => a.ts - b.ts)) {
        const detail = nvp[index++];
        collections.push({
            kind: event.name === "MajorGC" ? "major" : "minor",
            at: event.ts,
            pause: (event.dur ?? 0) / 1000,
            promoted: detail?.promoted ?? 0,
            reason: detail?.reason ?? "",
            forced: FORCED_REASONS.includes(detail?.reason ?? ""),
        });
    }
    const intervals = segments.flatMap((segment) => {
        const presented = segment
            .filter((event) => event.name === FRAME_EVENT && onThread(event))
            .sort((a, b) => a.ts - b.ts);
        return presented.slice(1).map((event, i) => ({ from: presented[i].ts, to: event.ts }));
    });
    const sorted = intervals.map(({ from, to }) => (to - from) / 1000).sort((a, b) => a - b);
    const period = sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)] : 0;
    const longFrames: LongFrame[] = [];
    for (const { from, to } of intervals) {
        const gap = (to - from) / 1000;
        if (period === 0 || gap <= LONG_FRAME * period) continue;
        longFrames.push({
            at: from,
            gap,
            collection: collections.find((row) => row.at >= from && row.at <= to) ?? null,
        });
    }
    return { period, frames: intervals.length, collections, longFrames };
}

/** the control's one literal per frame, allocated where the frame loop begins and never breaking. */
const CONTROL_CONDITION = "(globalThis.__shallotControl = { frame: 0 }), false";

/** The adapter the page's own WebGPU reaches, as the facts the seat policy classifies. */
async function adapterFacts(page: import("playwright").Page): Promise<AdapterFacts> {
    return page.evaluate(async () => {
        const gpu = navigator.gpu;
        if (!gpu) return { present: false };
        const adapter = await gpu.requestAdapter();
        if (!adapter) return { present: false };
        const info = adapter.info as (GPUAdapterInfo & { isFallbackAdapter?: boolean }) | undefined;
        return {
            present: true,
            info: {
                vendor: info?.vendor,
                architecture: info?.architecture,
                device: info?.device,
                description: info?.description,
                isFallbackAdapter: info?.isFallbackAdapter,
            },
        };
    });
}

async function startPreview(
    projectDir: string,
    outDir: string,
    timeoutMs: number,
): Promise<{ origin: string; close(): Promise<void> }> {
    const origin = "http://127.0.0.1:4175";
    const child = Bun.spawn(
        [
            process.execPath,
            resolveViteCli(projectDir),
            "preview",
            "--host",
            "127.0.0.1",
            "--port",
            "4175",
            "--strictPort",
            "--outDir",
            outDir,
        ],
        { cwd: projectDir, stdout: "inherit", stderr: "inherit" },
    );
    let exitCode: number | undefined;
    const exited = child.exited.then((code) => {
        exitCode = code;
        return code;
    });
    const close = async () => {
        if (exitCode !== undefined) return;
        child.kill();
        await exited;
    };
    const deadline = performance.now() + timeoutMs;
    try {
        while (performance.now() < deadline) {
            if (exitCode !== undefined) throw new Error(`Vite preview exited with status ${exitCode}`);
            try {
                const response = await fetch(origin);
                if (response.ok) {
                    await response.body?.cancel();
                    return { origin, close };
                }
                await response.body?.cancel();
            } catch {}
            await Bun.sleep(50);
        }
        throw new Error(`Vite preview did not become ready at ${origin}`);
    } catch (error) {
        await close();
        throw error;
    }
}

/**
 * Build `projectDir` with its own Vite config and preview server, then open it in the display seat's
 * headed Chromium, resolving the seat on the adapter the page reaches. The page's own
 * frame loop is the run frame, attributed by the same rule as {@link sampleAllocation}, and what
 * {@link browserAllocated} admits is counted, not listed. Once the loop runs, wait `warm` frames, then sample
 * `frames` after warm, after twice that, and an A/A repeat, each after a collection, retaking a window V8
 * installed code in. The control runs last, over {@link CONTROL_FRAMES} frames: a conditional breakpoint where the frame loop begins allocates one
 * literal per frame. Halfway through the warm, the page's presented rate is read under both of those
 * conditions and reported in `runtime`, and the calls that step no frame are timed once; a page that cannot
 * supply the frames still to come and that reserve before `deadline` refuses its premise before any sampled
 * window. Every wait ends by `deadline`, a `performance.now()` time, and the build, server and browser are
 * gone when it returns. Needs the `display` requirement resolved.
 */
export async function samplePage(
    projectDir: string,
    { warm, frames, deadline }: { warm: number; frames: number; deadline: number },
): Promise<PageSample> {
    if (!Number.isInteger(frames) || frames <= 0 || !Number.isInteger(warm) || warm < frames)
        throw new Error("page sampler: needs integer warm >= frames > 0");
    const plan = launchPlan(process.platform);
    if ("refused" in plan) throw new Error(`display seat unavailable: ${plan.refused}`);
    const declared = process.env.SHALLOT_DISPLAY_SEAT?.trim();
    if (!declared) throw new Error("display seat unavailable: no headed display is declared");
    const app = realpathSync(FRAME_LOOP.source);
    const remaining = () => Math.max(1, deadline - performance.now());
    // The premise is the page's measured rate, and it is proved partway through. Before it, a call that runs
    // out of time may be a host too slow to hold the premise at all, so it refuses. After it, the row has
    // just proved this host steps frames fast enough, so a call that then runs out of time is the page
    // hanging: a failure of the claim, which is exactly what this row exists to notice.
    const outOfTime = (message: string) => new Error(message);
    // Every slow call races the deadline, so a hang still reaches `finally` before the row's budget ends.
    // Either way the error names the call.
    const bounded = <T>(what: string, work: Promise<T>): Promise<T> => {
        let timer: ReturnType<typeof setTimeout> | undefined;
        const late = new Promise<never>((_, reject) => {
            timer = setTimeout(
                () => reject(outOfTime(`${what} did not finish by the deadline`)),
                remaining(),
            );
        });
        const named = work.catch((error: unknown) => {
            if (error instanceof Error && error.name === "TimeoutError")
                throw outOfTime(`${what} timed out: ${error.message.split("\n")[0]}`);
            throw error;
        });
        return Promise.race([named, late]).finally(() => clearTimeout(timer));
    };

    const outDir = mkdtempSync(join(tmpdir(), "shallot-page-"));
    let preview: { origin: string; close(): Promise<void> } | undefined;
    let browser: import("playwright").Browser | undefined;
    try {
        // Build the project's own Vite config, then inspect the same output through its preview server.
        const { buildWeb } = await import("../../src/project/build");
        await bounded("the web build", buildWeb(projectDir, { outDir, sourcemap: true }));
        preview = await startPreview(projectDir, outDir, remaining());
        const { origin } = preview;
        const maps = new Map<string, { map: SourceMap; base: string }>();
        for (const file of Array.from(readdirSync(outDir, { recursive: true }) as string[], normalizePath)) {
            const mapFile = join(outDir, `${file}.map`);
            if (file.endsWith(".js") && existsSync(mapFile))
                maps.set(`${origin}/${file}`, {
                    map: new SourceMap(JSON.parse(readFileSync(mapFile, "utf8"))),
                    base: dirname(mapFile),
                });
        }
        const siteOf = (frame: CallFrame) => {
            const built = maps.get(frame.url);
            return built && subjectSite(frame, built.map, built.base, frame.url);
        };
        const isFrameLoop = (frame: CallFrame) => {
            const built = maps.get(frame.url);
            return (
                frame.functionName === FRAME_LOOP.name &&
                built !== undefined &&
                originalPosition(frame, built.map, built.base)?.source === app
            );
        };
        const runSite = (frame: CallFrame) => (isFrameLoop(frame) ? siteOf(frame) : undefined);

        // The declaration is made true before the browser exists: the page opens on the monitor the seat
        // names, so every span below is spent there, at that monitor's refresh rate, rather than on
        // whichever monitor happened to hold focus.
        const placement = await bounded("the display placement", openOnDisplay(declared));

        const { chromium } = await import("playwright");
        // V8 15.9 removed allocation-site pretenuring and its flag, which Node's V8 still needs.
        const timing = TIER_FLAGS.filter((flag) => flag !== "--no-allocation-site-pretenuring");
        // Natives syntax lets the WebGPU boundary keep its frame; it changes nothing V8 optimizes. It goes last:
        // V8 drops every flag after one it does not know, and without this one the boundary is not installed.
        const tiers = `--js-flags=${[...timing, "--allow-natives-syntax"].join(" ")}`;
        // The browser tier's Linux flags select SwiftShader GL, under which Chromium reports WebGPU as
        // software only (gpu/config/gpu_util.cc, GetWebGPUFeatureStatus), so this seat would see only the
        // fallback adapter. On Linux it takes Chrome's documented WebGPU flags: unsafe WebGPU and Vulkan.
        const gpuArgs =
            process.platform === "linux"
                ? ["--enable-unsafe-webgpu", "--enable-features=Vulkan"]
                : BROWSER_CONFIG.use.launchOptions.args;
        browser = await chromium.launch({
            headless: false,
            channel: plan.channel,
            args: [...gpuArgs, ...placement.args, tiers],
            timeout: remaining(),
        });
        const page = await bounded(
            "newPage",
            browser.newPage({
                viewport: { width: CAPTURE_CONTRACT.width, height: CAPTURE_CONTRACT.height },
                deviceScaleFactor: CAPTURE_CONTRACT.deviceScale,
            }),
        );
        page.setDefaultTimeout(remaining());
        const errors: string[] = [];
        page.on("pageerror", (error) => errors.push(error.message));
        // The harness's frame count and its per-frame sentinel: its own rAF callback, outside the run frame,
        // never wrapping the engine's.
        await page.addInitScript({ content: FRAME_TICK_SCRIPT });
        await page.addInitScript({ content: BROWSER_BOUNDARY_SCRIPT });
        const cdp = await bounded("newCDPSession", page.context().newCDPSession(page));
        await bounded("goto", page.goto(`${origin}/`, { waitUntil: "load", timeout: remaining() }));
        const boundaryMethods = await bounded(
            "the browser boundary",
            page.evaluate(
                () => (window as unknown as { __shallotBoundaryMethods?: number }).__shallotBoundaryMethods,
            ),
        );
        if (!boundaryMethods)
            throw new Error("the browser boundary was not installed: no GPU* method has a harness frame");
        const facts = await bounded("adapterFacts", adapterFacts(page));
        const seat = resolveSeat("display", {
            display: { source: declared, browser: { launch: plan, adapter: facts } },
        });
        if (!seat.ok) throw new Error(seat.reason);
        // A placement rule is a request; this is the evidence that the page took it.
        const pinned = await bounded("the display placement", confirmOnDisplay(placement));

        const frameCount = () =>
            bounded(
                "the frame count",
                page.evaluate(() => (window as unknown as FrameCount).__shallotFrames),
            );
        const advance = async (count: number) => {
            const now = await frameCount();
            await bounded(
                `${count} frames`,
                page.waitForFunction(
                    (target) => (window as unknown as FrameCount).__shallotFrames >= target,
                    now + count,
                    { polling: ADVANCE_POLL_MS, timeout: remaining() },
                ),
            );
        };

        // The page is ready once a CPU profile of its frames holds the frame loop, whose position is also
        // where the control's breakpoint goes.
        const findFrameLoop = async (): Promise<CallFrame> => {
            for (;;) {
                await bounded("Profiler.start", cdp.send("Profiler.start"));
                await advance(30);
                const { profile } = await bounded("Profiler.stop", cdp.send("Profiler.stop"));
                const found = profile.nodes.find((node) => isFrameLoop(node.callFrame))?.callFrame;
                if (found !== undefined) return found;
            }
        };
        await bounded("Profiler.enable", cdp.send("Profiler.enable"));
        const loop = await findFrameLoop();
        await bounded("Profiler.disable", cdp.send("Profiler.disable"));
        const loopSite = siteOf(loop);
        if (loopSite === undefined) throw new Error("the frame loop has no site");

        // One call site per operation, so the premise probe below times exactly the calls the row repeats.
        const collect = () => bounded("collectGarbage", cdp.send("HeapProfiler.collectGarbage"));
        const startSampling = () =>
            bounded(
                "startSampling",
                cdp.send("HeapProfiler.startSampling", {
                    samplingInterval: 1,
                    includeObjectsCollectedByMajorGC: true,
                    includeObjectsCollectedByMinorGC: true,
                }),
            );
        const stopSampling = () => bounded("stopSampling", cdp.send("HeapProfiler.stopSampling"));
        const debuggerEnable = () => bounded("Debugger.enable", cdp.send("Debugger.enable"));
        const debuggerDisable = () => bounded("Debugger.disable", cdp.send("Debugger.disable"));
        const setLoopBreakpoint = () =>
            bounded(
                "setBreakpointByUrl",
                cdp.send("Debugger.setBreakpointByUrl", {
                    url: loop.url,
                    lineNumber: loop.lineNumber,
                    columnNumber: loop.columnNumber,
                    condition: CONTROL_CONDITION,
                }),
            );
        const removeLoopBreakpoint = (breakpointId: string) =>
            bounded("removeBreakpoint", cdp.send("Debugger.removeBreakpoint", { breakpointId }));
        // A window is bracketed, not measured. The counter is read before the profiler starts and after
        // it stops, and `advance` only returns once the page has stepped the frames asked for while the
        // profiler was running, so the page's own counter brackets the sampled span.
        const sample = async (count: number) => {
            await collect();
            const before = await frameCount();
            await startSampling();
            await advance(count);
            const { profile } = await stopSampling();
            const after = await frameCount();
            return {
                ...admitBrowser(attribute(profile, runSite, siteOf)),
                frames: count,
                framesAtMost: after - before,
            };
        };
        // the survivor window: sampling without the collected-object classes, then a full collection
        // before the profile is read, so what remains is what the window allocated and still holds.
        const sampleSurvivors = async (count: number) => {
            await collect();
            await bounded(
                "startSampling for survivors",
                cdp.send("HeapProfiler.startSampling", { samplingInterval: 1 }),
            );
            await advance(count);
            await collect();
            const { profile } = await stopSampling();
            return admitBrowser(attribute(profile, runSite, siteOf));
        };
        const trace = async <T>(work: () => Promise<T>): Promise<[T, TraceEvent[]]> => {
            const events: TraceEvent[] = [];
            const onTrace = (batch: { value: unknown[] }) => {
                events.push(...(batch.value as TraceEvent[]));
            };
            cdp.on("Tracing.dataCollected", onTrace);
            const complete = new Promise<void>((resolve) =>
                cdp.once("Tracing.tracingComplete", () => resolve()),
            );
            await bounded(
                "Tracing.start",
                cdp.send("Tracing.start", {
                    traceConfig: {
                        recordMode: "recordContinuously",
                        includedCategories: TRACE_CATEGORIES,
                    },
                }),
            );
            const value = await work();
            await bounded("Tracing.end", cdp.send("Tracing.end"));
            await bounded("the trace", complete);
            cdp.off("Tracing.dataCollected", onTrace);
            return [value, events];
        };
        // V8 first optimizes some per-tick and rarely taken code long after any warm that fits the budget, so
        // a window it installs code in is taken again. Steady allocation is in every window, so none escapes.
        const withoutTiering = async <T>(work: () => Promise<T>): Promise<[T, TraceEvent[]]> => {
            for (let attempt = 0; attempt < WINDOW_ATTEMPTS; attempt++) {
                const [value, events] = await trace(work);
                if (!events.some((event) => TIER_EVENTS.includes(event.name))) return [value, events];
            }
            throw new Error(
                `V8 installed code in each of ${WINDOW_ATTEMPTS} windows in a row, so none reads what the page allocates`,
            );
        };
        const timed = async <T>(work: () => Promise<T>): Promise<[T, number]> => {
            const at = performance.now();
            const value = await work();
            return [value, performance.now() - at];
        };

        // The premise probe's breakpoint discards the frame loop's optimized code, so it runs halfway through the
        // warm, and the rest of the warm re-optimizes the loop before any sampled window.
        const firstWarm = Math.floor(warm / 2);
        const restWarm = warm - firstWarm;
        await advance(firstWarm);
        // This row's premise, read halfway through the warm: the page builds its world over its first frames, and a
        // one-byte sampling interval costs most where the page allocates most, so a rate read over loading
        // frames refuses a host that steady play fits. It is still the last point at which a slow host is a
        // missing premise rather than a hung page. A rate read on an idle page licenses a frame budget the
        // sampled, broken-at page cannot supply, so each rate is read under the condition its frames are spent
        // under, and each is the lower of two spans: the same discipline the row applies to its own windows.
        // The warm is never shrunk to fit, because its length is what makes three agreeing windows a
        // steadiness claim.
        const spanRate = async () => {
            const before = await frameCount();
            const spanStart = performance.now();
            await Bun.sleep(RATE_SPAN_MS);
            return (((await frameCount()) - before) * 1000) / (performance.now() - spanStart);
        };
        const slowerOfTwoSpans = async () => Math.min(await spanRate(), await spanRate());

        await bounded("HeapProfiler.enable", cdp.send("HeapProfiler.enable"));
        const [, collectMs] = await timed(collect);
        const [, startMs] = await timed(startSampling);
        const sampledRate = await slowerOfTwoSpans();
        const [, stopMs] = await timed(stopSampling);
        const [, enableMs] = await timed(debuggerEnable);
        const [probed, setMs] = await timed(setLoopBreakpoint);
        const controlRate = await slowerOfTwoSpans();
        const [, removeMs] = await timed(() => removeLoopBreakpoint(probed.breakpointId));
        const [, disableMs] = await timed(debuggerDisable);

        // The time the row still spends on calls that step no frame, measured rather than guessed: the probe
        // above ran one whole sampling cycle and one whole debugger cycle and timed each call in them. What
        // remains is four sampling cycles — the three windows and the control — one more debugger cycle, and
        // seven frame waits, each of which may overshoot the target by one poll. `HeapProfiler.enable` is not
        // in it: the probe paid it once, for the row. Nor is a window taken again: one that runs past the
        // deadline fails by name. The rest of the warm runs unsampled, and is budgeted at the sampled rate.
        const reserve =
            5 * (collectMs + startMs + stopMs) +
            collectMs +
            enableMs +
            setMs +
            removeMs +
            disableMs +
            8 * ADVANCE_POLL_MS;
        const budget = restWarm + warm + 3 * frames + CONTROL_FRAMES;
        const frameMs = (count: number, rate: number) => (count * 1000) / rate;
        const needed =
            frameMs(restWarm + warm + 3 * frames, sampledRate) +
            frameMs(CONTROL_FRAMES, controlRate) +
            reserve;
        const left = remaining();
        const required = (budget * 1000) / Math.max(1, left - reserve);
        if (needed > left)
            throw new Error(
                `the page presents at ${sampledRate.toFixed(1)} Hz under the heap sampler and ${controlRate.toFixed(1)} Hz under the control breakpoint, so this row's ${budget} frames still to come (the warm's remaining ${restWarm}, the second warm's ${warm - frames}, three ${frames}-frame windows, a ${frames}-frame survivor window and a ${CONTROL_FRAMES}-frame control) need ${needed.toFixed(0)} ms, including ${reserve.toFixed(0)} ms of calls that step no frame, against the ${left.toFixed(0)} ms left before the deadline; an even ${required.toFixed(1)} Hz would be required`,
            );
        // The remaining frame sample runs against the same wall-clock deadline and fails if it overruns.
        await advance(restWarm);

        // the GC and frame-pacing evidence spans the three steady windows and the warm between them
        const [atWarm, warmEvents] = await withoutTiering(() => sample(frames));
        const [, betweenEvents] = await trace(() => advance(warm - frames));
        const [atDoubleWarm, doubleWarmEvents] = await withoutTiering(() => sample(frames));
        const [repeat, repeatEvents] = await withoutTiering(() => sample(frames));
        const play = readTrace([warmEvents, betweenEvents, doubleWarmEvents, repeatEvents]);
        // The person uses this desktop while the row runs. A window dragged away, or a workspace switched on
        // the declared monitor, means the windows just measured were not all presented there, so the test
        // fails rather than recording a seat it only partly held.
        await pinned.stillThere("after the three steady windows");
        const [survivors] = await withoutTiering(() => sampleSurvivors(frames));

        await debuggerEnable();
        const { breakpointId } = await setLoopBreakpoint();
        // The breakpoint's condition runs in the debugger on every frame, which slows the page; 60 frames prove
        // the rule sees bytes under the frame loop as well as a full window would.
        const control = await sample(CONTROL_FRAMES);
        await removeLoopBreakpoint(breakpointId);
        await debuggerDisable();

        if (errors.length > 0)
            throw new Error(`the page threw:\n${errors.slice(0, 20).join("\n")}`);
        return {
            runtime: `chromium ${browser.version()} headed ${tiers} at ${sampledRate.toFixed(1)} Hz sampled, ${controlRate.toFixed(1)} Hz under the control breakpoint`,
            adapter: classifyAdapter(facts).identity,
            display: {
                declared: pinned.monitor.name,
                refreshRate: pinned.monitor.refreshRate,
                presented: play.period > 0 ? 1000 / play.period : 0,
            },
            loopSite,
            survivors: survivors.sites,
            survivorsBrowser: survivors.browser,
            trace: play,
            warm,
            frames,
            windows: [
                { label: `after warm ${warm}`, ...atWarm },
                { label: `after warm ${2 * warm}`, ...atDoubleWarm },
                { label: "A/A repeat", ...repeat },
            ],
            control: control.sites,
            controlSpan: { label: "control", ...control },
        };
    } finally {
        await browser?.close();
        await preview?.close();
        removeTestDirectory(outDir);
    }
}

/** Per-window totals, then the heaviest window's sites as a table, for a failure message. */
