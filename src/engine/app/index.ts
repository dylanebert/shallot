/// <reference types="@webgpu/types" />

import { HANDOFF_MARK, UI_MOUNT_MEASURE, userTimingMark, userTimingSpan } from "../diagnostics";
import { type Component, type System, World } from "../ecs";
import {
    type AdapterVerdict,
    deviceFailure,
    deviceLost,
    type GpuRequirements,
    now,
    observeDevice,
    observedDeviceError,
    PLUGIN_HOOK_MEASURE_PREFIX,
    precompileAll,
    Runtime,
    reportStartup,
    requestFrame,
    requestGPU,
    validateGpu,
    withPipelineOwner,
} from "../runtime";
import { resolvePlugins } from "./compose";
import { frameDelta } from "./frame-delta";

export * from "./compose";

/**
 * bundle of components, systems, and lifecycle hooks: the unit of behavior a project enables.
 * Create pipelines in `initialize` or `warm` and register them with `precompile` so they compile under
 * the loading screen. Synchronous pipeline creation through `world.gpu.device` after the drain warns in every build,
 * naming the pipeline and its owner. Callers using a raw or externally retained device own their preparation.
 */
export interface Plugin {
    /** unique name */
    readonly name: string;
    /** True (default) claims identical gameplay state for the same state and tick inputs.
     * Only built-ins guarantee cross-runtime replay within one engine version; games need not.
     * Fixed consumers of GPU readback declare false. Byte access is not guarded. */
    readonly deterministic?: boolean;
    /** Binds a snapshot/restore pair to each world during plugin registration, before initialize.
     * A plugin recovers state it owns that any fixed system reads, including read-only authoring
     * resources. Fixed plugins must declare a participant or `"stateless"` when components or
     * per-call reconstruction hold it all; registration refusal is not a completeness proof. Images are independent
     * and reusable; restore sees recovered ECS identity, fields and fixedTick.
     * Host handles and presentation are outside capture; live device reads are not replay inputs. */
    readonly recovery?: ((world: World) => import("../ecs").Recovery) | "stateless";
    /** systems this plugin adds to the scheduler */
    readonly systems?: readonly System[];
    /** components registered under exact stable keys, with their defaults and requirements */
    readonly components?: readonly Component[];
    /** other plugins that must load first; every dependency must be present in the composition */
    readonly dependencies?: readonly Plugin[];
    /** Required and preferred features and required limits for this plugin's GPU use. Presence, including `{}`, declares a device need; an unmet requirement refuses before initialization with this plugin and the cause named. */
    readonly gpu?: GpuRequirements;
    /** @internal Observes the World-owned GPU context at acquisition, before plugin initialization. */
    readonly prepareGpu?: (world: World, gpu: import("../runtime").WorldGpu) => void;
    /** Initial setup, run before warm-up. Nothing paints while this hook runs synchronously, until it awaits. Split long setup into awaited slices and report each through `onProgress`. */
    readonly initialize?: (
        world: World,
        onProgress?: (progress: number) => void,
    ) => void | Promise<void>;
    /**
     * GPU setup and derived spawns after initialization. Nothing paints while this hook runs synchronously, until it awaits. Split long setup into awaited slices and report each through `onProgress`.
     * Tie external effects to the World via `world.onDispose` / `world.signal`
     * so they unwind at disposal; entity storage is already World-owned.
     */
    readonly warm?: (world: World, onProgress?: (progress: number) => void) => void | Promise<void>;
    /**
     * Teardown in reverse dependency order on `App.dispose`, and for started initializers on build failure.
     * Direct `world.dispose()` does not call this hook. Register per-build external cleanup with
     * `world.onDispose` / `world.signal` so direct World disposal also releases it.
     */
    readonly dispose?: (world: World) => void;
}

/**
 * a startup/error screen driven by the build's progress. the engine calls `show` before loading,
 * `update` across every lifecycle step, `complete` once progress reaches `1`, and `error` instead
 * if the build throws. see the built-in `shallotDark` family in `standard`.
 */
export interface Loading {
    /** display the screen; return a cleanup called once the build finishes, or nothing to leave it up */
    show(): (() => void) | void;
    /** report build progress, `0`–`1` across initialize and warm */
    update(progress: number): void;
    /**
     * progress reached `1`; return a promise to hold the screen (an outro, a minimum dwell) until
     * it resolves. the engine awaits it, then one frame, then the cleanup. omit to dismiss at once
     */
    complete?(): Promise<void> | void;
    /** show a non-blocking adapter notice while the app continues on a fallback or unidentified adapter */
    notice?(verdict: AdapterVerdict): void;
    /** render the thrown value; `runApp` reports every non-destroyed device loss here. */
    error?(error: unknown): void;
}

/**
 * the {@link createApp} / {@link runApp} configuration: plugins and startup behavior.
 */
export interface AppConfig {
    /** plugins to load, unioned with the built-in defaults unless `defaults` is `false` */
    plugins: Plugin[];
    /** startup screen; defaults to the one set by `setDefaultLoading` */
    loading?: Loading;
    /** `false` skips the built-in default plugins entirely */
    defaults?: boolean;
    /** specific default plugins to drop while keeping the rest */
    exclude?: Plugin[];
    /** hook run after registration, before any plugin `initialize` */
    setup?: (world: World) => void;
    /** mount app UI into the canvas-bounded overlay; return a cleanup. see `mountOverlay` */
    ui?: (container: HTMLElement, world: World) => () => void;
    /** externally acquired GPU device, checked against enabled declarations; if omitted, the engine acquires one for declared GPU needs */
    device?: GPUDevice;
    /** adapter that supplied an externally-acquired {@link device}; omitted devices are stamped unidentified */
    adapter?: GPUAdapter;
    /**
     * render device-pixel ratio for canvas views; fixed at app construction. `"auto"` (default)
     * clamps `devicePixelRatio` to `[1, 2]`. A number forces a fixed ratio (`1` = CSS resolution /
     * cheapest; `2` = twice CSS resolution; below 1 = pixel-art downscale with nearest-neighbor
     * upscaling). Canvas display size and DPR are sampled each frame; `"auto"` follows DPR changes,
     * including after moving between monitors, while a numeric ratio stays fixed.
     */
    pixelRatio?: number | "auto";
}

/** result of {@link createApp} / {@link runApp}. owns the plugin teardown order. */
export interface App {
    readonly world: World;
    dispose(): void;
}

/** Settle every started warm; validate and precompile only when a device is present. @internal */
export async function warmPlugins(
    device: GPUDevice | undefined,
    world: World,
    plugins: readonly Plugin[],
    onProgress?: (progress: number) => void,
): Promise<void> {
    const warm = async (): Promise<void> => {
        const perPlugin = new Array(plugins.length).fill(0);
        const report = () => onProgress?.(perPlugin.reduce((a, b) => a + b, 0));
        const results = await Promise.allSettled(
            plugins.map(async (plugin, i) => {
                try {
                    await withPipelineOwner(device, plugin.name, () =>
                        withPluginHookTiming(plugin, "warm", () =>
                            plugin.warm!(world, (p) => {
                                perPlugin[i] = Math.max(perPlugin[i], p);
                                report();
                            }),
                        ),
                    );
                } catch (error) {
                    throw pluginHookError(plugin, "warm", error);
                } finally {
                    perPlugin[i] = 1;
                    report();
                }
            }),
        );
        const rejected = results.filter(
            (result): result is PromiseRejectedResult => result.status === "rejected",
        );
        if (rejected.length > 0) {
            const reasons = rejected.map((r) => r.reason);
            throw new AggregateError(
                reasons,
                reasons.map((r) => (r instanceof Error ? r.message : String(r))).join(", "),
            );
        }

        if (device) {
            // typegpu creates pipelines synchronously and Dawn defers that compile to the first dispatch,
            // so every registered pipeline is forced here — under the loading screen, not on frame one.
            await precompileAll(world);
        }
    };

    if (device) await validateGpu(device, "pipeline warm", warm);
    else await warm();
}

function pluginHookError(plugin: Plugin, hook: "initialize" | "warm", error: unknown): Error {
    const detail = error instanceof Error ? error.message : String(error);
    return new Error(`Plugin "${plugin.name}" ${hook} threw: ${detail}`);
}

async function withPluginHookTiming<T>(
    plugin: Plugin,
    hook: "initialize" | "warm",
    run: () => T | Promise<T>,
): Promise<T> {
    const name = `${PLUGIN_HOOK_MEASURE_PREFIX}${plugin.name}:${hook}`;
    try {
        if (typeof performance?.mark === "function") performance.mark(name);
    } catch {
        // User Timing is optional and must never change a build's result.
    }
    try {
        return await run();
    } finally {
        try {
            if (typeof performance?.measure === "function") performance.measure(name, name);
        } catch {
            // User Timing is optional and must never change a build's result.
        }
    }
}

// Chrome's rAF throttle can engage too late to bound queued GPU work.
// A web callback cannot block like a native frame-latency cap, so the loop skips at this limit.
const MAX_FRAMES_IN_FLIGHT = 6;

export const ClearChangeMarksSystem: System = {
    group: "draw",
    first: true,
    name: "clear-component-changes",
    update(world) {
        world.uploadTables();
        world.clearChangesIfNeeded();
    },
};

let _defaultPlugins: readonly Plugin[] = [];
let _defaultLoading: (() => Loading) | null = null;

/**
 * set the global default plugin set every {@link createApp} unions in (unless `defaults: false`). `standard`
 * calls this at import with `DEFAULT_PLUGINS`; override it to define your own zero-config baseline.
 */
export function setDefaultPlugins(plugins: readonly Plugin[]): void {
    _defaultPlugins = plugins;
}

/**
 * set the global default {@link Loading} screen every {@link createApp} uses when `config.loading` is omitted.
 * `standard` calls this at import with its `shallotDark` screen.
 */
export function setDefaultLoading(factory: () => Loading): void {
    _defaultLoading = factory;
}

let buildTail: Promise<void> = Promise.resolve();

/**
 * build the app: collect plugins, acquire a GPU device only for declared needs or a supplied device,
 * register, run `initialize` and `warm`, returning a live {@link World} without starting a frame loop.
 * Build setup is serialized, and
 * completed Apps may coexist with separate World-owned storage and GPU resources. Plugin resources retained
 * in module globals are not isolated by this guarantee. Drive `world.step(dt)` yourself, or use {@link runApp}
 * for the managed loop.
 */
export function createApp(config: AppConfig): Promise<App> {
    return queueBuild(config);
}

function queueBuild(config: AppConfig, beforeHandoff?: (world: World) => void): Promise<App> {
    const pending = buildTail.then(() => buildNow(config, beforeHandoff));
    buildTail = pending.then(
        () => undefined,
        () => undefined,
    );
    return pending;
}

async function buildNow(config: AppConfig, beforeHandoff?: (world: World) => void): Promise<App> {
    let world!: World;
    let loading: Loading | undefined;
    let cleanup: (() => void) | undefined;
    const initialized: Plugin[] = [];

    try {
        const useDefaults = config.defaults !== false;
        const excluded = new Set(config.exclude ?? []);
        const pluginSet = new Set<Plugin>();
        if (useDefaults) {
            for (const plugin of _defaultPlugins) if (!excluded.has(plugin)) pluginSet.add(plugin);
        }
        for (const plugin of config.plugins) pluginSet.add(plugin);

        // Expand dependencies here so public selections are complete while resolvePlugins stays strict.
        const requested = [...pluginSet];
        for (let i = 0; i < requested.length; i++) {
            for (const dependency of requested[i].dependencies ?? []) {
                if (!pluginSet.has(dependency)) {
                    pluginSet.add(dependency);
                    requested.push(dependency);
                }
            }
        }

        const composition = resolvePlugins([...pluginSet]);
        if (composition.missing.length > 0) {
            const edges = composition.missing.map(
                ({ plugin, dependency }) => `${plugin.name} requires ${dependency.name}`,
            );
            throw new Error(`Missing plugin dependencies:\n${edges.join("\n")}`);
        }

        const sorted = composition.plugins;
        world = new World({ pixelRatio: config.pixelRatio });
        loading = config.loading ?? _defaultLoading?.();
        cleanup = loading?.show() ?? undefined;

        const requirements = sorted.flatMap((plugin) =>
            plugin.gpu ? [{ plugin: plugin.name, ...plugin.gpu }] : [],
        );
        if (config.device !== undefined || requirements.length > 0) {
            const compute = await requestGPU(config.device, requirements, config.adapter, {
                own: world.own.bind(world),
                resource: world.resource.bind(world),
                get currentSystem() {
                    return world.currentSystem;
                },
                prepare: (gpu) => {
                    for (const plugin of sorted) plugin.prepareGpu?.(world, gpu);
                },
            });
            world.attachGpu(compute);
            if (world.gpu.adapter.class !== "real") loading?.notice?.(world.gpu.adapter);
        }

        for (const plugin of sorted) {
            if (
                plugin.recovery !== undefined ||
                plugin.systems?.some(
                    (system) => system.group === "fixed" || system.group === "postFixed",
                )
            )
                world.registerRecovery(
                    plugin.name,
                    typeof plugin.recovery === "function"
                        ? plugin.recovery(world)
                        : plugin.recovery,
                );
            for (const entry of plugin.components ?? []) {
                world.registry.register(entry, plugin.name);
                world.storage(entry);
            }
            for (const system of plugin.systems ?? []) {
                world.addSystem(system, plugin.name);
            }
        }

        world.addSystem(ClearChangeMarksSystem, "Engine");

        for (const { component } of world.registry.entries()) {
            world.storage(component);
        }

        const warmable = sorted.filter((p) => p.warm);
        const total = sorted.length + warmable.length;

        config.setup?.(world);

        for (let i = 0; i < sorted.length; i++) {
            const currentLoading = loading;
            const onProgress = currentLoading
                ? (progress: number) => currentLoading.update((i + progress) / total)
                : undefined;
            initialized.push(sorted[i]);
            try {
                await withPipelineOwner(world.gpuIfAvailable?.device, sorted[i].name, () =>
                    sorted[i].initialize
                        ? withPluginHookTiming(sorted[i], "initialize", () =>
                              sorted[i].initialize!(world, onProgress),
                          )
                        : undefined,
                );
            } catch (error) {
                throw pluginHookError(sorted[i], "initialize", error);
            }
            loading?.update((i + 1) / total);
        }

        const warmBase = sorted.length;
        await warmPlugins(world.gpuIfAvailable?.device, world, warmable, (progress) => {
            loading?.update((warmBase + progress) / total);
        });

        beforeHandoff?.(world);
        loading?.update(1);
        await loading?.complete?.();
        if (cleanup) {
            await new Promise<void>((r) => requestFrame(() => r()));
            cleanup();
            cleanup = undefined;
        }
        userTimingMark(HANDOFF_MARK);

        let disposed = false;
        return {
            world,
            dispose() {
                if (disposed) return;
                disposed = true;
                for (let i = sorted.length - 1; i >= 0; i--) {
                    try {
                        sorted[i].dispose?.(world);
                    } catch (err) {
                        console.error(`Plugin "${sorted[i].name}" threw during dispose:`, err);
                    }
                }
                try {
                    world.dispose();
                } catch (err) {
                    console.error("World dispose threw:", err);
                }
            },
        };
    } catch (cause) {
        // A lost device fails whatever the build was awaiting; its observer names the loss.
        const device = world?.gpuIfAvailable?.device;
        const e =
            device && deviceLost(device) && deviceFailure(device)
                ? await observedDeviceError(device)
                : cause;
        // Report cleanup failures without masking the build error or skipping remaining cleanup.
        for (let i = initialized.length - 1; i >= 0; i--) {
            try {
                initialized[i].dispose?.(world);
            } catch (err) {
                console.error(`Plugin "${initialized[i].name}" threw during cleanup:`, err);
            }
        }
        try {
            world?.dispose();
        } catch (err) {
            console.error("World dispose threw during cleanup:", err);
        }
        try {
            if (loading?.error) loading.error(e);
            else cleanup?.();
        } catch (err) {
            console.error("Loading cleanup threw during build failure:", err);
        }
        throw e;
    }
}

/** Overlay roots and their owning canvases for one World. Host adapters use this ownership to
 * route UI engagement to the same canvas; it does not forward pointer input to the canvas. */
export const OverlayCanvases: import("../ecs").Resource<Map<HTMLElement, HTMLElement>> = {
    create: () => new Map(),
};

/**
 * Mount an overlay filling the canvas's parent, or document.body when there is no parent.
 * The parent must be connected before mounting.
 * Its contents keep CSS pixels, scaled only by device pixel ratio, as browser UI and Bevy's
 * default `UiScale` of 1 do.
 * Layout and paint containment bounds absolute and fixed descendants to the overlay.
 * Pointer events pass through; UI panels must re-enable them.
 * With `world`, registers canvas ownership for host input; disposal removes that registration,
 * removes the overlay and restores the parent's prior inline `position`.
 * Without it, the caller removes the overlay; the parent's `position` is not restored.
 */
export function mountOverlay(canvas: HTMLElement | null, world?: World): HTMLDivElement {
    const parent = canvas?.parentElement ?? document.body;
    const prior = parent.style.position;
    parent.style.position = "relative";
    const overlay = document.createElement("div");
    overlay.style.cssText =
        "position:absolute;inset:0;pointer-events:none;z-index:1;contain:layout paint;overflow:hidden";
    parent.appendChild(overlay);
    const ownership = world?.resource(OverlayCanvases);
    if (canvas) ownership?.set(overlay, canvas);
    world?.onDispose(() => {
        ownership?.delete(overlay);
        overlay.remove();
        parent.style.position = prior;
    });
    return overlay;
}

/**
 * build the app and start its frame loop, clocked by `requestAnimationFrame` on web and by timers when
 * headless, mounting `config.ui` (web only). the loop drives `world.step(dt)` each frame, GPU-fence
 * backpressured so it never runs far ahead of the GPU.
 * system setup/update errors are logged and the system pauses until the page reloads or it is removed and
 * added again, which reruns its setup; the frame finishes. A GPU failure stops the loop and
 * reaches the loading screen with its settled class, without recovery.
 */
export async function runApp(config: AppConfig): Promise<App> {
    const loading = config.loading ?? _defaultLoading?.();
    const app = await queueBuild({ ...config, loading }, (world) => {
        // World-owned UI cleanup also covers direct world.dispose(), after plugin hooks on App.dispose.
        if (config.ui && Runtime === "web") {
            const ui = config.ui;
            const uiCleanup = userTimingSpan(UI_MOUNT_MEASURE, () =>
                ui(mountOverlay(document.querySelector("canvas"), world), world),
            );
            if (uiCleanup) world.onDispose(uiCleanup);
        }
    });
    try {
        const world = app.world;
        world.logAndPauseSystemErrors();
        const gpu = world.gpuIfAvailable;
        const device = gpu?.device;
        const pending = gpu?.pending;
        const sync = gpu?.sync;
        let disposed = false;
        let startupReported = false;
        const failure = device && observeDevice(device);
        void failure?.error.then((error) => {
            if (!disposed) loading?.error?.(error);
        });
        // Direct world.dispose() must stop the loop too.
        world.onDispose(() => {
            disposed = true;
        });
        // seeded by the first frame's own timestamp (`frameDelta` steps 0 there), never by `now()` here: a
        // rAF timestamp is the frame's vsync-aligned start and can precede a wall-clock seed
        let lastTime = -1;
        // Firefox cancels a page's running script when the person navigates away, without unwinding
        // `finally`, and keeps running its frames until the next document commits; a nested event loop
        // re-enters a step the same way. A frame skips while the world is still mid-step.
        let stepping = false;
        let pendingFenceWaitMs = 0;
        // the issue time of each fence still in flight, oldest at `fenceHead`: the queue settles fences in
        // submission order, and the in-flight backstop below keeps at most MAX_FRAMES_IN_FLIGHT of them
        const fenceIssued = new Float64Array(MAX_FRAMES_IN_FLIGHT);
        let fenceHead = 0;
        let fenceTail = 0;
        const fenceSettled = (): void => {
            pendingFenceWaitMs = now() - fenceIssued[fenceHead];
            fenceHead = (fenceHead + 1) % MAX_FRAMES_IN_FLIGHT;
        };
        // A rejected fence has no timing sample. The loss observer stops the loop and reports non-destroyed losses.
        const fenceRejected = (): void => {
            fenceHead = (fenceHead + 1) % MAX_FRAMES_IN_FLIGHT;
        };

        // A method rather than a function declaration: minification keeps property names, so a production
        // build's profile still names the frame loop.
        const loop = {
            frame(timestamp?: number): void {
                if (
                    disposed ||
                    failure?.stopped ||
                    (device !== undefined && deviceLost(device)) ||
                    world.gpuIfAvailable?.sync !== sync
                )
                    return;
                // Register the next callback before GPU work, while the browser's paint deadline is open.
                requestFrame(loop.frame);
                if (stepping) return;
                // rAF timestamps exclude callback-delay jitter from simulation and fixed-step interpolation.
                // The headless setTimeout path supplies no timestamp.
                const t = timestamp ?? now();
                if ((pending?.() ?? 0) >= MAX_FRAMES_IN_FLIGHT) return;
                const dt = frameDelta(t, lastTime);
                lastTime = t;
                world.fenceWaitSink?.(pendingFenceWaitMs);
                pendingFenceWaitMs = 0;
                stepping = true;
                try {
                    world.step(dt);
                } finally {
                    stepping = false;
                }
                if (!startupReported && dt > 0) {
                    startupReported = true;
                    reportStartup({ kind: "app", adapter: gpu ? { ...gpu.adapter } : undefined });
                }
                // Fence timing has a reader only when requested; time the World's submission fence, not a second one.
                const fence = world.frameFence;
                if (fence && world.fenceWaitSink) {
                    fenceIssued[fenceTail] = now();
                    fenceTail = (fenceTail + 1) % MAX_FRAMES_IN_FLIGHT;
                    fence.then(fenceSettled, fenceRejected);
                }
            },
        };

        requestFrame(loop.frame);

        return {
            world,
            dispose() {
                disposed = true;
                app.dispose();
            },
        };
    } catch (error) {
        try {
            app.dispose();
        } catch (disposeError) {
            console.error("run setup cleanup threw:", disposeError);
        }
        throw error;
    }
}
