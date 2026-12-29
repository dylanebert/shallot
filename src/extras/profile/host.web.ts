import { mountOverlay } from "../../dom/overlay";
import { DiagnosticsStore, type World } from "../../engine";
import { cpuTotal } from "./cpu";
import { formatBytes, msFmt } from "./format";
import {
    collectStats,
    diagnosticEntries,
    type Overlay,
    profileUi,
    type ViewportData,
} from "./index";
import { NetworkRows } from "./network";
import { reorderRows } from "./reorder";

const BG = "rgba(20,18,16,0.88)";
const FG = "#cdc5bc";
const FG_BRIGHT = "#f0e6d6";
const DIM = "#706860";
const ACCENT = "#d49560";
const WARN = "#e05050";
const BORDER = "rgba(255,255,255,0.06)";
const INDIRECT_FLOOR_US = 1;
const VALUE_WIDTH = "72px";
const ROW_HEIGHT = "15px";

function el(tag: string, styles?: Partial<CSSStyleDeclaration>): HTMLElement {
    const e = document.createElement(tag);
    if (styles) Object.assign(e.style, styles);
    return e;
}

function makeRow(
    parent: HTMLElement,
    labelColor = DIM,
    valueColor = FG,
): { label: HTMLElement; value: HTMLElement; row: HTMLElement } {
    const r = el("div", {
        display: "flex",
        alignItems: "baseline",
        height: ROW_HEIGHT,
        lineHeight: ROW_HEIGHT,
    });
    const label = el("span", {
        color: labelColor,
        flex: "1",
        overflow: "hidden",
        textOverflow: "ellipsis",
        whiteSpace: "nowrap",
        minWidth: "0",
    });
    const value = el("span", {
        color: valueColor,
        width: VALUE_WIDTH,
        flexShrink: "0",
        textAlign: "right",
        fontVariantNumeric: "tabular-nums",
        whiteSpace: "nowrap",
    });
    r.append(label, value);
    parent.append(r);
    return { label, value, row: r };
}

interface RowPool {
    container: HTMLElement;
    rows: { label: HTMLElement; value: HTMLElement; row: HTMLElement }[];
    order: string[];
    values: Map<string, number>;
}

function createRowPool(parent: HTMLElement, initial: number): RowPool {
    const container = el("div");
    parent.append(container);
    const rows: RowPool["rows"] = [];
    for (let i = 0; i < initial; i++) {
        const r = makeRow(container, DIM, ACCENT);
        r.row.style.display = "none";
        rows.push(r);
    }
    return {
        container,
        rows,
        order: [],
        values: new Map(),
    };
}

function tickPool(pool: RowPool, entries: Iterable<[string, number]>): void {
    pool.values.clear();
    for (const [name, value] of entries) pool.values.set(name, value);
}

function flushPool(
    pool: RowPool,
    fmt: (v: number) => string,
    cpu = false,
): { rows: [string, string][]; total: number } {
    let total = cpu ? cpuTotal(pool.values) : 0;
    const live: [string, string, number][] = [];
    for (const [name, value] of pool.values) {
        if (!cpu) total += value;
        live.push([name, fmt(value), value]);
    }

    const sorted = live.slice().sort((a, b) => b[2] - a[2]);
    const rank = new Map<string, number>();
    for (let i = 0; i < sorted.length; i++) rank.set(sorted[i][0], i);

    const prev = pool.order;
    if (prev.length !== sorted.length || sorted.some(([name]) => !prev.includes(name))) {
        pool.order = sorted.map(([name]) => name);
    } else {
        pool.order = reorderRows(prev, rank);
    }

    const byName = new Map<string, [string, string]>();
    for (const [name, formatted] of sorted) byName.set(name, [name, formatted]);
    return { rows: pool.order.map((name) => byName.get(name)!), total };
}

function renderPool(pool: RowPool, entries: [string, string][]): void {
    while (pool.rows.length < entries.length) {
        const r = makeRow(pool.container, DIM, ACCENT);
        r.row.style.display = "none";
        pool.rows.push(r);
    }
    for (let i = 0; i < entries.length; i++) {
        const r = pool.rows[i];
        r.label.textContent = entries[i][0];
        r.value.textContent = entries[i][1];
        r.row.style.display = "flex";
    }
    for (let i = entries.length; i < pool.rows.length; i++) {
        pool.rows[i].row.style.display = "none";
    }
}

function section(parent: HTMLElement, title: string): { totalEl: HTMLElement; body: HTMLElement } {
    const wrapper = el("div", {
        marginTop: "2px",
        paddingTop: "4px",
        borderTop: `1px solid ${BORDER}`,
    });

    const headerRow = el("div", {
        display: "flex",
        alignItems: "baseline",
        height: ROW_HEIGHT,
        lineHeight: ROW_HEIGHT,
        cursor: "pointer",
        userSelect: "none",
    });
    const titleEl = el("span", {
        color: DIM,
        flex: "1",
        fontSize: "10px",
        letterSpacing: "0.05em",
        textTransform: "uppercase",
    });
    titleEl.textContent = "▸ " + title;
    const totalEl = el("span", {
        color: FG_BRIGHT,
        width: VALUE_WIDTH,
        flexShrink: "0",
        textAlign: "right",
        fontVariantNumeric: "tabular-nums",
        whiteSpace: "nowrap",
    });
    headerRow.append(titleEl, totalEl);

    const body = el("div", { display: "none", paddingLeft: "8px" });
    let open = false;
    headerRow.addEventListener("click", () => {
        open = !open;
        body.style.display = open ? "block" : "none";
        titleEl.textContent = (open ? "▾ " : "▸ ") + title;
    });

    wrapper.append(headerRow, body);
    parent.append(wrapper);
    return { totalEl, body };
}

function pad(v: string, len: number): string {
    return v.length >= len ? v : " ".repeat(len - v.length) + v;
}

function createOverlay(): Overlay {
    // Bound the profiler to the canvas so it cannot spill into an embedding host page.
    const parent = mountOverlay(document.querySelector("canvas"));

    const root = el("div", {
        position: "absolute",
        zIndex: "10000",
        pointerEvents: "auto",
        background: BG,
        color: FG,
        fontFamily: "'JetBrains Mono', ui-monospace, 'Cascadia Code', 'Fira Code', monospace",
        fontSize: "10px",
        lineHeight: ROW_HEIGHT,
        padding: "8px 12px",
        minWidth: "220px",
        maxHeight: "90vh",
        overflowY: "auto",
        scrollbarGutter: "stable",
        borderRadius: "4px",
        border: `1px solid ${BORDER}`,
        boxShadow: "0 2px 12px rgba(0,0,0,0.4)",
        top: "0",
        left: "0",
        margin: "6px",
    });
    root.setAttribute("data-shallot-profile", "");

    const style = document.createElement("style");
    style.textContent = [
        "[data-shallot-profile]::-webkit-scrollbar { width: 6px }",
        "[data-shallot-profile]::-webkit-scrollbar-track { background: transparent }",
        "[data-shallot-profile]::-webkit-scrollbar-thumb { background: transparent; border-radius: 4px }",
        `[data-shallot-profile]:hover::-webkit-scrollbar-thumb { background: ${BORDER} }`,
    ].join("\n");
    root.append(style);

    const hero = el("div", {
        display: "flex",
        alignItems: "baseline",
        gap: "8px",
        paddingBottom: "4px",
        borderBottom: `1px solid ${BORDER}`,
        marginBottom: "2px",
    });
    const fpsEl = el("span", {
        color: FG_BRIGHT,
        fontSize: "14px",
        fontWeight: "600",
        fontVariantNumeric: "tabular-nums",
        letterSpacing: "-0.02em",
    });
    const ftEl = el("span", {
        color: DIM,
        fontSize: "10px",
        fontVariantNumeric: "tabular-nums",
    });
    const warnEl = el("span", {
        color: WARN,
        fontSize: "9px",
        marginLeft: "auto",
    });
    hero.append(fpsEl, ftEl, warnEl);
    root.append(hero);

    const frameGroup = el("div", { paddingTop: "2px" });
    const fenceRow = makeRow(frameGroup);
    // Submit-to-completion latency overlaps CPU work on subsequent frames; it is not a CPU stall.
    fenceRow.label.textContent = "gpu latency";
    const gapRow = makeRow(frameGroup);
    gapRow.label.textContent = "gap (vsync/throttle)";
    const fixedRow = makeRow(frameGroup);
    fixedRow.label.textContent = "fixed steps";
    const pendingRow = makeRow(frameGroup);
    pendingRow.label.textContent = "pending";
    root.append(frameGroup);

    const view = section(root, "viewport");
    const canvasRow = makeRow(view.body, DIM, ACCENT);
    canvasRow.label.textContent = "canvas";
    const cssRow = makeRow(view.body, DIM, ACCENT);
    cssRow.label.textContent = "css";
    const dprRow = makeRow(view.body, DIM, ACCENT);
    dprRow.label.textContent = "dpr";
    const fsRow = makeRow(view.body, DIM, ACCENT);
    fsRow.label.textContent = "fullscreen";

    const gpu = section(root, "gpu");
    const gpuPool = createRowPool(gpu.body, 16);
    const unsampledRow = makeRow(gpu.body);
    unsampledRow.label.textContent = "unsampled frames";
    unsampledRow.row.style.display = "none";
    // Dawn's indirect-draw validation estimate is GPU work, not additive to GPU latency.
    const indirectCaption = el("div", {
        display: "flex",
        alignItems: "baseline",
        height: ROW_HEIGHT,
        lineHeight: ROW_HEIGHT,
        marginTop: "2px",
    });
    const indirectLabel = el("span", {
        color: DIM,
        flex: "1",
        fontSize: "9px",
        letterSpacing: "0.05em",
        textTransform: "uppercase",
    });
    indirectLabel.textContent = "indirect floor (µs)";
    const indirectTotalEl = el("span", {
        color: DIM,
        width: VALUE_WIDTH,
        flexShrink: "0",
        textAlign: "right",
        fontVariantNumeric: "tabular-nums",
    });
    indirectCaption.append(indirectLabel, indirectTotalEl);
    gpu.body.append(indirectCaption);
    const indirectPool = createRowPool(gpu.body, 4);

    const cpu = section(root, "cpu");
    const cpuPool = createRowPool(cpu.body, 16);

    const mem = section(root, "memory");
    const memBufRow = makeRow(mem.body, DIM, ACCENT);
    memBufRow.label.textContent = "buffers";
    const memTexRow = makeRow(mem.body, DIM, ACCENT);
    memTexRow.label.textContent = "textures";
    const memPool = createRowPool(mem.body, 16);

    const network = section(root, "network");
    const networkWrapper = network.body.parentElement!;
    networkWrapper.style.display = "none";
    const networkPool = createRowPool(network.body, 0);
    const networkRows = new NetworkRows();

    const startup = section(root, "startup");
    const startupPool = createRowPool(startup.body, 16);
    let startupFrozen = false;

    parent.append(root);

    let lastRender = -Infinity;

    return {
        update(store: DiagnosticsStore) {
            const now = performance.now();
            const rows = networkRows.collect(store, now);
            networkWrapper.style.display = rows.length ? "block" : "none";
            network.totalEl.textContent = rows.some(([, value]) => value.includes("stale"))
                ? "stale"
                : rows.some(([, value]) => value === "no data")
                  ? "no data"
                  : "";
            renderPool(networkPool, rows);
            for (const row of networkPool.rows) row.value.style.width = "110px";
            if (now - lastRender < 250) return;
            lastRender = now;
            tickPool(cpuPool, diagnosticEntries(store, "render/", "/elapsed_cpu"));
            tickPool(gpuPool, diagnosticEntries(store, "render/", "/elapsed_gpu"));
            tickPool(indirectPool, diagnosticEntries(store, "render/", "/indirect"));
            const gpuTiming =
                store.get("render/timestamp_query")?.value() === 1
                    ? "available"
                    : "requires timestamp-query";
            const data = collectStats(store);
            fpsEl.textContent = pad(data.fps > 0 ? data.fps.toFixed(0) : "--", 3) + " fps";
            ftEl.textContent = (data.frameTime > 0 ? data.frameTime.toFixed(1) : "--") + " ms";
            warnEl.textContent = data.throttled ? "throttled" : "";

            fenceRow.value.textContent = data.fenceWaitMs.toFixed(2) + " ms";
            gapRow.value.textContent = data.gapMs.toFixed(2) + " ms";
            fixedRow.value.textContent = String(data.fixedSteps);
            pendingRow.value.textContent = String(data.pending);

            if (data.viewport) {
                const vp = data.viewport;
                const mp = (vp.canvasWidth * vp.canvasHeight) / 1e6;
                view.totalEl.textContent = mp.toFixed(2) + " MP";
                canvasRow.value.textContent = `${vp.canvasWidth}×${vp.canvasHeight}`;
                cssRow.value.textContent = `${vp.cssWidth}×${vp.cssHeight}`;
                dprRow.value.textContent = vp.dpr.toFixed(2);
                fsRow.value.textContent = vp.fullscreen ? "yes" : "no";
            }

            const gpuFlush = flushPool(gpuPool, msFmt);
            root.dataset.gpuTiming = gpuTiming;
            const unsampled = store.get("render/gpu_unsampled_frames")?.value() ?? 0;
            unsampledRow.value.textContent = String(unsampled);
            unsampledRow.row.style.display = unsampled > 0 ? "flex" : "none";
            gpu.totalEl.textContent =
                gpuTiming === "available"
                    ? msFmt(store.get("frame/elapsed_gpu")?.smoothed() ?? 0)
                    : gpuTiming;
            renderPool(gpuPool, gpuFlush.rows);

            const indirectFlush = flushPool(indirectPool, (v) =>
                (v * INDIRECT_FLOOR_US).toFixed(0),
            );
            indirectCaption.style.display = indirectFlush.rows.length > 0 ? "flex" : "none";
            indirectTotalEl.textContent =
                (indirectFlush.total * INDIRECT_FLOOR_US).toFixed(0) + " µs";
            renderPool(indirectPool, indirectFlush.rows);

            const cpuFlush = flushPool(cpuPool, msFmt, true);
            cpu.totalEl.textContent = cpuFlush.total.toFixed(1) + " ms";
            renderPool(cpuPool, cpuFlush.rows);

            mem.totalEl.textContent =
                data.memTotal.toFixed(1) +
                " MB" +
                (data.memCount > 0 ? " (" + data.memCount + ")" : "");
            memBufRow.value.textContent = data.memBuffers.toFixed(1) + " MB";
            memTexRow.value.textContent = data.memTextures.toFixed(1) + " MB";
            renderPool(
                memPool,
                data.memDetails.map((a) => [
                    (a.kind === "buffer" ? "column " : "tex ") + (a.label || "(unlabeled)"),
                    formatBytes(a.bytes),
                ]),
            );

            if (!startupFrozen && data.compileTotalMs > 0) {
                startup.totalEl.textContent = data.compileTotalMs.toFixed(0) + " ms";
                renderPool(
                    startupPool,
                    data.compileEntries
                        .sort((a, b) => b[1] - a[1])
                        .map(([label, ms]) => [label, ms.toFixed(1) + " ms"]),
                );
                startupFrozen = true;
            }
        },
        bounds: () => root.getBoundingClientRect(),
        destroy() {
            parent.remove(); // removes the sandboxed host (root lives inside it)
        },
    };
}

export function collectViewport(): ViewportData | null {
    if (typeof document === "undefined") return null;
    const canvas = document.querySelector("canvas");
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    return {
        canvasWidth: canvas.width,
        canvasHeight: canvas.height,
        cssWidth: Math.round(rect.width),
        cssHeight: Math.round(rect.height),
        dpr: window.devicePixelRatio || 1,
        fullscreen: !!document.fullscreenElement,
    };
}

export function mountProfiler(): Overlay | null {
    return typeof document === "undefined" ? null : createOverlay();
}

export function measureProfiler(world: World): ReturnType<Overlay["bounds"]> | undefined {
    if (typeof document === "undefined") return undefined;
    const current = world.resource(profileUi).overlay;
    const parent = document.querySelector("canvas")?.parentElement ?? document.body;
    const position = parent.style.position;
    const overlay = current ?? createOverlay();
    try {
        overlay.update(world.resource(DiagnosticsStore));
        return overlay.bounds();
    } finally {
        if (!current) {
            overlay.destroy();
            parent.style.position = position;
        }
    }
}
