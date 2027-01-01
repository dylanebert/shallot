import { expect, spyOn, test } from "bun:test";
import { DiagnosticsStore, World } from "../../engine";
import { collectViewport, measureProfiler, mountProfiler } from "./host.web";
import { profileUi } from "./index";
import { reorderRows } from "./reorder";

/** The members of an element the overlay uses. */
class Element {
    style: Record<string, string> = {};
    dataset: Record<string, string> = {};
    children: Element[] = [];
    parentElement: Element | null = null;
    textContent = "";
    click?: () => void;
    append(...children: Element[]) {
        for (const child of children) {
            child.parentElement = this;
            this.children.push(child);
        }
    }
    appendChild(child: Element) {
        this.append(child);
    }
    remove() {
        const parent = this.parentElement!;
        parent.children = parent.children.filter((child) => child !== this);
        this.parentElement = null;
    }
    setAttribute() {}
    addEventListener(_type: string, listener: () => void) {
        this.click = listener;
    }
    getBoundingClientRect() {
        return { x: 6, y: 6, width: 220, height: 15 * this.rows().length };
    }
    /** Each shown row's label and value, as a player reads them. */
    rows(): string[] {
        if (this.style.display === "none") return [];
        const [label, value] = this.children;
        if (this.children.length === 2 && !label!.children.length && !value!.children.length)
            return [`${label!.textContent}: ${value!.textContent}`];
        return this.children.flatMap((child) => child.rows());
    }
    find(text: string): Element | undefined {
        if (this.textContent.endsWith(text)) return this;
        for (const child of this.children) {
            const found = child.find(text);
            if (found) return found;
        }
    }
}

function page<T>(run: (body: Element) => T): T {
    const body = new Element();
    const canvas = Object.assign(new Element(), { width: 640, height: 400 });
    body.append(canvas);
    const names = ["document", "window"] as const;
    const before = names.map((name) => Object.getOwnPropertyDescriptor(globalThis, name));
    Object.assign(globalThis, {
        document: {
            body,
            createElement: () => new Element(),
            querySelector: () => canvas,
            fullscreenElement: null,
        },
        window: { devicePixelRatio: 2 },
    });
    try {
        return run(body);
    } finally {
        names.forEach((name, i) => {
            if (before[i]) Object.defineProperty(globalThis, name, before[i]);
            else Reflect.deleteProperty(globalThis, name);
        });
    }
}

test("the overlay shows what the store records in the sections a player opens, and goes when closed", () =>
    page((body) => {
        const store = new DiagnosticsStore();
        store.record("fps", 60, 1);
        store.record("frame_time", 16, 1, "ms");
        store.record("fixed_steps", 2, 1);
        store.record("render/timestamp_query", 1, 1);
        store.record("render/draw/elapsed_cpu", 3, 1, "ms");
        store.record("render/draw%2Fsort/elapsed_cpu", 1, 1, "ms");
        store.record("render/update/elapsed_cpu", 2, 1, "ms");
        store.record("render/opaque/elapsed_gpu", 4, 1, "ms");
        store.record("frame/elapsed_gpu", 5, 1, "ms");
        store.record("render/gpu_unsampled_frames", 7, 1);
        store.record("compile/opaque/elapsed", 30, 1, "ms");
        store.record("compile/elapsed", 40, 1, "ms");
        store.record("memory/bufferBytes", 1024, 1, "B");
        store.record("memory/allocations/buffer/%#1", 1024, 1, "B");
        store.record("network/round_trip", 20, 1, "ms");
        const now = spyOn(performance, "now").mockReturnValue(1000);
        try {
            const overlay = mountProfiler()!;
            overlay.update(store);
            // The store's reader takes the viewport from the headless host here.
            expect(collectViewport()).toEqual({
                canvasWidth: 640,
                canvasHeight: 400,
                cssWidth: 220,
                cssHeight: 0,
                dpr: 2,
                fullscreen: false,
            });
            expect(body.rows()).toEqual([
                "gpu latency: 0.00 ms",
                "gap (vsync/throttle): 11.00 ms",
                "fixed steps: 2",
                "pending: 0",
                "▸ viewport: ",
                "▸ gpu: 5.00 ms",
                "▸ cpu: 5.0 ms",
                "▸ memory: 0.0 MB (1)",
                "▸ network: ",
                "▸ startup: 40 ms",
            ]);
            for (const section of ["gpu", "cpu", "memory", "network", "startup"])
                body.find(`▸ ${section}`)!.parentElement!.click!();
            const open = body.rows();
            for (const row of [
                "opaque: 4.00 ms",
                "unsampled frames: 7",
                "draw: 3.00 ms",
                "draw/sort: 1.00 ms",
                "column (unlabeled): 1 KB",
                "round trip: 20.00 ms",
                "opaque: 30.0 ms",
            ])
                expect(open).toContain(row);
            expect(open.filter((row) => row.startsWith(": "))).toEqual([]);
            store.record("fixed_steps", 3, 2);
            overlay.update(store);
            expect(body.rows(), "within a quarter second").toContain("fixed steps: 2");
            now.mockReturnValue(1250);
            overlay.update(store);
            expect(body.rows()).toContain("fixed steps: 3");
            body.find("▾ gpu")!.parentElement!.click!();
            expect(body.rows()).not.toContain("opaque: 4.00 ms");
            overlay.destroy();
            expect(body.children).toHaveLength(1);
        } finally {
            now.mockRestore();
        }
    }));

test("measuring a closed overlay leaves the page as it was, and an open one keeps its sections", () =>
    page((body) => {
        const world = new World();
        try {
            body.style.position = "sticky";
            const closed = measureProfiler(world)!;
            expect(closed.width).toBe(220);
            expect([body.children.length, body.style.position]).toEqual([1, "sticky"]);
            const overlay = mountProfiler()!;
            world.resource(profileUi).overlay = overlay;
            body.find("▸ viewport")!.parentElement!.click!();
            expect(measureProfiler(world)!.height).toBeGreaterThan(closed.height);
            expect(body.find("▾ viewport")).toBeDefined();
            overlay.destroy();
        } finally {
            world.dispose();
        }
    }));

test("without a page there is no overlay, bounds or viewport", () => {
    const world = new World();
    expect([mountProfiler(), measureProfiler(world), collectViewport()]).toEqual([
        null,
        undefined,
        null,
    ]);
    world.dispose();
});

test("a row moves to its rank only from two places away", () => {
    for (const [order, ranked, next] of [
        ["abc", "abc", "abc"],
        ["abc", "bac", "abc"],
        ["abcd", "bcda", "bcda"],
        ["abcd", "dabc", "dabc"],
    ] as const)
        expect(
            reorderRows([...order], new Map([...ranked].map((name, i) => [name, i]))).join(""),
        ).toBe(next);
});
