import { expect, test } from "bun:test";
import { World } from "../../engine";
import { GlobalTransform } from "../transform";
import { TransparentPhase, type TransparentPhaseItem } from "./phases";
import type { View } from "./view";

/** Queues random items into one phase over frames of changing counts and views, against a sort of what was queued. */
function play(seed: number, frames: number) {
    let state = seed + 1;
    const draw = (n: number) => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return Math.floor((((t ^ (t >>> 14)) >>> 0) / 2 ** 32) * n);
    };
    const world = new World();
    world.registry.register(GlobalTransform);
    const camera = world.create();
    world.add(camera, GlobalTransform);
    const phase = new TransparentPhase();
    let next = 0;
    for (let frame = 0; frame < frames; frame++) {
        // Half the views carry their matrix; the rest are placed by their camera.
        const [x, y, z] = [draw(9) - 4, draw(9) - 4, draw(9) - 4];
        const facing = draw(2) ? 1 : -1;
        const viewFromWorld = new Float32Array(16);
        viewFromWorld.set([facing, 0, 0, 0, 0, 1, 0, 0, 0, 0, facing, 0, 0, 0, -facing * z, 1]);
        const { translation, rotation } = world.storage(GlobalTransform);
        translation.set(camera, x, y, z);
        rotation.set(camera, 0, facing > 0 ? 0 : 1, 0, facing > 0 ? 1 : 0);
        phase.begin(world, camera, (draw(2) ? { viewFromWorld } : {}) as View);

        const sorted: TransparentPhaseItem[] = [];
        const unsorted: number[] = [];
        for (let renderer = 0; renderer < 3; renderer++) {
            phase.useRenderer(renderer);
            for (let count = draw(4) ? draw(6) : draw(60); count > 0; count--) {
                const drawId = next++;
                const batch = draw(3);
                const stableId = draw(4);
                if (draw(4) === 0) {
                    phase.addUnsorted(drawId, batch, stableId);
                    unsorted.push(drawId);
                    continue;
                }
                const at = [draw(5), draw(5), draw(6) - 3] as const;
                // Identity is unique within a renderer.
                const stablePart = drawId;
                if (draw(2)) phase.add(drawId, batch, ...at, stableId, stablePart);
                else {
                    phase.positionScratch.set(at);
                    phase.addFromScratch(drawId, batch, stableId, stablePart);
                }
                const sortKey = facing * (at[2] - z);
                sorted.push({ sortKey, stableId, stablePart, renderer, draw: drawId, batch });
            }
        }
        phase.sort();
        sorted.sort(
            (a, b) =>
                a.sortKey - b.sortKey ||
                a.renderer - b.renderer ||
                a.stableId - b.stableId ||
                a.stablePart - b.stablePart,
        );
        const items = Array.from({ length: phase.length }, (_, i) => ({ ...phase.item(i) }));
        const where = `seed: ${seed}, frame ${frame}`;
        expect(items.slice(0, sorted.length), `sorted items, ${where}`).toEqual(
            // Zero has two signs in a sort key.
            sorted.map((item) => ({ ...item, sortKey: expect.closeTo(item.sortKey, 4) })),
        );
        const tail = items.slice(sorted.length).map((item) => item.draw);
        expect(
            tail.sort((a, b) => a - b),
            `unsorted items, ${where}`,
        ).toEqual(unsorted);
        if (sorted.length < 2)
            expect(phase.metrics.sortComparisons, `comparisons, ${where}`).toBe(0);
    }
    world.dispose();
}

test("a phase reused over any run of frames holds each queued item once: back to front, ties by identity, unsorted last", () => {
    for (let seed = 0; seed < 40; seed++) play(seed, 8);
});

test("a phase refuses an item without a producer, a stable identity or a finite depth", () => {
    const phase = new TransparentPhase();
    const view = { viewFromWorld: new Float32Array(16).fill(1) } as View;
    phase.begin(new World(), 0, view);
    expect(() => phase.add(0, 0, 0, 0, 0, 0)).toThrow("transparent producer");
    expect(() => phase.addFromScratch(0, 0, 0)).toThrow("transparent producer");
    expect(() => phase.addUnsorted(0, 0, 0)).toThrow("transparent producer");
    phase.useRenderer(0);
    for (const id of [-1, 0.5]) {
        expect(() => phase.add(0, 0, 0, 0, 0, id)).toThrow("stable id");
        expect(() => phase.addFromScratch(0, 0, id)).toThrow("stable id");
        expect(() => phase.addUnsorted(0, 0, id)).toThrow("stable id");
        expect(() => phase.add(0, 0, 0, 0, 0, 0, id)).toThrow("stable part");
        expect(() => phase.addFromScratch(0, 0, 0, id)).toThrow("stable part");
    }
    expect(() => phase.add(0, 0, Number.NaN, 0, 0, 0)).toThrow("non-finite");
    phase.positionScratch[0] = Number.POSITIVE_INFINITY;
    expect(() => phase.addFromScratch(0, 0, 0)).toThrow("non-finite");
    expect(phase.length).toBe(0);
    expect(() => phase.item(0)).toThrow("out of range");
});
