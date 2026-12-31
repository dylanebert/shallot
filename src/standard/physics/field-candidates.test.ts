import { expect, test } from "bun:test";
import { component, f32, World } from "../../engine";
import { fieldMarked, shapeBinding } from "./authoring";
import {
    captureFieldCandidate,
    clearFieldCandidates,
    createFieldCandidates,
    dropFieldCandidate,
    markFieldCandidate,
    requeueFieldCandidate,
    sortFieldCandidates,
} from "./field-candidates";

test("requeue appends in consumption order without losing marks or duplicating live candidates", () => {
    const candidates = createFieldCandidates();
    markFieldCandidate(candidates, 1, 2);
    markFieldCandidate(candidates, 100, 4);
    markFieldCandidate(candidates, 3);
    requeueFieldCandidate(candidates, 100);
    requeueFieldCandidate(candidates, 1);
    expect(candidates.eids.slice(0, candidates.count)).toEqual([0, 0, 3, 100, 1]);
    expect(candidates.positions[100]).toBe(4);
    expect(candidates.positions[1]).toBe(5);
    expect(candidates.fieldMarks[100]).toBe(1 << 4);
    expect(candidates.fieldMarks[1]).toBe(1 << 2);
    requeueFieldCandidate(candidates, 1);
    markFieldCandidate(candidates, 100, 5);
    expect(candidates.count).toBe(5);
    expect(candidates.fieldMarks[100]).toBe((1 << 4) | (1 << 5));
    clearFieldCandidates(candidates);
    expect(candidates.positions[100]).toBe(0);
    expect(candidates.positions[1]).toBe(0);
    requeueFieldCandidate(candidates, 100);
    expect(candidates.eids.slice(0, candidates.count)).toEqual([100]);
});

test("100000 alternating requeues retain two live candidates in bounded slots without replacing storage", () => {
    const candidates = createFieldCandidates();
    markFieldCandidate(candidates, 1, 2);
    markFieldCandidate(candidates, 2, 4);
    const eids = candidates.eids,
        positions = candidates.positions,
        marks = candidates.fieldMarks;
    let maximum = 0;
    for (let i = 0; i < 100000; i++) {
        requeueFieldCandidate(candidates, (i % 2) + 1);
        maximum = Math.max(maximum, candidates.count);
    }
    expect(maximum).toBeLessThanOrEqual(4);
    expect(candidates.eids.length).toBeLessThanOrEqual(5);
    expect(candidates.eids.slice(0, candidates.count).filter((eid) => eid !== 0)).toEqual([1, 2]);
    for (let i = 0; i < candidates.count; i++) {
        const eid = candidates.eids[i];
        if (eid !== 0) expect(candidates.positions[eid]).toBe(i + 1);
    }
    expect(candidates.fieldMarks[1]).toBe(1 << 2);
    expect(candidates.fieldMarks[2]).toBe(1 << 4);
    expect(candidates.eids).toBe(eids);
    expect(candidates.positions).toBe(positions);
    expect(candidates.fieldMarks).toBe(marks);
    clearFieldCandidates(candidates);
    markFieldCandidate(candidates, 2);
    markFieldCandidate(candidates, 1);
    requeueFieldCandidate(candidates, 2);
    expect(candidates.eids.slice(0, candidates.count).filter((eid) => eid !== 0)).toEqual([1, 2]);
    requeueFieldCandidate(candidates, 1);
    requeueFieldCandidate(candidates, 2);
    expect(candidates.eids.slice(0, candidates.count)).toEqual([1, 2]);
    expect(candidates.positions[1]).toBe(1);
    expect(candidates.positions[2]).toBe(2);
    expect(candidates.fieldMarks[1]).toBe(0);
    expect(candidates.fieldMarks[2]).toBe(0);
});

test("marks above one word compare every field without aliasing a low field", () => {
    const world = new World();
    const binding = shapeBinding(world);
    const candidates = createFieldCandidates();
    const high = binding.fieldIndices.get("materialSet")!;
    expect(high).toBeGreaterThanOrEqual(32);
    markFieldCandidate(candidates, 1, 0);
    expect(fieldMarked(binding, candidates.fieldMarks[1]!, "body")).toBe(true);
    expect(fieldMarked(binding, candidates.fieldMarks[1]!, "materialSet")).toBe(false);
    markFieldCandidate(candidates, 1, high);
    expect(candidates.count).toBe(1);
    for (const field of binding.fields)
        expect(fieldMarked(binding, candidates.fieldMarks[1]!, field.name)).toBe(true);
    world.dispose();
});

test("a capture queues each entity marked since the last one, in eid order, with the fields marked", () => {
    const world = new World();
    world.incrementChangeTick();
    const Pair = component("candidate-pair", { a: f32, b: f32 });
    const eids = Array.from({ length: 70 }, () => {
        const eid = world.create();
        world.add(eid, Pair, { a: 1 });
        return eid;
    });
    const [low, high] = [eids[3]!, eids[66]!];
    const { a, b } = world.storage(Pair);
    const binding = { index: 0, dirty: ["a", "b"].map((name) => world.fieldStorage(Pair, name)) };
    const candidates = createFieldCandidates();
    const capture = () => {
        clearFieldCandidates(candidates);
        captureFieldCandidate(world, candidates, binding);
        const queued = candidates.eids.slice(0, candidates.count);
        return queued.map((eid) => [eid, candidates.fieldMarks[eid]]);
    };
    expect(capture()).toHaveLength(70);
    expect(capture()).toEqual([]);
    world.clearChanges();
    b.set(low, 1);
    a.set(high, 1);
    b.set(high, 1);
    a.set(low + 1, 1);
    expect(capture()).toEqual([
        [low, 2],
        [low + 1, 1],
        [high, 3],
    ]);
    // The other field's mark on `high` is still set, and was latched by the capture before.
    a.set(high, 2);
    b.set(low, 2);
    expect(capture()).toEqual([
        [low, 2],
        [high, 1],
    ]);
});

test("sorting orders the queue by eid, keeps its marks and drops what was dropped", () => {
    const candidates = createFieldCandidates();
    for (const eid of [9, 4, 30, 7]) markFieldCandidate(candidates, eid, eid % 4);
    dropFieldCandidate(candidates, 4);
    sortFieldCandidates(candidates);
    expect(candidates.eids.slice(0, candidates.count)).toEqual([7, 9, 30]);
    expect(candidates.tombstones).toBe(0);
    expect([7, 9, 30, 4].map((eid) => candidates.positions[eid])).toEqual([1, 2, 3, 0]);
    expect([7, 9, 30, 4].map((eid) => candidates.fieldMarks[eid])).toEqual([8, 2, 4, 0]);
});

test("a capture reads the marks of an eid past any it has read", () => {
    const world = new World();
    const Lone = component("candidate-lone", { a: f32 });
    let eid = 0;
    // The capture's own words are shared by every World in the process.
    for (let i = 0; i < 9000; i++) eid = world.create();
    world.add(eid, Lone, { a: 1 });
    const candidates = createFieldCandidates();
    captureFieldCandidate(world, candidates, {
        index: 0,
        dirty: [world.fieldStorage(Lone, "a")],
    });
    expect(candidates.eids.slice(0, candidates.count)).toEqual([eid]);
});
