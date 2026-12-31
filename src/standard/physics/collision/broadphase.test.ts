import { afterEach, expect, test } from "bun:test";
import type { AABB } from "../common/records";
import { BodyType } from "../common/types";
import { createTestWorld, destroyTestWorld } from "../testing";
import type { WorldState } from "../world/world";
import { broadKernel, createProxy, isMoved, proxyCounts } from "./broadphase.fixture";

const worlds: WorldState[] = [];
afterEach(() => {
    for (const world of worlds) destroyTestWorld(world);
    worlds.length = 0;
});
const fresh = () => {
    const world = createTestWorld();
    worlds.push(world);
    return world;
};
const box = (c: number, h: number): AABB => ({
    lowerBound: { x: c - h, y: c - h, z: c - h },
    upperBound: { x: c + h, y: c + h, z: c + h },
});
const rebuild = (world: WorldState, type: BodyType) =>
    broadKernel(world).treeMutateResident(type, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
test("dynamic and forced-static creates mark leaves, while a plain static create stays unmoved", () => {
    const world = fresh();
    const dynamic = createProxy(world, BodyType.Dynamic, box(0, 0.5), 0);
    const forced = createProxy(world, BodyType.Static, box(4, 0.5), 1, true);
    const plain = createProxy(world, BodyType.Static, box(8, 0.5), 2);
    expect(isMoved(world, dynamic)).toBe(true);
    expect(isMoved(world, forced)).toBe(true);
    expect(isMoved(world, plain)).toBe(false);
});
test("repeated marking preserves proxy identity and a rebuild clears moved leaves", () => {
    const world = fresh();
    const key = createProxy(world, BodyType.Dynamic, box(0, 0.5), 0);
    broadKernel(world).broadBufferMove(key);
    broadKernel(world).broadBufferMove(key);
    expect(isMoved(world, key)).toBe(true);
    rebuild(world, BodyType.Dynamic);
    expect(isMoved(world, key)).toBe(false);
    expect(proxyCounts(world)).toEqual([0, 0, 1]);
});
test("sibling relocation keeps every moved proxy's identity", () => {
    const world = fresh();
    const keys = Array.from({ length: 6 }, (_, i) =>
        createProxy(world, BodyType.Dynamic, box(i * 2, 0.5), i),
    );
    expect(new Set(keys).size).toBe(6);
    for (const key of keys) expect(isMoved(world, key)).toBe(true);
    expect(proxyCounts(world)).toEqual([0, 0, 6]);
});
test("destroying a moved proxy leaves surviving markers intact and reuses its proxy slot", () => {
    const world = fresh();
    const a = createProxy(world, BodyType.Dynamic, box(0, 0.5), 0),
        b = createProxy(world, BodyType.Dynamic, box(2, 0.5), 1),
        c = createProxy(world, BodyType.Dynamic, box(4, 0.5), 2);
    broadKernel(world).broadDestroyProxy(b);
    expect(isMoved(world, b)).toBe(false);
    for (const key of [a, c]) expect(isMoved(world, key)).toBe(true);
    expect(createProxy(world, BodyType.Dynamic, box(6, 0.5), 3)).toBe(b);
});
test("moving after a rebuild marks the leaf again without marking its sibling", () => {
    const world = fresh();
    const a = createProxy(world, BodyType.Dynamic, box(0, 0.5), 0),
        b = createProxy(world, BodyType.Dynamic, box(8, 0.5), 1);
    rebuild(world, BodyType.Dynamic);
    expect(isMoved(world, a)).toBe(false);
    broadKernel(world).broadMoveProxy(a, 7.5, 7.5, 7.5, 8.5, 8.5, 8.5);
    expect(isMoved(world, a)).toBe(true);
    expect(isMoved(world, b)).toBe(false);
    expect(broadKernel(world).broadTestOverlap(a, b)).toBe(1);
});
test("the broad-phase overlap test reports touching proxies overlapping and distant ones separated", () => {
    const world = fresh();
    const a = createProxy(world, BodyType.Dynamic, box(0, 0.5), 0),
        b = createProxy(world, BodyType.Dynamic, box(1, 0.5), 1),
        c = createProxy(world, BodyType.Static, box(4, 0.5), 2);
    expect(broadKernel(world).broadTestOverlap(a, b)).toBe(1);
    expect(broadKernel(world).broadTestOverlap(a, c)).toBe(0);
});
