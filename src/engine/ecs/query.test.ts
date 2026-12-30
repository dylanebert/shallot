import { expect, spyOn, test } from "bun:test";
import { component } from "./component";
import { RegisteredQuery } from "./query";
import { World } from "./world";

function subject() {
    const query = new RegisteredQuery([]);
    for (const eid of [4, 1, 3, 2]) query.add(eid);
    return query;
}

test("query iteration sorts ascending only after membership changes, in the same array", () => {
    const query = subject();
    const sort = spyOn(Array.prototype, "sort");
    try {
        expect([...query]).toEqual([1, 2, 3, 4]);
        expect(sort).toHaveBeenCalledTimes(1);
        const array = sort.mock.contexts[0];
        expect([...query]).toEqual([1, 2, 3, 4]);
        query.add(2);
        query.remove(9);
        expect([...query]).toEqual([1, 2, 3, 4]);
        expect(sort).toHaveBeenCalledTimes(1);
        query.remove(2);
        expect([...query]).toEqual([1, 3, 4]);
        expect(sort).toHaveBeenCalledTimes(2);
        expect(sort.mock.contexts[1]).toBe(array);
    } finally {
        sort.mockRestore();
    }
});

test("sorting waits until every iterator finishes or returns, including an iterator not yet advanced", () => {
    const query = subject();
    const outer = query[Symbol.iterator]();
    const nested = query[Symbol.iterator]();
    query.remove(1);
    query.add(1);
    outer.return!();
    expect([...query]).toEqual([2, 3, 4, 1]);
    nested.return!();
    nested.return!();
    expect([...query]).toEqual([1, 2, 3, 4]);
});

test("borrowed query iterators and results are reused after completion or early return", () => {
    const query = subject();
    const iterator = query[Symbol.iterator]();
    const result = iterator.next();
    expect(result.value).toBe(1);
    expect(iterator.next()).toBe(result);
    expect(result.value).toBe(2);
    iterator.return!();
    expect(iterator.next().done).toBe(true);
    expect(query[Symbol.iterator]()).toBe(iterator);
    while (!iterator.next().done) {}
    expect(query[Symbol.iterator]()).toBe(iterator);
    iterator.return!();
});

test("a query no iteration visits stays within twice its live members, compacting once per doubling", () => {
    const world = new World();
    const C = component("query-unvisited-churn", {});
    const query = world.query([C]);
    const order = (query as unknown as { _order: { dense: number[] } })._order.dense;
    const eids = Array.from({ length: 1000 }, () => world.create());
    const cycles = 100;
    let peak = 0;
    const sort = spyOn(Array.prototype, "sort");
    try {
        for (let cycle = 0; cycle < cycles; cycle++) {
            for (const eid of eids) world.add(eid, C);
            peak = Math.max(peak, order.length);
            for (const eid of eids) world.remove(eid, C);
        }
        for (const eid of eids) world.add(eid, C);
        expect(sort.mock.calls.length).toBeLessThanOrEqual(cycles + 1);
    } finally {
        sort.mockRestore();
    }
    expect(Math.max(peak, order.length)).toBeLessThanOrEqual(2 * eids.length + 1);
    expect([...query]).toEqual(eids);
});
