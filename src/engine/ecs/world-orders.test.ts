import { expect, test } from "bun:test";
import { component, entity, f32 } from "./component";
import { not, or } from "./query";
import type { WorldSnapshot } from "./snapshot";
import { World } from "./world";

const Base = component("world-orders-base", { x: f32, link: entity });
const Needs = component(
    "world-orders-needs",
    { v: f32, u: f32 },
    { defaults: () => ({ v: 7 }), requires: [Base] },
);
const Shown = component(
    "world-orders-shown",
    { p: f32, q: f32 },
    { defaults: () => ({ p: 5 }), presentation: true },
);
const COMPONENTS = { Base, Needs, Shown };
type Name = keyof typeof COMPONENTS;
const NAMES = Object.keys(COMPONENTS) as Name[];
const DEFAULTS: Record<Name, Values> = {
    Base: { x: 0, link: 0 },
    Needs: { v: 7, u: 0 },
    Shown: { p: 5, q: 0 },
};
/** Enough unrelated components that the three above fall on either side of, or across, a 31-bit membership mask. */
const FILLERS = Array.from({ length: 31 }, (_, i) => component(`world-orders-filler-${i}`, {}));

const QUERIES: { terms: () => unknown[]; matches: (held: Held) => boolean }[] = [
    { terms: () => [Base], matches: (h) => h.has("Base") },
    { terms: () => [Shown], matches: (h) => h.has("Shown") },
    { terms: () => [Base, not(Needs)], matches: (h) => h.has("Base") && !h.has("Needs") },
    { terms: () => [or(Needs, Shown)], matches: (h) => h.has("Needs") || h.has("Shown") },
    { terms: () => [or(Base, Shown)], matches: (h) => h.has("Base") || h.has("Shown") },
    { terms: () => [not(Base)], matches: (h) => !h.has("Base") },
    { terms: () => [], matches: () => true },
];

/** Weighted so that eids are reused, and an old image is restored over what replaced it. */
const ORDER = [
    ...["create", "create", "add", "add", "add", "add", "set", "remove", "remove"],
    ...["destroy", "destroy", "snapshot", "restore", "restore", "tick", "fail", "find"],
    ...["iterate", "next", "next", "next", "leave"],
];

type Values = Record<string, number>;
type Held = Map<Name, Values>;
/** What a World should hold: who lives, under which generation, holding what, and which eids come next. */
interface Model {
    alive: Map<number, Held>;
    generations: number[];
    free: number[];
    next: number;
    tick: number;
}
interface Image {
    snapshot: WorldSnapshot;
    model: Model;
    marks: Map<string, number[]>;
}
interface Visit {
    query: (typeof QUERIES)[number];
    iterator: Iterator<number>;
    left: Set<number>;
    /** Begun with no other iteration of its query open, so ascending. */
    ascending: boolean;
}

/** Plays one World through `steps` random changes, comparing it after each with what it should hold. */
function play(seed: number, steps: number) {
    let state = seed;
    // mulberry32
    const draw = (n: number) => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), state | 1);
        t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) % n;
    };
    const pick = <T>(list: readonly T[]): T | undefined => list[draw(Math.max(list.length, 1))];
    const log: string[] = [];
    let failed: { what: string; got: unknown; want: unknown } | undefined;
    const check = (what: string, got: unknown, want: unknown) => {
        if (!failed && Bun.deepEquals(got, want)) return;
        // Kept, since a World may replace an observer's error with a later one.
        failed ??= { what, got, want };
        expect({ seed, log, ...failed }).toEqual({ seed, log, ...failed, got: failed.want });
    };

    const world = new World();
    for (const name of NAMES) world.registry.register(COMPONENTS[name]);
    for (const c of FILLERS) world.storage(c);
    const fillers = world.create();
    for (const c of FILLERS.slice(0, draw(2) ? 28 + draw(4) : 0)) world.add(fillers, c);
    const fields = NAMES.flatMap((name) =>
        Object.keys(DEFAULTS[name]).map((field) => ({
            id: `${name}.${field}`,
            name,
            field,
            column: world.fieldStorage(COMPONENTS[name], field),
        })),
    );

    let model: Model = {
        alive: new Map([[fillers, new Map()]]),
        generations: [0, 1],
        free: [],
        next: fillers + 1,
        tick: 0,
    };
    const images: Image[] = [];
    const found: (typeof QUERIES)[number][] = [];
    let visits: Visit[] = [];
    /** Entities a change is in progress on, which no observer may change. */
    const busy = new Set<number>();
    const leaving = new Map<string, Values>();
    let notified: string[] = [];
    let expected: string[] = [];
    let restoring = false;
    /** What the next notification but `after` does: change something else, or throw. */
    let reaction: { after: number; run: (eid: number, name: Name) => void } | undefined;
    let threw: string | undefined;
    /** Each field as its consumer last read it. */
    let read = new Map<string, number[]>();
    let readTick = 0;

    const members = (query: (typeof QUERIES)[number]) =>
        [...model.alive]
            .filter(([, held]) => query.matches(held))
            .map(([eid]) => eid)
            .sort((a, b) => a - b);
    const others = () => [...model.alive.keys()].filter((e) => e !== fillers && !busy.has(e));
    /** A stored link reads as its target only while that same entity lives. */
    const link = (eid: number) =>
        model.alive.has(eid) ? eid + model.generations[eid] * 2 ** 32 : 0;
    const shown = (values: Values): Values => {
        if (!values.link) return values;
        const eid = values.link % 2 ** 32;
        return { ...values, link: link(eid) === values.link ? eid : 0 };
    };
    const stored = (eid: number, name: Name) =>
        Object.fromEntries(
            Object.keys(DEFAULTS[name]).map((field) => [
                field,
                world.fieldStorage(COMPONENTS[name], field).get(eid),
            ]),
        );
    const marked = (words: ArrayLike<number>, eid: number) =>
        ((words[eid >>> 5] ?? 0) & (1 << (eid & 31))) !== 0;
    const latch = () => {
        readTick = world.incrementChangeTick();
    };
    const consume = () => {
        read = new Map(fields.map(({ id, column }) => [id, Array.from(column.column)]));
    };
    latch();
    world.clearChanges();
    consume();

    for (const name of NAMES)
        world.observeMembership(COMPONENTS[name], (eid, present) => {
            const change = `${name} ${eid} ${present}`;
            notified.push(change);
            check("an observer sees the new membership", world.has(eid, COMPONENTS[name]), present);
            if (present) {
                const held = model.alive.get(eid)?.get(name);
                check(
                    "an attachment's values are readable",
                    stored(eid, name),
                    held && shown(held),
                );
            } else if (!restoring) {
                const left = leaving.get(`${name} ${eid}`);
                check("a detachment's values are readable", stored(eid, name), left && shown(left));
                check("an entity outlives its notifications", world.exists(eid), true);
            } else if (found.length) {
                const query = pick(found)!;
                const got = [...world.query(query.terms())].sort((a, b) => a - b);
                check("a restore reconciles queries before it notifies", got, members(query));
            }
            if (!reaction || reaction.after-- > 0) return;
            const { run } = reaction;
            reaction = undefined;
            run(eid, name);
        });

    /** Runs one change, whose error is the one an observer threw during it. */
    function attempt(run: () => void) {
        threw = undefined;
        let error: string | undefined;
        try {
            run();
        } catch (caught) {
            error = (caught as Error).message;
        }
        const from = threw;
        threw = undefined;
        check("an observer's error propagates, and no other", error, from && "observer");
        for (const eid of model.alive.keys()) drop(eid);
        return from;
    }

    /** An iteration skips a member from the moment it stops being one, even if it becomes one again. */
    function drop(eid: number) {
        const held = model.alive.get(eid);
        for (const { left, query } of visits) if (!held || !query.matches(held)) left.delete(eid);
    }

    function create() {
        const eid = model.free.pop() ?? model.next++;
        model.generations[eid] = (model.generations[eid] ?? 0) + 1;
        model.alive.set(eid, new Map());
        check("create takes the last freed eid, or the next", world.create(), eid);
        check("a reference names this life of the eid", world.ref(eid) as number, link(eid));
    }

    function add(eid: number, name: Name) {
        const held = model.alive.get(eid)!;
        const values: Values = {};
        for (const field of Object.keys(DEFAULTS[name]))
            if (draw(2)) values[field] = field === "link" ? pick(others())! : 1 + draw(9);
        const fresh = !held.has(name);
        const companion = fresh && name === "Needs" && !held.has("Base");
        held.set(name, {
            ...DEFAULTS[name],
            ...values,
            ...(values.link ? { link: link(values.link) } : {}),
        });
        if (companion) held.set("Base", { ...DEFAULTS.Base });
        busy.add(eid);
        const from = attempt(() => world.add(eid, COMPONENTS[name] as typeof Base, values));
        busy.delete(eid);
        if (companion) expected.push(`Base ${eid} true`);
        if (companion && from === `Base ${eid}`) held.delete(name);
        else if (fresh) expected.push(`${name} ${eid} true`);
    }

    function remove(eid: number, name: Name) {
        const held = model.alive.get(eid)!;
        if (held.has(name)) {
            leaving.set(`${name} ${eid}`, held.get(name)!);
            expected.push(`${name} ${eid} false`);
        }
        held.delete(name);
        busy.add(eid);
        attempt(() => world.remove(eid, COMPONENTS[name]));
        busy.delete(eid);
    }

    function destroy(eid: number) {
        const held = model.alive.get(eid)!;
        for (const [name, values] of held) {
            leaving.set(`${name} ${eid}`, values);
            expected.push(`${name} ${eid} false`);
        }
        held.clear();
        busy.add(eid);
        attempt(() => {
            world.destroy(eid);
        });
        busy.delete(eid);
        model.alive.delete(eid);
        model.free.push(eid);
        drop(eid);
    }

    function restore({ snapshot, model: saved, marks }: Image) {
        const before = model;
        model = structuredClone(saved);
        for (const [eid, held] of model.alive) {
            held.delete("Shown");
            const now = before.alive.get(eid)?.get("Shown");
            if (now && before.generations[eid] === model.generations[eid]) held.set("Shown", now);
        }
        for (const eid of new Set([...before.alive.keys(), ...model.alive.keys()]))
            for (const name of NAMES) {
                const present = model.alive.get(eid)?.has(name) ?? false;
                if (present !== (before.alive.get(eid)?.has(name) ?? false))
                    expected.push(`${name} ${eid} ${present}`);
            }
        restoring = true;
        attempt(() => world.restore(snapshot));
        restoring = false;
        for (const eid of before.alive.keys()) drop(eid);
        for (const { id, name, column } of fields) {
            if (name === "Shown") continue;
            const lost = marks.get(id)!.filter((word, i) => (word & ~column.dirty[i]) !== 0);
            check(`a restore keeps ${id}'s pending marks`, lost, []);
        }
    }

    const throwing = (eid: number, name: Name) => {
        threw = `${name} ${eid}`;
        throw new Error("observer");
    };
    const change = () => {
        const target = pick(others());
        const op = target === undefined ? 0 : draw(5);
        if (op === 0) create();
        else if (op === 1 || op === 2) destroy(target!);
        else if (op === 3) add(target!, pick(NAMES)!);
        else remove(target!, pick(NAMES)!);
    };

    for (let i = 0; i < steps; i++) {
        const op = pick(ORDER)!;
        const eid = pick(others());
        log.push(eid === undefined ? op : `${op} ${eid}`);
        const react = draw(4);
        reaction = undefined;
        if (react === 0) reaction = { after: draw(2), run: throwing };
        else if (react < 3 && op !== "restore") reaction = { after: draw(2), run: change };
        else if (op === "destroy")
            reaction = { after: draw(2), run: (dying) => world.destroy(dying) };

        if (op === "create") create();
        else if (op === "snapshot") {
            if (images.length === 3) images.splice(draw(3), 1);
            images.push({
                snapshot: world.snapshot(),
                model: structuredClone(model),
                marks: new Map(fields.map(({ id, column }) => [id, Array.from(column.dirty)])),
            });
        } else if (op === "restore") {
            const image = pick(images);
            if (image) restore(image);
        } else if (op === "tick") {
            latch();
            model.tick++;
            world.tick();
            consume();
        } else if (op === "find") {
            const query = pick(QUERIES)!;
            if (!found.includes(query)) found.push(query);
        } else if (op === "iterate") {
            const query = pick(found);
            if (!query || visits.length === 4) continue;
            const ascending = !visits.some((visit) => visit.query === query);
            const iterator = world.query(query.terms())[Symbol.iterator]();
            visits.push({ query, iterator, left: new Set(members(query)), ascending });
        } else if (op === "next") {
            const visit = pick(visits);
            if (!visit) continue;
            const { value, done } = visit.iterator.next();
            if (visit.left.size === 0) {
                check("an iteration ends once its members are visited", done, true);
                visits = visits.filter((other) => other !== visit);
                continue;
            }
            const want = [...visit.left].sort((a, b) => a - b);
            check(
                "an iteration visits each member it began with once, while it stays one",
                done ? "ended" : visit.ascending ? value : visit.left.has(value),
                visit.ascending ? want[0] : true,
            );
            visit.left.delete(value);
        } else if (op === "leave") {
            const visit = pick(visits);
            if (!visit) continue;
            visit.iterator.return!();
            visits = visits.filter((other) => other !== visit);
        } else if (eid === undefined) continue;
        else if (op === "add") add(eid, pick(NAMES)!);
        else if (op === "remove") remove(eid, pick(NAMES)!);
        else if (op === "destroy") destroy(eid);
        else if (op === "set") {
            const name = pick([...model.alive.get(eid)!.keys()]);
            if (!name) continue;
            const values = model.alive.get(eid)!.get(name)!;
            const field = pick(Object.keys(values))!;
            const value = field === "link" ? pick(others())! : draw(9);
            world.fieldStorage(COMPONENTS[name], field).set(eid, value);
            values[field] = field === "link" ? link(value) : value;
        } else {
            const name = pick(NAMES.filter((n) => !model.alive.get(eid)!.has(n)));
            if (!name) continue;
            const failing = {
                get [Object.keys(DEFAULTS[name]).at(-1)!](): number {
                    throw new Error("value");
                },
            };
            expect(() => world.add(eid, COMPONENTS[name] as typeof Base, failing)).toThrow("value");
            const held = model.alive.get(eid)!;
            held.set(name, {});
            drop(eid);
            held.delete(name);
        }

        check("each change notifies once", notified.sort(), expected.sort());
        notified = [];
        expected = [];
        leaving.clear();
        check(
            "the living are those created and not destroyed",
            [...world.entities()].sort((a, b) => a - b),
            [...model.alive.keys()].sort((a, b) => a - b),
        );
        check("the tick follows ticks and restores", world.time.fixedTick, model.tick);
        for (const { id, name, field, column } of fields)
            for (let eid = 1; eid < world.entityHighWater + 2; eid++) {
                const values = model.alive.get(eid)?.get(name);
                const has = world.has(eid, COMPONENTS[name]);
                const got = column.get(eid);
                const want = values ? shown(values)[field] : 0;
                if (has !== !!values || got !== want)
                    check(
                        `${id} of ${eid} is held and reads its value, or is not and reads zero`,
                        [has, got],
                        [!!values, want],
                    );
            }
        for (const { id, column } of fields) {
            const last = read.get(id)!;
            const now = column.column;
            for (let e = 0; e < now.length; e++)
                if (now[e] !== (last[e] ?? 0))
                    check(
                        `a changed ${id} of ${e} is marked for its consumer`,
                        [marked(column.dirty, e), column.changeTicks[e >>> 5] > readTick],
                        [true, true],
                    );
        }
        for (const query of found) {
            // Left unvisited half the time, so that its removals and additions build up.
            if (draw(2)) continue;
            const got = [...world.query(query.terms())];
            if (visits.some((visit) => visit.query === query)) got.sort((a, b) => a - b);
            check("a query holds its members, ascending", got, members(query));
        }
    }
    world.dispose();
}

test("every order of changes, observers, iterations and restores keeps a World's members, values and marks", () => {
    for (let seed = 1; seed <= 100; seed++) play(seed, 60);
});
