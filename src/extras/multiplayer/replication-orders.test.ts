import { expect, test } from "bun:test";
import {
    type Component,
    component,
    entity,
    type FieldType,
    f16,
    f32,
    text,
    u32,
    vec3,
    vec4,
    World,
} from "../../engine";
import {
    type AcceptedIntent,
    type Connection,
    decodeServerMessage,
    Replicate,
    ReplicationMessageKind,
    ReplicationReceiver,
    ReplicationSender,
    seededLink,
} from ".";
import { seededRandom } from "./link";

const Marker = component("ReplicationOrdersMarker", {});
const Body = component("ReplicationOrdersBody", { place: vec3, turn: f16, count: u32 });
const Link = component("ReplicationOrdersLink", { target: entity, label: text(8) });
/** 36 lanes, so its lane bits take a second word. */
const Wide = component(
    "ReplicationOrdersWide",
    Object.fromEntries(Array.from({ length: 9 }, (_, i) => [`w${i}`, vec4])),
);
const Secret = component("ReplicationOrdersSecret", { value: f32 });
const HELD = [Marker, Body, Link, Wide, Secret];
const SCHEMA: Component[] = [Marker, Body, Link, Wide, Secret];
const LAYOUT: FieldType[][] = [
    [],
    [vec3, vec3, vec3, f16, u32],
    [u32, Link.label],
    Array<FieldType>(36).fill(vec4),
    [f32],
];
const RECIPIENT = 1;
/** What the recipient sees of an entity by its rule. The last two disclose nothing to it. */
const DISCLOSED: (Component[] | undefined)[] = [
    [Marker, Body, Link, Wide],
    [Link, Body],
    [Marker],
    undefined,
    undefined,
];
const RULES = [
    new Map([[RECIPIENT, DISCLOSED[0]!]]),
    new Map([
        [RECIPIENT, DISCLOSED[1]!],
        [2, SCHEMA],
    ]),
    new Map([[RECIPIENT, DISCLOSED[2]!]]),
    new Map([[2, SCHEMA]]),
];
const NUMBERS = [0, -0, 1.5, -2, Number.NaN, 1024];
const LABELS = ["", "a", "é", "🐟🐟", "\0"];
const ORDER = [
    ...["create", "create", "destroy", "add", "add", "add", "remove", "set", "set", "set"],
    ...["link", "link", "rule", "hide", "show"],
];
/** Ticks past the confirmed one that an acknowledgement reports. */
const WINDOW = 32;

/** A component's lanes. A reference is the wire ID it names. */
type Row = Map<number, (number | string)[]>;
type State = Map<number, Row>;

/** Plays one sender and receiver over a faulty link through `steps` server ticks, comparing the replica at
 * every tick it confirms, each frame's lanes and each acknowledgement with what they should be. */
function play(seed: number, steps: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const pick = <T>(list: readonly T[]): T | undefined => list[draw(Math.max(list.length, 1))];
    const log: string[] = [];
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-12).join(", ")}`).toEqual(want);
    };
    const same = (what: string, got: State, want: State) => {
        const list = (state: State) =>
            [...state]
                .sort(([a], [b]) => a - b)
                .map(([id, row]) => [id, [...row].sort(([a], [b]) => a - b)]);
        const text = (state: State) =>
            JSON.stringify(list(state), (_, v) =>
                typeof v === "number" && !(v || Object.is(v, 0))
                    ? `${Object.is(v, -0) ? "-0" : v}`
                    : v,
            );
        if (text(got) !== text(want)) check(what, text(got), text(want));
    };

    const server = new World();
    const client = new World();
    for (let i = draw(6); i > 0; i--) client.create();
    const local = [...client.query([])].length;
    const alive = () => [...server.query([])];

    const lanes = (world: World, eid: number, c: Component, id: (eid: number) => number) =>
        Object.entries(world.get(eid, c)! as Record<string, unknown>).flatMap(([name, value]) =>
            name === "target" ? [id(value as number)] : (value as number[] | number | string),
        ) as (number | string)[];

    function change(op: string) {
        const eid = pick(alive());
        if (op === "create") {
            if (alive().length > 6) return;
            const next = server.create();
            for (const c of HELD) if (draw(2)) server.add(next, c);
            if (draw(4)) server.add(next, Replicate, { rule: draw(DISCLOSED.length) });
        } else if (eid === undefined) return;
        else if (op === "destroy") server.destroy(eid);
        else if (op === "hide") server.remove(eid, Replicate);
        else if (op === "show") server.add(eid, Replicate, { rule: draw(DISCLOSED.length) });
        else if (op === "rule") {
            if (server.has(eid, Replicate))
                server.storage(Replicate).rule.set(eid, draw(DISCLOSED.length));
        } else if (op === "link") {
            if (server.has(eid, Link)) {
                server.storage(Link).target.set(eid, pick([0, ...alive()])!);
                server.storage(Link).label.set(eid, pick(LABELS)!);
            }
        } else {
            const c = pick(HELD)!;
            if (op === "add") {
                if (!server.has(eid, c)) server.add(eid, c);
            } else if (op === "remove") server.remove(eid, c);
            else if (server.has(eid, Body) && draw(2)) {
                const body = server.storage(Body);
                if (draw(2)) body.place.set(eid, pick(NUMBERS)!, pick(NUMBERS)!, pick(NUMBERS)!);
                else body.turn.set(eid, pick(NUMBERS)!);
                if (draw(2)) body.count.set(eid, draw(3) ? draw(4) : 0xffffffff);
            } else if (server.has(eid, Wide)) {
                const field = server.storage(Wide)[`w${draw(9)}`]!;
                field.set(eid, pick(NUMBERS)!, pick(NUMBERS)!, 0, pick(NUMBERS)!);
            } else if (server.has(eid, Secret)) server.storage(Secret).value.set(eid, draw(9));
        }
    }

    const mode = draw(2) ? "all" : "latest";
    const sparse = draw(3) === 0;
    let clock = 0;
    let generation = 0;
    let link!: ReturnType<typeof seededLink>;
    let faults!: Parameters<typeof seededLink>[1];
    let sender!: ReplicationSender;
    /** What the server disclosed at each recorded tick, by wire ID. */
    let states!: Map<number, State>;
    let sentIntents!: Map<number, AcceptedIntent[]>;
    let ages!: [number, number][];
    let ids!: Map<number, number>;
    let first!: number;
    let recorded!: number[];
    let confirmed!: number;
    /** Ticks past the confirmed one the client holds. */
    let waiting!: Set<number>;
    let hasImage!: boolean;
    let sentFrames!: Set<number>;
    /** Frames an acknowledgement the sender has read reports the client to hold. */
    let reported!: Set<number>;
    let ackTick = -1;
    let acks: Uint8Array[] = [];
    let ticked = false;

    /** The link's client end, whose stream a reconnect replaces. */
    const connection: Connection = {
        get generation() {
            return generation;
        },
        close() {
            check("no valid stream closes", "closed", "open");
        },
        send(bytes) {
            acks.push(bytes);
            link.b.send(bytes);
        },
        receive() {
            const messages = link.b.receive();
            arrived = messages;
            return messages;
        },
    };
    let arrived: Uint8Array[] = [];
    const word = (bytes: Uint8Array, at: number) =>
        new DataView(bytes.buffer, bytes.byteOffset).getUint32(at * 4, true);

    function connect() {
        generation++;
        clock += 100;
        faults = pick([
            { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 },
            { minDelay: 2, maxDelay: 2, loss: 0.1, duplication: 0 },
            { minDelay: 1, maxDelay: 9, loss: 0.2, duplication: 0.3 },
            { minDelay: 0, maxDelay: 30, loss: 0.5, duplication: 0.1 },
        ])!;
        faults = { ...faults };
        link = seededLink(seed + generation, faults);
        link.advance(clock);
        states = new Map();
        sentIntents = new Map();
        ages = [];
        ids = new Map();
        recorded = [];
        confirmed = -1;
        waiting = new Set();
        hasImage = false;
        sentFrames = new Set();
        reported = new Set();
        ackTick = -1;
        first = clock;
        sender = new ReplicationSender(server, SCHEMA, RULES, RECIPIENT, {
            close() {},
            send(bytes) {
                const tick = word(bytes, 2);
                check(
                    "a frame the client is known to hold is not resent",
                    reported.has(tick),
                    false,
                );
                if (!sentFrames.has(tick)) checkFrame(bytes, tick);
                sentFrames.add(tick);
                link.a.send(bytes);
            },
            receive() {
                const messages = link.a.receive();
                for (const bytes of messages) {
                    const tick = word(bytes, 1);
                    const held = word(bytes, 2);
                    for (const sent of recorded) {
                        const offset = sent - tick - 1;
                        if (offset < 0 || (offset < WINDOW && (held >>> offset) & 1))
                            reported.add(sent);
                    }
                }
                return messages;
            },
        });
    }

    /** What the recipient should see now. A wire ID is given at an entity's first disclosure and kept. */
    function disclosed(): State {
        const seen = [...server.query([Replicate])].flatMap((eid) => {
            const components = DISCLOSED[server.storage(Replicate).rule.get(eid)];
            return components ? [{ eid, components }] : [];
        });
        for (const { eid } of seen) {
            const ref = server.ref(eid);
            if (!ids.has(ref)) ids.set(ref, ids.size + 1);
        }
        const visible = new Map(seen.map(({ eid }) => [eid, ids.get(server.ref(eid))!]));
        return new Map(
            seen.map(({ eid, components }) => [
                visible.get(eid)!,
                new Map(
                    components
                        .filter((c) => server.has(eid, c))
                        .map((c) => [
                            SCHEMA.indexOf(c),
                            lanes(server, eid, c, (target) => visible.get(target) ?? 0),
                        ]),
                ),
            ]),
        );
    }

    function record() {
        const state = disclosed();
        const operation = (tick: number): AcceptedIntent => ({
            id: tick + 1,
            tick,
            kind: "operation",
            values: [clock],
            lateness: 0,
        });
        const intents = Array.from({ length: draw(3) }, (_, i) => operation(clock - 1 + i));
        const age = draw(3) ? draw(4096) / 256 - 8 : undefined;
        states.set(clock, state);
        sentIntents.set(
            clock,
            intents.filter((intent) => intent.tick <= clock),
        );
        if (age !== undefined) ages.push([clock, age]);
        recorded.push(clock);
        sender.record(clock, intents, age);
    }

    /** A frame carries exactly what differs from the state it names as its base. */
    function checkFrame(bytes: Uint8Array, tick: number) {
        const frame = decodeServerMessage(bytes, LAYOUT)!;
        if (!("changes" in frame)) return check("a frame decodes", frame, "a frame");
        check("only the first frame is an image", frame.image, tick === first);
        check(
            "a frame names the one before it",
            frame.previous,
            frame.image ? tick : recorded[recorded.indexOf(tick) - 1],
        );
        const base: State = frame.image ? new Map() : states.get(frame.base)!;
        const state = states.get(tick)!;
        const wanted: string[] = [];
        for (const id of base.keys()) if (!state.has(id)) wanted.push(`-${id}`);
        for (const [id, row] of state) {
            const before = base.get(id);
            if (!before) wanted.push(`+${id}`);
            for (const c of before?.keys() ?? []) if (!row.has(c)) wanted.push(`${id} -${c}`);
            for (const [c, values] of row) {
                const old = before?.get(c);
                if (!old) wanted.push(`${id} +${c}`);
                for (const [lane, value] of values.entries())
                    if (!old || !Object.is(value, old[lane])) wanted.push(`${id} ${c}.${lane}`);
            }
        }
        const got: string[] = [];
        for (const [id, row] of frame.changes) {
            if (!row) {
                got.push(`-${id}`);
                continue;
            }
            const before = base.get(id);
            if (!before) got.push(`+${id}`);
            else if (!row.size) got.push(`${id} unchanged`);
            for (const [c, values] of row) {
                if (!values) {
                    got.push(`${id} -${c}`);
                    continue;
                }
                if (!before?.has(c)) got.push(`${id} +${c}`);
                for (const lane of values.keys())
                    if (lane in values) got.push(`${id} ${c}.${lane}`);
            }
        }
        check("a frame carries what changed since its base", got.sort(), wanted.sort());
    }

    function replica(): State {
        const wire = new Map([...receiver.entities].map(([id, eid]) => [eid, id]));
        return new Map(
            [...receiver.entities].map(([id, eid]) => [
                id,
                new Map(
                    SCHEMA.flatMap((c, index) =>
                        client.has(eid, c)
                            ? [
                                  [
                                      index,
                                      lanes(client, eid, c, (target) => wire.get(target) ?? 0),
                                  ] as const,
                              ]
                            : [],
                    ),
                ),
            ]),
        );
    }

    const receiver = new ReplicationReceiver(
        client,
        SCHEMA,
        connection,
        (tick) => {
            check("ticks confirm in order", tick, recorded[recorded.indexOf(confirmed) + 1]);
            confirmed = tick;
            check("a confirmed tick is the applied one", receiver.confirmed, tick);
            same("the replica holds what was disclosed", replica(), states.get(tick)!);
            check(
                "the replica's World holds no other entity",
                [...client.query([])].length,
                local + states.get(tick)!.size,
            );
        },
        (tick, _rows, intents, apply, preceding) => {
            for (const state of preceding) {
                check("intents reach their tick", state.intents, sentIntents.get(state.tick));
                state.apply();
            }
            check("intents reach their tick", intents, sentIntents.get(tick));
            apply();
        },
    );
    receiver.onCommandAge = (tick, age) =>
        check("command age arrives once a tick, in order", [tick, age], ages.shift());

    function drain() {
        acks = [];
        const before = confirmed;
        check("no message is left over", receiver.flush(mode), []);
        let repeated = false;
        for (const bytes of arrived) {
            const tick = word(bytes, 2);
            if (word(bytes, 0) === ReplicationMessageKind.Image) hasImage = true;
            if (tick <= before) repeated = true;
            else waiting.add(tick);
        }
        if (hasImage) {
            let next = confirmed < 0 ? first : confirmed;
            check("an arrived image confirms", confirmed >= first, true);
            for (const tick of waiting) if (tick <= confirmed) waiting.delete(tick);
            next = recorded[recorded.indexOf(confirmed) + 1] ?? -1;
            check("every frame in order confirms", waiting.has(next), false);
        } else
            for (const tick of [...waiting].sort((a, b) => a - b).slice(WINDOW))
                waiting.delete(tick);
        const tick = client.time.fixedTick;
        const due =
            confirmed >= 0 &&
            (tick !== ackTick || (arrived.length > 0 && (!ticked || repeated || waiting.size > 0)));
        if (due) ackTick = tick;
        let held = 0;
        for (const tick of waiting)
            if (tick - confirmed <= WINDOW) held |= 1 << (tick - confirmed - 1);
        check(
            "an acknowledgement reports what is confirmed and what is held",
            acks.map((bytes) => [bytes.length, word(bytes, 0), word(bytes, 1), word(bytes, 2)]),
            due ? [[12, ReplicationMessageKind.Acknowledgement, confirmed, held >>> 0]] : [],
        );
    }

    function flush() {
        const before = sender.acknowledged;
        check("the sender returns no acknowledgement", sender.flush(clock), []);
        const { _pending, _bases } = sender as unknown as {
            _pending: Map<number, { base: number }>;
            _bases: Map<number, unknown>;
        };
        const named = new Set([..._pending.values()].map((frame) => frame.base));
        check(
            "the sender keeps only the states a pending frame names and the acknowledged one",
            [..._bases.keys()].filter((tick) => !named.has(tick) && tick !== sender.acknowledged),
            [],
        );
        check("every recorded frame is sent at once", sentFrames.size, recorded.length);
        check(
            "the acknowledged tick only advances, to one the client confirmed",
            before <= sender.acknowledged && sender.acknowledged <= confirmed,
            true,
        );
    }

    /** With the losses over, every tick confirms and the sender falls silent. */
    function settle() {
        faults.loss = 0;
        for (let i = 0; i < 6; i++) {
            clock += 4000;
            link.advance(clock);
            flush();
            clock += 40;
            link.advance(clock);
            client.tick();
            ticked = true;
            drain();
            clock += 40;
            link.advance(clock);
            flush();
        }
        check("every recorded tick confirms", confirmed, recorded.at(-1));
        check("the sender learns of it", sender.acknowledged, recorded.at(-1));
        check("every command age arrived", ages, []);
    }

    connect();
    for (let i = 0; i < steps; i++) {
        clock++;
        link.advance(clock);
        for (let n = draw(4); n > 0; n--) {
            const op = pick(ORDER)!;
            log.push(op);
            change(op);
        }
        if (!recorded.length) first = clock;
        if (!recorded.length || !sparse || draw(3) === 0) record();
        flush();
        if (draw(4)) drain();
        if (draw(5) > 1) {
            client.tick();
            ticked = true;
        }
        if (draw(40) === 0) {
            log.push("reconnect");
            if (draw(2)) settle();
            connect();
        }
    }
    if (recorded.length) settle();
    server.dispose();
    client.dispose();
}

test("every order of changes, losses and reconnects confirms what each tick disclosed", () => {
    // scripts/multiplayer-search.oracle.ts starts from seeds of its own.
    const first = Number(process.env.SHALLOT_MULTIPLAYER_SEED ?? 1);
    for (let i = 0; i < 60; i++) play(first + i, 60);
});
