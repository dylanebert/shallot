import { expect, test } from "bun:test";
import { readRenderGlobalTransform, VisualCorrection } from "../../core/rendering";
import { GlobalTransform } from "../../core/transform";
import { component, createApp, type Plugin, Time, u32, type World } from "../../engine";
import { StandardPhysicsPlugin } from "../../standard/physics";
import {
    type AcceptedIntent,
    ClientPrediction,
    type InputRecord,
    IntentReceiver,
    IntentSender,
    InterpolationTarget,
    type OperationRecord,
    PredictionPlugin,
    PredictionTarget,
    Replicate,
    ReplicationSender,
    seededLink,
} from ".";
import { decodeAccepted, isAccepted } from "./intent";
import type { Connection } from "./link";
import { seededRandom } from "./link";

const Pawn = component("PredictionOrdersPawn", { state: u32 });
const Drone = component("PredictionOrdersDrone", { state: u32 });
const SCHEMA = [Pawn, Drone, GlobalTransform];
const RULES = [new Map([[1, SCHEMA]])];
/** A value the game's rules refuse. */
const REFUSED = 7;

/** Prediction of a game without physics, whose snapshots would take most of the time. */
const Prediction: Plugin = {
    ...PredictionPlugin,
    dependencies: PredictionPlugin.dependencies!.filter(
        (plugin) => plugin !== StandardPhysicsPlugin,
    ),
};

/** The game's rule for one tick, whose result depends on the order of everything it has folded in. */
function fold(state: number, tick: number, operations: readonly OperationRecord[], input?: number) {
    let next = Math.imul(state ^ (tick + 1), 0x01000193) + (input ?? 99);
    for (const { tick: at, id, values } of operations)
        if (at === tick) next = Math.imul(next, 31) + id * 16 + values[0]!;
    return next >>> 0;
}

/** Moves a pawn a tick on, and with it where it is drawn. */
function move(
    world: World,
    eid: number,
    tick: number,
    operations: readonly OperationRecord[],
    input?: number,
) {
    const field = world.storage(Pawn).state;
    const state = fold(field.get(eid), tick, operations, input);
    field.set(eid, state);
    world.storage(GlobalTransform).translation.set(eid, state % 16, (state >>> 4) % 16, 0);
}

const read = (world: World, c: typeof Pawn | typeof Drone) =>
    [...world.query([c])].map((eid) => world.storage(c).state.get(eid));

/** Plays one server and one predicting client over a faulty link through `frames` client frames, comparing what the
 * client shows after each with the newest confirmed state, replayed by hand to the client's tick. */
async function play(seed: number, frames: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const pick = <T>(list: readonly T[]) => list[draw(list.length)]!;
    const log: string[] = [];
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-12).join(", ")}`).toEqual(want);
    };
    const maxAhead = pick([0, 1, 4, 32]);
    const faults = {
        ...pick([
            { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 },
            { minDelay: 40, maxDelay: 40, loss: 0, duplication: 0 },
            { minDelay: 10, maxDelay: 120, loss: 0.2, duplication: 0.2 },
        ]),
    };

    const app = await createApp({ defaults: false, plugins: [] });
    const local = await createApp({ defaults: false, plugins: [Prediction] });
    const server = app.world;
    const client = local.world;
    for (let i = draw(4); i > 0; i--) client.create();
    for (const c of [Pawn, Drone]) {
        const eid = server.create();
        server.add(eid, c);
        if (c === Pawn) server.add(eid, GlobalTransform);
        server.add(eid, Replicate);
    }
    const [pawn] = server.query([Pawn]);
    const [drone] = server.query([Drone]);

    let time = 0;
    let generation = 0;
    let link = seededLink(seed, faults);
    let frameSender = new ReplicationSender(server, SCHEMA, RULES, 1, link.a);
    /** The seat outlives its stream. */
    const seat: Connection = {
        close() {},
        send: (bytes) => link.a.send(bytes),
        receive: () => link.a.receive(),
    };
    const intents = new IntentReceiver(seat);
    const states = new Map<number, { pawn: number; drone: number; accepted: AcceptedIntent[] }>();

    let answers: ReturnType<typeof decodeAccepted>[] = [];
    const connection: Connection = {
        get generation() {
            return generation;
        },
        close() {
            check("no valid stream closes", "closed", "open");
        },
        send: (bytes) => link.b.send(bytes),
        receive() {
            const messages = link.b.receive();
            answers = messages.filter(isAccepted).map(decodeAccepted);
            return messages;
        },
    };
    const input = new IntentSender(connection);

    /** Local samples by tick, and what the client knows of each operation. */
    const samples = new Map<number, number>();
    const known = new Map<number, OperationRecord & { accepted: boolean }>();
    let resolved = 0;
    let confirmed = client.time.fixedTick;
    /** Whether the client has shown a server state. */
    let met = false;
    /** The client may compose the pawn itself, before the server's first state. */
    const composed = draw(2) ? client.create() : undefined;
    if (composed !== undefined)
        for (const c of [Pawn, GlobalTransform, PredictionTarget]) client.add(composed, c);
    let shown = { tick: confirmed, state: composed === undefined ? undefined : 0 };
    let sampled: number[] = [];
    let observed: number[] = [];
    let ran: number[] = [];
    const delivered: number[] = [];

    const prediction = new ClientPrediction(
        client,
        SCHEMA,
        connection,
        (_world, entities) => entities.get(1),
        (world, tick, operations, held) => {
            for (const [i, record] of operations.entries()) {
                check("operations come no earlier than their tick", record.tick <= tick, true);
                const last = operations[i - 1];
                if (last)
                    check(
                        "operations come by tick, then ID",
                        last.tick < record.tick ||
                            (last.tick === record.tick && last.id < record.id),
                        true,
                    );
            }
            for (const eid of world.query([Pawn]))
                move(world, eid, tick, operations, held?.values[0]);
        },
        (world, outputs, isConfirmed) => {
            const tick = world.time.fixedTick;
            if (isConfirmed) {
                observed.push(tick);
                check(
                    "a confirmed tick shows the server's state",
                    [read(world, Pawn), read(world, Drone)],
                    [[states.get(tick)!.pawn], [states.get(tick)!.drone]],
                );
                return;
            }
            ran.push(tick);
            outputs.deliver(tick, "tick", () => delivered.push(tick));
        },
        maxAhead,
    );
    if (composed !== undefined) prediction.receiver.entities.set(1, composed);
    prediction.sampleInput = (tick): InputRecord | undefined => {
        sampled.push(tick);
        if (draw(4) === 0) return;
        const value = draw(50);
        samples.set(tick, value);
        return input.record(tick, "input", [value]);
    };
    prediction.onMessages = (messages) => {
        check("only answers to intent are routed", input.flush(messages), []);
    };

    function learn(records: readonly AcceptedIntent[], watermark = 0) {
        resolved = Math.max(resolved, watermark);
        for (const record of records) known.set(record.id, { ...record, accepted: true });
        for (const [id, record] of known) if (!record.accepted && id <= resolved) known.delete(id);
    }

    /** Ticks what is shown on to `to`, with what the client knows. */
    function replay(to: number) {
        while (shown.tick < to) {
            const tick = ++shown.tick;
            if (shown.state === undefined) continue;
            let newest = -1;
            for (const at of samples.keys()) if (at <= tick && at > newest) newest = at;
            const operations = [...known.values()].sort((a, b) => a.id - b.id);
            shown.state = fold(shown.state, tick, operations, samples.get(newest));
        }
    }

    function serve() {
        server.tick();
        const tick = server.time.fixedTick;
        intents.receive(
            frameSender.flush(tick),
            tick,
            (record) => record.values[0] !== REFUSED || record.kind === "input",
        );
        const accepted = [...intents.records.values()].map((record) => structuredClone(record));
        const field = server.storage(Pawn).state;
        const operations = accepted.toSorted((a, b) => a.id - b.id);
        move(server, pawn!, tick, operations, intents.inputAt(tick)?.values[0]);
        server.storage(Drone).state.set(drone!, draw(1000));
        states.set(tick, {
            pawn: field.get(pawn!),
            drone: server.storage(Drone).state.get(drone!),
            accepted: accepted.filter((record) => record.tick <= tick),
        });
        frameSender.record(tick, accepted, intents.commandAge(tick));
        frameSender.flush(tick);
        if (draw(3)) intents.prune(frameSender.acknowledged);
    }

    function pose() {
        const [eid] = client.query([Pawn, GlobalTransform]);
        if (eid === undefined) return;
        const out = new Float32Array(12);
        readRenderGlobalTransform(client, eid, out);
        return out;
    }

    /** Ticks behind the confirmed one that recovery and output delivery still hold. */
    const kept = () => {
        const { _history, outputs } = prediction as unknown as {
            _history: Map<number, unknown>;
            outputs: { _delivered: Map<number, unknown> };
        };
        return [..._history.keys(), ...outputs._delivered.keys()].filter(
            (tick) => tick < confirmed,
        );
    };

    function frame(delta: number) {
        const head = client.time.fixedTick;
        sampled = [];
        observed = [];
        ran = [];
        answers = [];
        const held = head === confirmed + maxAhead ? client.time.fixedAlpha : undefined;
        const drawn = pose();
        client.step(delta);
        const now = client.time.fixedTick;
        const next = pose();
        if (delta === 0 && drawn && next && met)
            for (let i = 0; i < 3; i++)
                check(
                    "a correction moves nothing at once",
                    Math.abs(drawn[i]! - next[i]!) < 1e-3,
                    true,
                );
        const last = observed.at(-1);
        if (last !== undefined && !met)
            check("the first state is drawn as it is", [...client.query([VisualCorrection])], []);
        if (last === undefined && held !== undefined)
            check(
                "a held clock keeps its fraction",
                Math.abs(client.time.fixedAlpha - held) < 1e-6,
                true,
            );
        if (last !== undefined) {
            const first = [...states.keys()].find((tick) => tick > confirmed || !met)!;
            if (!jumped)
                check(
                    "every server tick is observed once, in order",
                    observed,
                    Array.from({ length: last - first + 1 }, (_, i) => first + i),
                );
            jumped = false;
            for (const tick of observed) learn(states.get(tick)!.accepted);
            confirmed = last;
            met = true;
            shown = { tick: last, state: states.get(last)!.pawn };
            replay(head);
            for (const [id, record] of known)
                if (record.accepted && record.tick <= confirmed) known.delete(id);
        }
        const from = Math.max(head, last ?? head);
        for (const { records, watermark } of answers) learn(records, watermark);
        for (const [id, record] of known)
            if (record.accepted && record.tick <= confirmed) known.delete(id);
        replay(now);
        const range = (from: number, to: number) =>
            Array.from({ length: Math.max(0, to - from) }, (_, i) => from + 1 + i);
        check("each predicted tick samples input once, no replay does", sampled, range(from, now));
        check("a confirmation replays to the shown tick once", ran, [
            ...(last === undefined ? [] : range(last, head)),
            ...range(from, now),
        ]);
        check(
            "the client shows what it replays to",
            read(client, Pawn),
            [shown.state].filter((s) => s !== undefined),
        );
        check("prediction stops at its bound", now <= Math.max(confirmed + maxAhead, from), true);
        check(
            "the client keeps the operations it has not folded",
            [...prediction.records.keys()].sort((a, b) => a - b),
            [...known.keys()].sort((a, b) => a - b),
        );
        check("nothing behind the confirmed tick is kept", kept(), []);
        check("a tick's output is delivered once", delivered.length, new Set(delivered).size);
        check("input history stays bounded", prediction.inputs.size <= maxAhead + 2, true);
        const { scale } = client.time;
        check("the clock runs at 0.8 to 1.5", scale >= 0.8 && scale <= 1.5, true);
        check(
            "only what is not the player's own interpolates",
            [...client.query([InterpolationTarget])],
            [...client.query([Drone])],
        );
    }
    let jumped = false;

    try {
        for (let i = 0; i < frames; i++) {
            const op = pick([
                "serve",
                "serve",
                "serve",
                "operate",
                "frame",
                "frame",
                "frame",
                "frame",
                "stall",
                "reconnect",
            ]);
            if (op === "reconnect" && draw(6)) continue;
            log.push(op);
            if (op === "serve") serve();
            else if (op === "operate") {
                const at = client.time.fixedTick + 1 + draw(4);
                const record = input.record(at, "operation", [draw(10)]);
                known.set(record.id, { ...structuredClone(record), accepted: false });
                prediction.accept([record]);
            } else if (op === "frame") frame(pick([0, 0.4, 1, 1, 2, 4]) * Time.FIXED_DT);
            else if (op === "stall") for (let n = draw(9); n > 0; n--) frame(Time.FIXED_DT);
            else {
                generation++;
                link = seededLink(seed + generation, faults);
                frameSender = new ReplicationSender(server, SCHEMA, RULES, 1, link.a);
                jumped = true;
            }
            time += Time.FIXED_DT * 500;
            link.advance(time);
        }
    } finally {
        app.dispose();
        local.dispose();
    }
}

test("every order of server ticks, frames, losses and operations shows the confirmed state replayed to the client's tick", async () => {
    for (let seed = 1; seed <= 20; seed++) await play(seed, 150);
});
