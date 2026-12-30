import { expect, test } from "bun:test";
import { Time } from "../../engine";
import {
    decodeAccepted,
    decodeInputs,
    decodeIntent,
    encodeIntent,
    IntentMessageKind,
    IntentReceiver,
    type IntentRecord,
    IntentSender,
    type OperationRecord,
    type TickInput,
} from "./intent";
import { MAX_MESSAGE_BYTES, seededLink, seededRandom } from "./link";

const STEP = Time.FIXED_DT * 1000;
/** A value the game's rules refuse. */
const REFUSED = 13;

/** Plays one player's sender and receiver over a faulty link through `ticks` server ticks, comparing what the
 * server applies and answers, and what each packet carries, with the contract. */
function play(seed: number, ticks: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const pick = <T>(list: readonly T[]) => list[draw(list.length)]!;
    const log: string[] = [];
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-12).join(", ")}`).toEqual(want);
    };

    const faults = {
        ...pick([
            { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 },
            { minDelay: 5, maxDelay: 120, loss: 0.2, duplication: 0.3 },
            { minDelay: 40, maxDelay: 40, loss: 0.6, duplication: 0 },
        ]),
    };
    const link = seededLink(seed, faults);
    const maxAhead = pick([0, 3, 32]);
    const maxIdAhead = pick([1, 6, 2 * (maxAhead + 1)]);
    const sender = new IntentSender(link.b);
    const receiver = new IntentReceiver(link.a, maxAhead, maxIdAhead);

    let gaps = draw(2) === 0;
    let time = 0;
    let tick = 1;
    /** Every operation the player issued, by ID. */
    const issued = new Map<number, OperationRecord>();
    /** Those the player has not been told the fate of. */
    const unresolved = new Map<number, OperationRecord>();
    /** Each operation the server settled: the record it accepted, or none when it refused. */
    const settled = new Map<number, unknown>();
    /** Accepted records not yet folded into acknowledged state. */
    const live = new Map<number, OperationRecord>();
    let watermark = 0;
    let acknowledged = 0;
    const sampled = new Map<number, number[]>();
    let newestSample = -1;
    let inputDue = false;
    let due = -Infinity;
    /** Inputs the server may use, and the one it holds. */
    const eligible = new Map<number, TickInput>();
    let held: TickInput | undefined;
    let newestInput = -1;
    let age: number | undefined;

    const allowed = (record: IntentRecord) => record.values[0] !== REFUSED;
    const size = (record: OperationRecord) =>
        24 +
        8 * record.values.length +
        (record.text === undefined ? 0 : 2 + new TextEncoder().encode(record.text).length);

    function operate() {
        const values = Array.from({ length: pick([0, 1, 2, 150, 400]) }, () => draw(20));
        const text = pick([undefined, undefined, "", "é", "🐟".repeat(200)]);
        const at = Math.max(0, tick + draw(maxAhead + 8) - 4);
        const record = sender.record(at, "operation", values, text);
        check("IDs are consecutive", record.id, issued.size + 1);
        values.push(-1);
        const kept = structuredClone(record);
        issued.set(record.id, kept);
        unresolved.set(record.id, kept);
    }

    function sample() {
        const at = Math.max(newestSample, tick + draw(4) - 1);
        const values = Array.from({ length: pick([1, 1, 2, 300]) }, () => draw(20));
        sender.record(at, "input", values);
        if (at > newestSample) inputDue = true;
        newestSample = at;
        sampled.set(at, values.slice());
        values.push(-1);
        for (const key of sampled.keys()) if (key <= at - 4) sampled.delete(key);
    }

    /** The player's flush: what the server told it, then what it owes. */
    function flush() {
        const answers = link.b.receive();
        for (const bytes of answers) {
            const { records, watermark } = decodeAccepted(bytes);
            for (const { id } of records) unresolved.delete(id);
            for (const id of unresolved.keys()) if (id <= watermark) unresolved.delete(id);
        }
        const before = packets.length;
        const strange = new Uint8Array([9, 0, 0, 0]);
        check("another message is returned", sender.flush([...answers, strange]), [strange]);
        const want: unknown[] = [];
        if (inputDue) {
            const inputs = [...sampled].map(([tick, values]) => ({ tick, values }));
            const bytes = () => inputs.reduce((sum, r) => sum + 8 + 8 * r.values.length, 8);
            while (bytes() > MAX_MESSAGE_BYTES) inputs.shift();
            want.push(inputs);
            inputDue = false;
        }
        if (unresolved.size && time >= due) {
            const batch: OperationRecord[] = [];
            let total = 12;
            for (const record of unresolved.values()) {
                total += size(record);
                if (total > MAX_MESSAGE_BYTES) break;
                batch.push(record);
            }
            want.push(batch.map((record) => ({ ...record, lateness: 0 })));
            due = time - due < STEP ? due + STEP : time + STEP;
        }
        const sent = packets
            .slice(before)
            .map((bytes) =>
                bytes[0] === IntentMessageKind.Inputs ? decodeInputs(bytes) : decodeIntent(bytes),
            );
        check("a flush sends the new input and at most one batch a step", sent, want);
        check("unresolved operations are kept", [...sender.records.keys()], [...unresolved.keys()]);
        check("the last four ticks of input are kept", sender.inputs.size, sampled.size);
    }
    const packets: Uint8Array[] = [];
    const send = link.b.send;
    link.b.send = (bytes) => {
        packets.push(bytes);
        send(bytes);
    };

    /** The server's tick. A packet may arrive short of some operations, which leaves gaps, and in any order. */
    function serve() {
        const messages = link.a.receive().map((bytes) => {
            if (bytes[0] !== IntentMessageKind.Records || !gaps) return bytes;
            const records = decodeIntent(bytes).filter(() => draw(3) > 0);
            return encodeIntent(IntentMessageKind.Records, draw(2) ? records : records.reverse());
        });
        const strange = new Uint8Array([9, 0, 0, 0, 0, 0, 0, 0]);
        if (draw(4) === 0) messages.splice(draw(messages.length + 1), 0, strange);
        const extra = messages.includes(strange) ? [strange] : [];
        let operations = false;
        const hold = () => {
            for (const input of eligible.values())
                if (input.tick <= tick) {
                    if (!held || input.tick > held.tick) held = input;
                    eligible.delete(input.tick);
                }
        };
        hold();
        for (const bytes of messages) {
            if (bytes[0] === IntentMessageKind.Inputs) {
                for (const input of decodeInputs(bytes)) {
                    if (input.tick > tick + maxAhead || !allowed({ ...input, kind: "input" }))
                        continue;
                    newestInput = Math.max(newestInput, input.tick);
                    // A tick already simulated keeps what it was given.
                    if (input.tick > tick || input.tick === tick) eligible.set(input.tick, input);
                    if (input.tick === tick && held?.tick === tick) held = input;
                    else if (input.tick < tick && (!held || input.tick > held.tick)) held = input;
                    hold();
                }
            } else if (bytes[0] === IntentMessageKind.Records) {
                operations = true;
                for (const { id } of decodeIntent(bytes)) {
                    if (settled.has(id) || id > watermark + maxIdAhead) continue;
                    const record = issued.get(id)!;
                    const accepted =
                        record.tick <= tick + maxAhead && allowed(record)
                            ? {
                                  ...record,
                                  tick: Math.max(tick, record.tick),
                                  lateness: Math.max(0, tick - record.tick),
                                  slack: Math.max(0, record.tick - tick),
                              }
                            : undefined;
                    settled.set(id, accepted);
                    if (accepted) live.set(id, accepted);
                    while (settled.has(watermark + 1)) watermark++;
                }
            }
        }
        const answers: Uint8Array[] = [];
        const reply = link.a.send;
        link.a.send = (bytes) => {
            answers.push(bytes);
            reply(bytes);
        };
        check(
            "the server returns what is not intent",
            receiver.receive(messages, tick, allowed),
            extra,
        );
        link.a.send = reply;
        check("operations settle once", [...receiver.records], [...live]);
        check(
            "the answer carries the accepted records and every ID settled in order",
            answers.map((bytes) => decodeAccepted(bytes)),
            operations || live.size || watermark
                ? [{ records: [...live.values()], watermark }]
                : [],
        );
        const input = receiver.inputAt(tick);
        check("a tick uses the newest input received for it or before", input, held);
        check(
            "the server keeps future inputs and the held one",
            receiver.inputs.size,
            eligible.size + (held ? 1 : 0),
        );
        if (newestInput >= 0) age = ((age ?? 0) * 7 + tick - newestInput) / 8;
        check("command age smooths once a tick", receiver.commandAge(tick), age);
        check("command age smooths once a tick", receiver.commandAge(tick), age);
        if (draw(3) === 0) {
            acknowledged = Math.max(acknowledged, tick - draw(6));
            receiver.prune(acknowledged);
            for (const [id, record] of live)
                if (id <= watermark && record.tick <= acknowledged) live.delete(id);
            check("folded records retire", [...receiver.records.keys()], [...live.keys()]);
        }
    }

    function advance(ms: number) {
        time += ms;
        link.advance(time);
    }

    for (let i = 0; i < ticks; i++) {
        for (let n = draw(5) - 2; n > 0; n--) {
            log.push("operate");
            operate();
        }
        for (let n = draw(3); n > 0; n--) {
            log.push("sample");
            sample();
        }
        for (let n = draw(3); n > 0; n--) {
            log.push("flush");
            flush();
            advance(pick([0, STEP / 3, STEP]));
        }
        log.push("serve");
        serve();
        tick += pick([1, 1, 1, 2, 9]);
    }
    // With the losses over, every operation settles.
    faults.loss = 0;
    gaps = false;
    for (let i = 0; unresolved.size && i < 400; i++) {
        advance(STEP * 2);
        flush();
        serve();
        tick++;
    }
    check("every operation settles", unresolved.size, 0);
}

test("every order of samples, operations, losses and repeats settles each once and holds the newest input", () => {
    for (let seed = 1; seed <= 40; seed++) play(seed, 40);
});
