import { expect, test } from "bun:test";
import { component, Time, u32, World } from "../../engine";
import {
    IntentMessageKind,
    IntentSender,
    Replicate,
    ReplicationMessageKind,
    ReplicationReceiver,
    ReplicationSender,
    seededLink,
} from ".";
import { decodeIntent } from "./intent";

const Value = component("UpstreamTestValue", { value: u32 });
const faults = { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 };

test("a client stepped and flushed eight times per tick sends at most one acknowledgement, input and operation packet per tick", () => {
    const server = new World();
    const eid = server.create();
    server.add(eid, Value, { value: 0 });
    server.add(eid, Replicate);
    const link = seededLink(1, faults);
    const frames = new ReplicationSender(server, [Value], [new Map([[1, [Value]]])], 1, link.a);
    const client = new World();
    const receiver = new ReplicationReceiver(client, [Value], link.b);
    const intent = new IntentSender(link.b);
    const sent = { acks: 0, inputs: 0, records: 0 };
    const send = link.b.send.bind(link.b);
    link.b.send = (bytes) => {
        const kind = new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true);
        if (kind === ReplicationMessageKind.Acknowledgement) sent.acks++;
        if (kind === IntentMessageKind.Inputs) sent.inputs++;
        if (kind === IntentMessageKind.Records) sent.records++;
        send(bytes);
    };
    let records = 0;
    for (let tick = 0; tick < 120; tick++) {
        server.get(eid, Value)!.value = tick;
        frames.record(tick);
        frames.flush();
        Object.assign(sent, { acks: 0, inputs: 0, records: 0 });
        for (let frame = 0; frame < 8; frame++) {
            link.advance(((tick * 8 + frame) * Time.FIXED_DT * 1000) / 8);
            // One unresolved operation stays pending; the server never drains intents.
            if (tick === 10 && frame === 3) intent.record(tick, "operation", [1]);
            if (frame === 0) {
                intent.record(tick, "input", [tick]);
                intent.flush();
            }
            intent.flush(receiver.flush("latest"));
            client.step(Time.FIXED_DT / 8);
        }
        expect(sent.acks).toBeLessThanOrEqual(1);
        expect(sent.inputs).toBe(1);
        expect(sent.records).toBeLessThanOrEqual(1);
        records += sent.records;
    }
    expect(client.time.fixedTick).toBeGreaterThanOrEqual(119);
    expect(receiver.confirmed).toBe(119);
    expect(frames.acknowledged).toBeGreaterThanOrEqual(118);
    expect(records).toBe(120 - 10);
});

function _counting() {
    const link = seededLink(1, faults);
    const sent: number[][] = [];
    let drop = 0;
    const send = link.b.send.bind(link.b);
    link.b.send = (bytes) => {
        if (new DataView(bytes.buffer, bytes.byteOffset).getUint32(0, true) !== 4)
            return send(bytes);
        if (drop > 0) {
            drop--;
            return;
        }
        sent.push(decodeIntent(bytes).map((record) => record.id));
        send(bytes);
    };
    return { link, sent, dropNext: () => drop++, intent: new IntentSender(link.b) };
}
