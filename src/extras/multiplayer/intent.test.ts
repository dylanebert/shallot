import { expect, test } from "bun:test";
import { component, u32, World } from "../../engine";
import {
    ClientPrediction,
    contactOutputKey,
    FixedOutputs,
    type IntentRecord,
    PredictionTarget,
    Replicate,
    ReplicationSender,
    seededLink,
} from ".";

const faults = { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 };

test("the local avatar's default prediction follows its wire identity, not the server's eid", () => {
    const Value = component("PredictionIdentityValue", { value: u32 });
    const server = new World(),
        client = new World();
    try {
        const avatar = server.create();
        server.add(avatar, Value);
        server.add(avatar, Replicate);
        for (let i = 0; i < 7; i++) client.create();
        const link = seededLink(1, faults);
        const sender = new ReplicationSender(server, [Value], [new Map([[1, [Value]]])], 1, link.a);
        const prediction = new ClientPrediction(
            client,
            [Value],
            link.b,
            (_world, entities) => entities.get(1),
            () => {},
        );
        sender.record(7);
        sender.flush();
        prediction.receiver.flush();
        const eid = prediction.receiver.entities.get(1)!;
        expect(eid).not.toBe(avatar);
        expect(client.time.fixedTick).toBe(7);
        expect(prediction.predicted(eid)).toBe(true);
        client.storage(PredictionTarget).enabled.set(eid, 0);
        expect(prediction.predicted(eid)).toBe(false);
        const record: IntentRecord = { id: 1, tick: 2, kind: "operation", values: [1] };
        prediction.accept([{ ...record, tick: 9, lateness: 7 }]);
        prediction.accept([record]);
        expect(prediction.records.get(1)!.tick).toBe(9);
    } finally {
        server.dispose();
        client.dispose();
    }
});

test("fixed outputs distinguish both children of a contact across replay", () => {
    const world = new World();
    try {
        const a = world.ref(world.create()),
            b = world.ref(world.create());
        const outputs = new FixedOutputs(),
            delivered: number[] = [];
        for (let replay = 0; replay < 2; replay++)
            for (const childIndex of [0, 1]) {
                const key = contactOutputKey("begin", { shapeA: a, shapeB: b, childIndex });
                outputs.deliver(2, key, () => delivered.push(childIndex));
            }
        expect(delivered).toEqual([0, 1]);
    } finally {
        world.dispose();
    }
});
