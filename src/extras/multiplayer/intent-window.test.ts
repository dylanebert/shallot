import { expect, test } from "bun:test";
import { World } from "../../engine";
import { ClientPrediction, IntentReceiver, seededLink } from ".";
import { decodeIntent, encodeIntent, IntentMessageKind } from "./intent";

const faults = { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 };

test("the default ID window accepts two reordered operations for every tick of the prediction horizon", () => {
    const link = seededLink(7, faults);
    const receiver = new IntentReceiver(link.a);
    const records = Array.from({ length: 66 }, (_, index) => ({
        id: index + 1,
        tick: 1 + Math.floor(index / 2),
        kind: "operation" as const,
        values: [],
    }));
    receiver.receive([encodeIntent(IntentMessageKind.Records, records.reverse())], 1);
    expect(decodeIntent(link.b.receive()[0]!).length).toBe(66);
    receiver.prune(33);
    expect(receiver.records.size).toBe(0);
});

test("prediction drops folded accepted records but keeps unaccepted local operations", () => {
    const world = new World();
    try {
        const link = seededLink(3, faults);
        const prediction = new ClientPrediction(
            world,
            [],
            link.b,
            () => undefined,
            () => {},
        );
        prediction.accept([
            { id: 1, tick: 0, kind: "operation", values: [], lateness: 0 },
            { id: 2, tick: 0, kind: "operation", values: [] },
            { id: 3, tick: 1, kind: "operation", values: [], lateness: 0 },
        ]);
        expect([...prediction.records.keys()]).toEqual([2, 3]);
        prediction.accept([], 3);
        expect([...prediction.records.keys()]).toEqual([3]);
        prediction.accept([{ id: 2, tick: 0, kind: "operation", values: [] }]);
        expect([...prediction.records.keys()]).toEqual([3]);
    } finally {
        world.dispose();
    }
});
