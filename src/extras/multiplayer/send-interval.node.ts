import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { component, type Plugin, u32, type World } from "../../engine";
import {
    type AcceptedIntent,
    type Game,
    IntentSender,
    Replicate,
    ReplicationReceiver,
    ServerSession,
} from ".";
import { createSession } from "./testing";

setDefaultTimeout(TIMEOUT.node);

const Counter = component("SendIntervalCounter", { tick: u32 });
const counters: Plugin = {
    name: "SendIntervalCounter",
    components: [Counter],
    systems: [
        {
            group: "fixed",
            update(world) {
                for (const eid of world.query([Counter]))
                    world.storage(Counter).tick.set(eid, world.time.fixedTick);
            },
        },
    ],
};

function game(sendInterval: number, onClient?: Game["onClient"]): Game {
    return {
        plugins: [counters],
        schema: [Counter],
        maxClients: 1,
        sendInterval,
        onCreate(world) {
            const eid = world.create();
            world.add(eid, Counter);
            world.add(eid, Replicate);
        },
        rules: (_world, recipient) => [new Map([[recipient, [Counter]]])],
        validateIntent: () => true,
        applyIntent() {},
        onClient,
    };
}

for (const loss of [0, 0.05])
    test(`a client confirms every third tick in order, with its value and the operations between, at ${loss * 100}% loss`, async () => {
        const ticks: number[] = [];
        const accepted = new Map<number, AcceptedIntent>();
        let sender: IntentSender;
        let receiver: ReplicationReceiver;
        const session = await createSession(
            game(3, (world: World, connection) => {
                sender = new IntentSender(connection);
                receiver = new ReplicationReceiver(
                    world,
                    [Counter],
                    connection,
                    (tick, rows) => {
                        ticks.push(tick);
                        const [row] = rows.values();
                        // The admission image precedes the first counting tick.
                        if (ticks.length > 1) expect(row!.get(0)).toEqual([tick]);
                    },
                    (_tick, _rows, intents, apply) => {
                        for (const intent of intents) accepted.set(intent.id, intent);
                        apply();
                    },
                );
            }),
            { seed: 7, clients: 1, faults: { minDelay: 50, maxDelay: 50, loss, duplication: 0 } },
        );
        try {
            await session.advance();
            for (let i = 0; i < 300; i++) {
                if (i < 20) sender!.record(session.server.world.time.fixedTick, "operation", [i]);
                sender!.flush(receiver!.flush());
                await session.advance();
            }
            expect(ticks.length).toBeGreaterThan(80);
            expect(ticks).toEqual(ticks.map((_, i) => ticks[0]! + i * 3));
            expect([...accepted.values()].map((intent) => intent.values[0])).toEqual(
                Array.from({ length: 20 }, (_, i) => i),
            );
        } finally {
            await session.dispose();
        }
    });

test("a send interval that is not a positive integer is refused", async () => {
    for (const interval of [0, -1, 1.5, NaN])
        await expect(createSession(game(interval), { seed: 1, clients: 0 })).rejects.toThrow(
            "sendInterval",
        );
    const session = await createSession(game(2), { seed: 1, clients: 0 });
    expect(session.server.world.resource(ServerSession).server).toBeDefined();
    await session.dispose();
});
