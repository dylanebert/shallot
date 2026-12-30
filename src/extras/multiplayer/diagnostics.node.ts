import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { DiagnosticsStore, type World } from "../../engine";
import { ClientPrediction, type Game, IntentSender, PredictionPlugin, ServerSession } from ".";
import { createSession } from "./testing";

setDefaultTimeout(TIMEOUT.node);
const game: Game = {
    plugins: [],
    schema: [],
    maxClients: 4,
    rules: () => [],
    validateIntent: () => true,
    applyIntent() {},
};
const row = (world: World, path: string) => world.resource(DiagnosticsStore).get(path)!;

for (const delay of [0, 100]) {
    test(`idle and thin WebSocket clients measure symmetric ping round trip with ${delay} ms proxy delay`, async () => {
        const session = await createSession(game, {
            clients: 1,
            thinClients: 1,
            transport: "websocket",
            proxy: true,
        });
        const runtime = session.server.world.resource(ServerSession).server!;
        try {
            for (const peer of [...session.clients, ...session.thinClients]) {
                peer.proxy!.upstream.latency = delay / 2;
                peer.proxy!.downstream.latency = delay / 2;
            }
            // Let the pre-fault join traffic drain, then require fresh samples from every end.
            const pump = async (milliseconds: number) => {
                const end = performance.now() + milliseconds;
                do {
                    await session.advance();
                    await Bun.sleep(4);
                } while (performance.now() < end);
            };
            await pump(250);
            const rows = [
                ...[...session.clients, ...session.thinClients].map((peer) =>
                    row(peer.world, "network/round_trip"),
                ),
                ...[...runtime.peers.keys()].map((eid) =>
                    row(session.server.world, `network/connections/${eid}/round_trip`),
                ),
            ];
            for (const diagnostic of rows) diagnostic.clearHistory();
            await pump(350);
            for (const diagnostic of rows) {
                expect(diagnostic.historyLength).toBeGreaterThan(0);
                for (const sample of diagnostic.measurements()) {
                    if (delay) expect(sample.value).toBeGreaterThanOrEqual(100);
                    else expect(sample.value).toBeLessThan(100);
                }
            }
            expect(session.thinClients[0]!.world.time.fixedTick).toBe(0);
            const eid = runtime.peers.keys().next().value!;
            const age = row(session.server.world, `network/connections/${eid}/time_since_receive`);
            session.clients[0]!.proxy!.upstream.stalled = true;
            await pump(180);
            expect(age.value()).toBeGreaterThanOrEqual(150);
            session.clients[0]!.proxy!.upstream.stalled = false;
            const release = performance.now();
            do {
                await pump(5);
            } while (age.value()! >= 50 && performance.now() - release < delay + 200);
            expect(age.value()).toBeLessThan(50);
        } finally {
            await session.dispose();
        }
    });
}

test("loss raises peak replayed ticks per drain and its cumulative counter equals actual repeated ticks", async () => {
    const totals: number[] = [];
    for (const loss of [0, 0.2]) {
        let highWater = 0;
        let repeated = 0;
        let prediction: ClientPrediction;
        let input: IntentSender;
        const session = await createSession(
            {
                ...game,
                plugins: [PredictionPlugin],
                onClient(world, connection) {
                    input = new IntentSender(connection);
                    prediction = new ClientPrediction(
                        world,
                        [],
                        connection,
                        () => undefined,
                        () => {},
                        (w, _outputs, confirmed) => {
                            if (confirmed) return;
                            if (w.time.fixedTick <= highWater) repeated++;
                            highWater = Math.max(highWater, w.time.fixedTick);
                        },
                    );
                    prediction.onMessages = (messages) => {
                        input.flush(messages);
                    };
                },
            },
            { clients: 1, seed: 27, faults: { minDelay: 17, maxDelay: 17, loss, duplication: 0 } },
        );
        try {
            await session.advance();
            let peak = 0;
            let previous = 0;
            for (let tick = 0; tick < 400; tick++) {
                const record = input!.record(
                    session.clients[0]!.world.time.fixedTick + 1,
                    "input",
                    [1],
                );
                prediction!.accept([record]);
                input!.flush();
                await session.advance();
                const current = row(session.clients[0]!.world, "network/replayed_ticks").value()!;
                peak = Math.max(peak, current - previous);
                previous = current;
            }
            const measured = row(session.clients[0]!.world, "network/replayed_ticks").value()!;
            expect(measured).toBe(repeated);
            totals.push(peak);
        } finally {
            await session.dispose();
        }
    }
    expect(totals[1]).toBeGreaterThan(totals[0]!);
});
