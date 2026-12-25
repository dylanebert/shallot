import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Body, BodyType, Shape } from "../../core/physics";
import { readRenderGlobalTransform } from "../../core/rendering";
import { GlobalTransform, Transform } from "../../core/transform";
import { createApp, Time, type World } from "../../engine";
import {
    ClientPrediction,
    type Game,
    PredictionMotion,
    PredictionPlugin,
    PredictionTarget,
    Replicate,
    ServerSession,
    seededLink,
    server,
} from ".";

setDefaultTimeout(TIMEOUT.node);
const schema = [Transform, GlobalTransform, Body, Shape, PredictionMotion];

function spawn(world: World, type: BodyType): number {
    const body = world.create();
    world.add(body, Transform, { translation: [4, 2, -8], scale: [2, 3, 4] });
    world.add(body, Body, { type, gravityScale: 0 });
    world.add(body, Shape);
    return body;
}

for (const [label, type] of [
    ["static", BodyType.Static],
    ["predicted", BodyType.Dynamic],
] as const) {
    test(`an unchanged ${label} body draws at its authored placement through the tick-zero image`, async () => {
        const game: Game = {
            plugins: [PredictionPlugin],
            schema,
            maxClients: 1,
            onCreate(world) {
                world.add(spawn(world, type), Replicate);
            },
            rules: (_world, peer) => [new Map([[peer, schema]])],
            validateIntent: () => true,
            applyIntent() {},
        };
        const authority = await createApp({ defaults: false, plugins: [server(game)] });
        const client = await createApp({ defaults: false, plugins: [PredictionPlugin] });
        try {
            const world = client.world;
            const body = spawn(world, type);
            if (type === BodyType.Dynamic) world.add(body, PredictionTarget);
            const link = seededLink(1, { minDelay: 1, maxDelay: 1, loss: 0, duplication: 0 });
            const prediction = new ClientPrediction(
                world,
                schema,
                link.b,
                () => undefined,
                () => {},
            );
            prediction.receiver.entities.set(1, body);
            const host = authority.world.resource(ServerSession).server!;
            expect(host.connect(link.a)).toBeDefined();
            const pose = new Float32Array(12);
            for (const confirmed of [-1, 0, 1, 2]) {
                link.advance(confirmed + 1);
                world.step(Time.FIXED_DT);
                expect(prediction.receiver.confirmed).toBe(confirmed);
                readRenderGlobalTransform(world, body, pose);
                expect([...pose], `draw after confirmation ${confirmed}`).toEqual([
                    4, 2, -8, 0, 0, 0, 0, 1, 2, 3, 4, 0,
                ]);
                if (confirmed >= 0) authority.world.tick();
            }
        } finally {
            client.dispose();
            authority.dispose();
        }
    });
}
