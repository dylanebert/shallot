import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Body, BodyType, Shape, ShapeKind } from "../../core/physics";
import { GlobalTransform, Transform } from "../../core/transform";
import type { Plugin } from "../../engine";
import {
    Character,
    CharacterPlugin,
    GroundState,
    setTargetTransform,
} from "../../standard/physics";
import {
    ClientPrediction,
    PredictionMotion,
    PredictionPlugin,
    PredictionTarget,
    Replicate,
} from ".";
import type { Game } from "./game";
import { createSession } from "./testing";

setDefaultTimeout(TIMEOUT.node);
const Scene = { create: () => ({ platform: 0, rider: 0 }) };
const MovingPlatform: Plugin = {
    name: "Moving platform fixture",
    dependencies: [CharacterPlugin],
    recovery: "stateless",
    initialize(world) {
        const scene = world.resource(Scene);
        scene.platform = world.create();
        world.add(scene.platform, Transform, { translation: [0, 1.75, 0], scale: [6, 0.5, 4] });
        world.add(scene.platform, Body, { type: BodyType.Kinematic });
        world.add(scene.platform, Shape);
        scene.rider = world.create();
        world.add(scene.rider, Transform, { translation: [0, 2.95, 0] });
        world.add(scene.rider, Body, { type: BodyType.Kinematic });
        world.add(scene.rider, Shape, {
            kind: ShapeKind.Capsule,
            capsuleCenter1: [0, -0.6, 0],
            capsuleCenter2: [0, 0.6, 0],
            radius: 0.3,
        });
        world.add(scene.rider, Character);
    },
    systems: [
        {
            name: "move platform from fixed time",
            group: "fixed",
            before: CharacterPlugin.systems,
            update(world) {
                const y = 1.75 + 0.75 * (1 - Math.cos(1.3 * world.time.elapsed));
                const { platform, rider } = world.resource(Scene);
                setTargetTransform(world, platform, [0, y, 0], [0, 0, 0, 1]);
                const character = world.storage(Character);
                const grounded = character.groundState.get(rider) === GroundState.OnGround;
                const carry = grounded ? character.groundVelocity.y.get(rider) : 0;
                character.velocity.set(rider, 0, carry - 0.3, 0);
            },
        },
    ],
};
const schema = [Transform, GlobalTransform, Body, Shape, Character, PredictionMotion];
const game: Game = {
    plugins: [MovingPlatform, PredictionPlugin],
    schema,
    maxClients: 1,
    rules: (_world, recipient) => [new Map([[recipient, schema]])],
    validateIntent: () => false,
    applyIntent() {},
    onCreate(world) {
        for (const eid of world.query([Body])) world.add(eid, Replicate);
    },
    onClient(world, connection) {
        const { platform, rider } = world.resource(Scene);
        world.add(platform, PredictionTarget);
        const prediction = new ClientPrediction(
            world,
            schema,
            connection,
            () => rider,
            () => {},
        );
        for (const [index, eid] of [...world.query([Body])].entries())
            prediction.receiver.entities.set(index + 1, eid);
    },
};

test("a predicted rider stays on a tick-driven body at 100 ms and 2% loss", async () => {
    const session = await createSession(game, {
        clients: 1,
        faults: { minDelay: 50, maxDelay: 50, loss: 0.02, duplication: 0 },
    });
    const authority = session.server.world;
    const client = session.clients[0]!.world;
    const serverScene = authority.resource(Scene);
    const clientScene = client.resource(Scene);
    const serverY = authority.storage(GlobalTransform).translation.y;
    const clientY = client.storage(GlobalTransform).translation.y;
    let maximumGapError = 0;
    let minimumY = Infinity;
    let maximumY = -Infinity;
    try {
        for (let frame = 0; frame < 240; frame++) {
            await session.advance();
            if (frame < 30) continue;
            const gap = clientY.get(clientScene.rider) - clientY.get(clientScene.platform);
            const serverGap = serverY.get(serverScene.rider) - serverY.get(serverScene.platform);
            maximumGapError = Math.max(maximumGapError, Math.abs(gap - serverGap));
            minimumY = Math.min(minimumY, clientY.get(clientScene.rider));
            maximumY = Math.max(maximumY, clientY.get(clientScene.rider));
        }
        expect(maximumY - minimumY).toBeGreaterThan(1);
        expect(maximumGapError).toBeLessThan(0.08);
        expect(client.storage(Character).groundState.get(clientScene.rider)).toBe(
            GroundState.OnGround,
        );
    } finally {
        await session.dispose();
    }
});
