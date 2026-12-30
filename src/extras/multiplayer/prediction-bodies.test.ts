import { expect, test } from "bun:test";
import { Body, BodyType, Shape } from "../../core/physics";
import { GlobalTransform, Transform } from "../../core/transform";
import { createApp, type World } from "../../engine";
import {
    getAngularVelocity,
    isAwake,
    setAngularVelocity,
    setAwake,
    setLinearVelocity,
} from "../../standard/physics";
import {
    ClientPrediction,
    PredictionMotion,
    PredictionPlugin,
    Replicate,
    ReplicationSender,
    seededLink,
} from ".";

const schema = [Transform, GlobalTransform, Body, Shape, PredictionMotion];

/** A server body turning and moving, and a client that has its first image. */
async function pair() {
    const server = await createApp({ defaults: false, plugins: [PredictionPlugin] });
    const client = await createApp({ defaults: false, plugins: [PredictionPlugin] });
    const source = server.world.create();
    server.world.add(source, Transform);
    server.world.add(source, Body, { type: BodyType.Dynamic, gravityScale: 0 });
    server.world.add(source, Shape);
    server.world.add(source, Replicate);
    server.world.tick();
    setLinearVelocity(server.world, source, { x: 1, y: 2, z: 3 });
    setAngularVelocity(server.world, source, { x: 0, y: 0, z: 4 });
    server.world.tick();
    const link = seededLink(1, { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 });
    const sender = new ReplicationSender(server.world, schema, [new Map([[1, schema]])], 1, link.a);
    const prediction = new ClientPrediction(
        client.world,
        schema,
        link.b,
        () => undefined,
        () => {},
    );
    const send = () => {
        sender.record(server.world.time.fixedTick);
        sender.flush();
        prediction.receiver.flush();
    };
    send();
    return {
        server: server.world,
        client: client.world,
        source,
        body: prediction.receiver.entities.get(1)!,
        prediction,
        send,
        dispose() {
            client.dispose();
            server.dispose();
        },
    };
}

const spin = (world: World, eid: number) => getAngularVelocity(world, eid)?.z;
const speed = (world: World, eid: number) => world.get(eid, GlobalTransform)!.linearVelocity;

test("a body keeps its confirmed motion through being shown, then predicted, then shown again", async () => {
    const p = await pair();
    try {
        p.client.tick();
        expect(p.client.storage(Body).type.get(p.body)).toBe(BodyType.Kinematic);
        p.prediction.switchBody(p.body, true);
        expect(p.client.storage(Body).type.get(p.body)).toBe(BodyType.Dynamic);
        p.client.tick();
        expect(spin(p.client, p.body)).toBeCloseTo(4, 1);
        expect(speed(p.client, p.body)[0]).toBeCloseTo(1, 1);
        // A hit only the server saw.
        setAngularVelocity(p.server, p.source, { x: 0, y: 0, z: -2 });
        setLinearVelocity(p.server, p.source, { x: -5, y: 0, z: 0 });
        p.server.tick();
        p.send();
        expect(p.client.storage(Body).type.get(p.body)).toBe(BodyType.Dynamic);
        expect(spin(p.client, p.body)).toBeCloseTo(-2, 1);
        expect(speed(p.client, p.body)[0]).toBeCloseTo(-5, 1);
        p.prediction.switchBody(p.body, false);
        expect(p.client.storage(Body).type.get(p.body)).toBe(BodyType.Kinematic);
        expect(p.prediction.predicted(p.body)).toBe(false);
    } finally {
        p.dispose();
    }
});

test("a predicted body falls asleep and wakes with the server's", async () => {
    const p = await pair();
    try {
        p.client.tick();
        p.prediction.switchBody(p.body, true);
        p.client.tick();
        for (const awake of [false, true]) {
            setAwake(p.server, p.source, awake);
            p.server.tick();
            while (p.server.time.fixedTick < p.client.time.fixedTick) p.server.tick();
            p.send();
            expect(isAwake(p.server, p.source)).toBe(awake);
            expect(isAwake(p.client, p.body)).toBe(awake);
        }
    } finally {
        p.dispose();
    }
});

test("a body only the client has keeps its type through a confirmation", async () => {
    const p = await pair();
    try {
        const own = p.client.create();
        p.client.add(own, Transform, { translation: [9, 0, 0] });
        p.client.add(own, Body, { type: BodyType.Dynamic });
        p.client.add(own, Shape);
        p.client.tick();
        p.server.tick();
        p.send();
        p.client.tick();
        expect(p.client.storage(Body).type.get(own)).toBe(BodyType.Dynamic);
        expect(speed(p.client, own)[1]).toBeLessThan(0);
    } finally {
        p.dispose();
    }
});
