import { expect, test } from "bun:test";
import { Body } from "../../core/physics";
import { GlobalTransform } from "../../core/transform";
import { createApp, World } from "../../engine";
import {
    ClientInterpolation,
    ClientPrediction,
    IntentReceiver,
    IntentSender,
    InterpolationPlugin,
    PredictionMotion,
    ReplicationSender,
    seededLink,
} from ".";
import { type Game, ServerSession, server } from "./game";
import { roomHost } from "./room-host";

const none = { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 };
const link = () => seededLink(1, none).a;
const game: Game = {
    plugins: [],
    schema: [],
    maxClients: 1,
    rules: () => [],
    validateIntent: () => true,
    applyIntent() {},
};
const TICKS = [-1, 0.5, Number.NaN, 0xffffffff];

function predict(
    maxAhead?: number,
    schema: ConstructorParameters<typeof ClientPrediction>[1] = [],
) {
    const world = new World();
    const make = () =>
        new ClientPrediction(
            world,
            schema,
            link(),
            () => undefined,
            () => {},
            () => {},
            maxAhead,
        );
    return { world, make };
}

/** Each bad value a public entry refuses, and what it says. */
const refusals: [string, readonly unknown[], (value: never) => unknown, string][] = [
    [
        "ReplicationSender.record tick",
        TICKS,
        (tick: number) => new ReplicationSender(new World(), [], [], 1, link()).record(tick),
        "increasing",
    ],
    [
        "IntentSender.record tick",
        TICKS,
        (tick: number) => new IntentSender(link()).record(tick, "operation", []),
        "Invalid intent tick",
    ],
    [
        "an operation past one message",
        [508],
        (lanes: number) => new IntentSender(link()).record(1, "operation", Array(lanes).fill(0)),
        "exceed a 4096-byte message",
    ],
    [
        "an input past one message",
        [511],
        (lanes: number) => new IntentSender(link()).record(1, "input", Array(lanes).fill(0)),
        "exceed a 4096-byte message",
    ],
    [
        "IntentReceiver.receive tick",
        TICKS,
        (tick: number) => new IntentReceiver(link()).receive([], tick),
        "Invalid intent tick",
    ],
    [
        "IntentReceiver.inputAt tick",
        TICKS,
        (tick: number) => new IntentReceiver(link()).inputAt(tick),
        "Invalid input tick",
    ],
    [
        "IntentReceiver maxAhead",
        [-1, 0.5, Number.NaN],
        (ahead: number) => new IntentReceiver(link(), ahead),
        "prediction bound",
    ],
    [
        "IntentReceiver maxIdAhead",
        [0, 0.5, Number.NaN],
        (ahead: number) => new IntentReceiver(link(), 1, ahead),
        "ID bound",
    ],
    [
        "ClientPrediction maxAhead",
        [-1, 0.5, Number.NaN],
        (ahead: number) => predict(ahead).make(),
        "prediction bound",
    ],
    [
        "a Body without its motion",
        [[Body], [Body, GlobalTransform], [Body, PredictionMotion]],
        (schema: []) => predict(1, schema).make(),
        "Body prediction requires",
    ],
    [
        "reconnectMs",
        [-1, Number.NaN, Number.POSITIVE_INFINITY],
        (reconnectMs: number) => roomHost({ ...game, reconnectMs }, { sendToken() {} }),
        "reconnectMs",
    ],
    [
        "roomHost maxClients",
        [0, 0.5, Number.NaN],
        (maxClients: number) => roomHost({ ...game, maxClients }, { sendToken() {} }),
        "maxClients",
    ],
    [
        "link faults",
        [
            { minDelay: -1 },
            { minDelay: 2, maxDelay: 1 },
            { loss: -1 },
            { loss: 2 },
            { duplication: -1 },
            { duplication: 2 },
        ],
        (faults: object) => seededLink(1, { ...none, ...faults }),
        "Invalid link faults",
    ],
];

test.each(refusals)("%s refuses what it cannot use", (_name, values, use, message) => {
    for (const value of values) expect(() => use(value as never), `${value}`).toThrow(message);
});

test("a clock a caller advances does not go back", () => {
    const receiver = new IntentReceiver(link());
    receiver.inputAt(5);
    expect(() => receiver.inputAt(4)).toThrow("Invalid input tick");
    const transport = seededLink(1, none);
    transport.advance(5);
    expect(() => transport.advance(4)).toThrow("backwards");
});

test("a World has one prediction and one interpolation", async () => {
    const { make } = predict();
    make();
    expect(make).toThrow("Only one");
    const app = await createApp({ defaults: false, plugins: [InterpolationPlugin] });
    new ClientInterpolation(app.world);
    expect(() => new ClientInterpolation(app.world)).toThrow("Only one");
    app.dispose();
});

test("a server refuses a peer limit it cannot hold, and a close no player could be sent", async () => {
    for (const maxClients of [0, 0.5, Number.NaN]) {
        const failed = await createApp({
            defaults: false,
            plugins: [server({ ...game, maxClients })],
        }).catch(String);
        expect(failed).toContain("maxClients must be a positive integer");
    }
    const app = await createApp({ defaults: false, plugins: [server(game)] });
    const authority = app.world.resource(ServerSession).server!;
    const { clientId } = authority.peers.get(authority.connect(link())!)!;
    for (const code of [3999, 5000, 4000.5])
        expect(() => authority.disconnect(clientId, code)).toThrow("application close code");
    expect(() => authority.disconnect(clientId, 4000, "é".repeat(62))).toThrow("123 UTF-8 bytes");
    expect(authority.peers.size).toBe(1);
    authority.disconnect(clientId, 4000, `${"é".repeat(61)}a`);
    expect(authority.peers.size).toBe(0);
    app.dispose();
});
