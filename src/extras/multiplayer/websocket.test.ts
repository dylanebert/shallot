import { expect, test } from "bun:test";
import { connect as connectTcp } from "node:net";
import { constants, deflateRawSync } from "node:zlib";
import { type App, component, createApp, u32, vec3, vec4, World } from "../../engine";
import {
    ClientPrediction,
    client,
    type Game,
    IntentSender,
    MAX_MESSAGE_BYTES,
    MultiplayerPlugin,
    PredictionPlugin,
    Replicate,
    ReplicationSender,
    WebSocketConnection,
} from ".";
import { type ServerWebSocketConnection, serveGame, serveWebSocket } from "./bun";

const Value = component("SocketValue", { value: u32 });

test("a moving scene's frame crosses the socket compressed, and a client frame that inflates past the message limit is refused", async () => {
    const Pose = component("SocketPose", { position: vec3, rotation: vec4 });
    const world = new World();
    for (let i = 0; i < 32; i++) {
        const eid = world.create();
        world.add(eid, Pose, {
            position: [Math.sin(i), Math.cos(i), i / 7],
            rotation: [Math.sin(i / 3), 0, 0, Math.cos(i / 3)],
        });
        world.add(eid, Replicate, { rule: 0 });
    }
    let payload = 0;
    let peer: ServerWebSocketConnection | undefined;
    const closed: ServerWebSocketConnection[] = [];
    const server = serveWebSocket({
        hostname: "127.0.0.1",
        port: 0,
        connect(connection) {
            peer = connection;
        },
        disconnect(connection) {
            closed.push(connection);
        },
    });
    const socket = connectTcp(server.port!, "127.0.0.1");
    let wire = 0;
    try {
        socket.write(
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n" +
                "Sec-WebSocket-Extensions: permessage-deflate\r\n\r\n",
        );
        await new Promise((resolve) => socket.once("data", resolve));
        const arrived = new Promise<void>((resolve) =>
            socket.on("data", (bytes) => {
                wire += bytes.length;
                // The trailing two-byte message is short enough to cross uncompressed.
                if (bytes.at(-2) === 0xab && bytes.at(-1) === 0xcd) resolve();
            }),
        );
        const sender = new ReplicationSender(world, [Pose], [new Map([[1, [Pose]]])], 1, {
            close() {},
            receive: () => [],
            send(bytes) {
                payload += bytes.length;
                peer!.send(bytes);
            },
        });
        sender.record(0);
        sender.flush();
        peer!.send(new Uint8Array([0xab, 0xcd]));
        await arrived;
        expect(wire).toBeLessThan(payload * 0.75);
        // A masked, compressed binary frame: a few bytes that inflate to one past the limit.
        const deflated = deflateRawSync(new Uint8Array(MAX_MESSAGE_BYTES + 1), {
            finishFlush: constants.Z_SYNC_FLUSH,
        }).subarray(0, -4);
        socket.write(new Uint8Array([0xc2, 0x80 | deflated.length, 0, 0, 0, 0, ...deflated]));
        while (!closed.length) await Bun.sleep(1);
        expect(peer!.receive()).toEqual([]);
    } finally {
        socket.destroy();
        server.stop(true);
        world.dispose();
    }
});

test("a client keeps stepping after its server closes for good, and learns of the close once", async () => {
    const game: Game = {
        plugins: [PredictionPlugin, MultiplayerPlugin],
        schema: [Value],
        maxClients: 1,
        rules: () => [],
        validateIntent: () => true,
        applyIntent() {},
        onClient(world, connection) {
            const intent = new IntentSender(connection);
            const prediction = new ClientPrediction(
                world,
                [Value],
                connection,
                () => undefined,
                () => {},
            );
            prediction.sampleInput = (tick) => {
                const input = intent.record(tick, "input", [1]);
                intent.flush();
                return input;
            };
            prediction.onMessages = (messages) => {
                intent.flush(messages);
            };
        },
    };
    const errors: Error[] = [];
    const host = await serveGame(game, { hostname: "127.0.0.1", port: 0 });
    let app: App | undefined;
    try {
        app = await createApp({
            defaults: false,
            plugins: [
                client(game, {
                    url: `ws://127.0.0.1:${host.port}`,
                    onError: (error) => errors.push(error),
                }),
            ],
        });
        app.world.step(1 / 60);
        host.stop();
        while (!errors.length) await Bun.sleep(1);
        // A step rethrows what any of its systems throws.
        for (let i = 0; i < 4; i++) app.world.step(1 / 60);
        expect(errors).toHaveLength(1);
        expect(errors[0]).toMatchObject({ code: 1001 });
    } finally {
        app?.dispose();
        host.stop();
    }
});

test("a socket refuses a message before it opens", () => {
    const socket = new WebSocket("ws://127.0.0.1:1");
    const connection = new WebSocketConnection(socket);
    expect(() => connection.send(new Uint8Array(1))).toThrow("WebSocket is not open");
    connection.close();
    expect(() => connection.send(new Uint8Array(1))).not.toThrow();
});
