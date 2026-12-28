import { expect, setDefaultTimeout, test } from "bun:test";
import { connect as connectTcp } from "node:net";
import { createInterface } from "node:readline";
import { Readable } from "node:stream";
import { constants, deflateRawSync } from "node:zlib";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { bunChild } from "../../../scripts/bun-child";
import { type App, component, createApp, f32, u32, vec3, vec4, World } from "../../engine";
import {
    ClientPrediction,
    client,
    type Game,
    IntentSender,
    MAX_MESSAGE_BYTES,
    MultiplayerPlugin,
    PredictionPlugin,
    Replicate,
    ReplicationReceiver,
    ReplicationSender,
    WebSocketConnection,
} from ".";
import { type ServerWebSocketConnection, serveGame, serveWebSocket } from "./bun";

setDefaultTimeout(TIMEOUT.node);
const Value = component("SocketValue", { value: u32 });
type Status = {
    tick: number;
    closed: number;
    peers: { id: number; value: number; inputs: number }[];
};

test("binary sockets carry images, burst frames and isolated inputs; reconnect rejoins at a fresh image", async () => {
    const child = Bun.spawn({
        ...bunChild([`${import.meta.dir}/websocket-server.fixture.ts`]),
        stdin: "pipe",
        stdout: "pipe",
        stderr: "inherit",
    });
    const lines = createInterface({ input: Readable.from(child.stdout) })[Symbol.asyncIterator]();
    const read = async () => JSON.parse((await lines.next()).value!);
    const { port } = await read();
    const rpc = async (step = false): Promise<Status> => {
        child.stdin.write(`${JSON.stringify({ step })}\n`);
        child.stdin.flush();
        return read();
    };
    const worlds: World[] = [];
    const sockets: WebSocket[] = [];
    async function connect() {
        const socket = new WebSocket(`ws://127.0.0.1:${port}`);
        sockets.push(socket);
        const connection = new WebSocketConnection(socket);
        await new Promise<void>((resolve, reject) => {
            socket.addEventListener("open", () => resolve(), { once: true });
            socket.addEventListener("error", reject, { once: true });
        });
        const world = new World();
        worlds.push(world);
        const confirmed: { tick: number; value: number }[] = [];
        const receiver = new ReplicationReceiver(world, [Value], connection, (tick, rows) => {
            expect(rows.size).toBe(1);
            confirmed.push({ tick, value: [...rows.values()][0]!.get(0)![0] as number });
        });
        return { socket, connection, receiver, confirmed, intent: new IntentSender(connection) };
    }
    // Poll observable progress rather than assigning socket delivery a wall-clock deadline.
    async function until(predicate: () => boolean | Promise<boolean>) {
        while (!(await predicate())) await new Promise((resolve) => setTimeout(resolve, 1));
    }
    try {
        const a = await connect();
        const b = await connect();
        await until(() => {
            a.receiver.flush();
            b.receiver.flush();
            return a.receiver.confirmed === 10 && b.receiver.confirmed === 10;
        });
        expect(a.confirmed).toEqual([{ tick: 10, value: 100 }]);
        expect(b.confirmed).toEqual([{ tick: 10, value: 200 }]);
        a.intent.record(11, "input", [1234]);
        a.intent.flush();
        await until(async () => (await rpc()).peers[0]!.inputs === 1);
        const history: Status[] = [];
        for (let i = 0; i < 4; i++) history.push(await rpc(true));
        // Neither client drains during the server burst. All queued frames survive one drain.
        await until(() => {
            a.receiver.flush();
            b.receiver.flush();
            return a.receiver.confirmed === 14 && b.receiver.confirmed === 14;
        });
        expect(a.confirmed.slice(1)).toEqual(
            history.map((s) => ({ tick: s.tick, value: s.peers[0]!.value })),
        );
        expect(b.confirmed.slice(1)).toEqual(
            history.map((s) => ({ tick: s.tick, value: s.peers[1]!.value })),
        );
        expect(a.confirmed.at(-1)!.value).toBe(1234);
        expect(b.confirmed.at(-1)!.value).toBe(200);
        a.socket.close();
        await until(async () => (await rpc()).closed === 1);
        await rpc(true);
        const rejoined = await connect();
        await until(() => {
            rejoined.receiver.flush();
            return rejoined.receiver.confirmed === 15;
        });
        expect(rejoined.confirmed).toEqual([{ tick: 15, value: 300 }]);
        rejoined.intent.record(16, "input", [4321]);
        rejoined.intent.flush();
        await until(async () => (await rpc()).peers.find((p) => p.id === 3)!.inputs === 1);
        for (let i = 0; i < 4; i++) {
            const state = await rpc(true);
            await until(() => {
                rejoined.receiver.flush();
                b.receiver.flush();
                return (
                    rejoined.receiver.confirmed === state.tick &&
                    b.receiver.confirmed === state.tick
                );
            });
            expect(rejoined.confirmed.at(-1)).toEqual({
                tick: state.tick,
                value: state.peers.find((p) => p.id === 3)!.value,
            });
            expect(b.confirmed.at(-1)!.value).toBe(200);
        }
        expect(rejoined.confirmed.at(-1)!.value).toBe(4321);
        expect(rejoined.connection.receive()).toEqual([]);
    } finally {
        for (const socket of sockets) socket.close();
        child.stdin.end();
        child.kill();
        await child.exited;
        for (const world of worlds) world.dispose();
    }
});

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

test("a peer that stops reading is closed without throwing into the server's flush; other peers keep confirming", async () => {
    const Row = component("SocketRow", { value: f32 });
    const world = new World();
    for (let i = 0; i < 64; i++) {
        const eid = world.create();
        world.add(eid, Row, { value: i });
        world.add(eid, Replicate, { rule: 0 });
    }
    const senders = new Map<ServerWebSocketConnection, ReplicationSender>();
    const closed: ServerWebSocketConnection[] = [];
    const server = serveWebSocket({
        hostname: "127.0.0.1",
        port: 0,
        connect(connection) {
            const recipient = senders.size;
            const rules = [new Map([[recipient, [Row]]])];
            senders.set(
                connection,
                new ReplicationSender(world, [Row], rules, recipient, connection),
            );
        },
        disconnect(connection) {
            closed.push(connection);
        },
    });
    const port = server.port!;
    // A stalled peer: it completes the upgrade, then neither reads nor acknowledges.
    const stalled = connectTcp(port, "127.0.0.1");
    const client = new World();
    let socket: WebSocket | undefined;
    try {
        stalled.write(
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n" +
                "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        );
        await new Promise((resolve) => stalled.once("data", resolve));
        stalled.pause();
        socket = new WebSocket(`ws://127.0.0.1:${port}`);
        const receiver = new ReplicationReceiver(client, [Row], new WebSocketConnection(socket));
        await new Promise((resolve) => socket!.addEventListener("open", resolve, { once: true }));
        while (senders.size < 2) await Bun.sleep(1);
        const [stalledPeer, healthyPeer] = [...senders.keys()];
        let tick = 0;
        const step = async () => {
            for (const eid of world.query([Row])) world.storage(Row).value.set(eid, tick + eid);
            for (const sender of senders.values()) {
                sender.record(tick);
                sender.flush();
            }
            receiver.flush();
            if (++tick % 8 === 0) await Bun.sleep(0);
        };
        // The stalled peer's unacknowledged frames pass Bun's backpressure limit, so a write
        // is dropped and the connection closes its socket. Later ticks still flush to it.
        while (stalledPeer!.socket.readyState === 1) {
            if (tick > 20_000) throw new Error("stalled peer was never closed");
            await step();
        }
        for (let i = 0; i < 8; i++) await step();
        stalled.destroy();
        while (!closed.length) await Bun.sleep(1);
        const last = tick - 1;
        while (receiver.confirmed < last) {
            receiver.flush();
            senders.get(healthyPeer!)!.flush();
            await Bun.sleep(1);
        }
        expect(closed).toEqual([stalledPeer]);
        expect(receiver.confirmed).toBe(last);
    } finally {
        socket?.close();
        stalled.destroy();
        server.stop(true);
        client.dispose();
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
