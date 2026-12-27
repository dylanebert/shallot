import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";

setDefaultTimeout(TIMEOUT.node);

import { createApp, type World } from "../../engine";
import {
    type ClientId,
    type Connection,
    type Game,
    MultiplayerPlugin,
    ServerSession,
    seededLink,
    server,
    WebSocketConnection,
} from ".";
import { serveGame, serveRooms } from "./bun";

const game: Game = {
    plugins: [],
    schema: [],
    maxClients: 1,
    rules: () => [],
    validateIntent: () => true,
    applyIntent() {},
};

for (const departure of ["disconnect", "destroy", "world", "shutdown"] as const) {
    test(`socket ${departure} closes the client and retains no late messages`, async () => {
        let transport!: Connection;
        const host = await serveGame(
            {
                ...game,
                onJoin(_world, _eid, connection) {
                    transport = connection;
                },
            },
            { hostname: "127.0.0.1", port: 0 },
        );
        const socket = new WebSocket(`ws://127.0.0.1:${host.port}`);
        const client = new WebSocketConnection(socket);
        const image = new Promise<void>((resolve) =>
            socket.addEventListener("message", () => resolve(), { once: true }),
        );
        try {
            await new Promise<void>((resolve, reject) => {
                socket.addEventListener("open", () => resolve(), { once: true });
                socket.addEventListener("error", reject, { once: true });
            });
            await image;
            const runtime = host.world.resource(ServerSession).server!;
            const eid = [...runtime.peers.keys()][0]!;
            const closed = new Promise<void>((resolve) =>
                socket.addEventListener("close", () => resolve(), { once: true }),
            );
            if (departure === "disconnect") runtime.disconnect(runtime.peers.get(eid)!.clientId);
            else if (departure === "destroy") host.world.destroy(eid);
            else if (departure === "world") host.world.dispose();
            else host.stop();
            for (let i = 0; i < 5; i++)
                if (socket.readyState === 1) socket.send(new Uint8Array([i]));
            await Promise.race([closed, Bun.sleep(1000)]);
            if (!host.world.signal.aborted) host.world.tick();
            expect(runtime.peers.size).toBe(0);
            expect({ state: socket.readyState, retained: transport.receive().length }).toEqual({
                state: 3,
                retained: 0,
            });
            expect(client.receive()).toEqual([]);
        } finally {
            socket.close();
            host.stop();
        }
    });
}

for (const departure of ["disconnect", "destroy", "world", "app"] as const) {
    test(`seeded link ${departure} closes both ends and clears pending and future messages`, async () => {
        const app = await createApp({
            defaults: false,
            plugins: [MultiplayerPlugin, server(game)],
        });
        const runtime = app.world.resource(ServerSession).server!;
        const link = seededLink(1, { minDelay: 100, maxDelay: 100, loss: 0, duplication: 0 });
        try {
            const eid = runtime.connect(link.a)!;
            for (let i = 0; i < 5; i++) link.b.send(new Uint8Array([i]));
            if (departure === "disconnect") runtime.disconnect(runtime.peers.get(eid)!.clientId);
            else if (departure === "destroy") app.world.destroy(eid);
            else if (departure === "world") app.world.dispose();
            else app.dispose();
            link.a.send(new Uint8Array([9]));
            link.b.send(new Uint8Array([9]));
            link.advance(1000);
            expect(runtime.peers.size).toBe(0);
            expect({
                a: link.a.closed,
                b: link.b.closed,
                receivedA: link.a.receive().length,
                receivedB: link.b.receive().length,
            }).toEqual({ a: true, b: true, receivedA: 0, receivedB: 0 });
        } finally {
            if (!app.world.signal.aborted) app.dispose();
        }
    });
}

for (const reconnectMs of [undefined, 20]) {
    test(`onLeave reports what ended each seat ${reconnectMs ? "once its hold expires" : "at once"}`, async () => {
        const joined: { world: World; id: ClientId }[] = [];
        const left = new Map<ClientId, number | undefined>();
        const host = serveRooms(
            {
                ...game,
                maxClients: 8,
                reconnectMs,
                onJoin(world, _eid, _connection, id) {
                    joined.push({ world, id });
                },
                onLeave(_world, _eid, id, _player, closeCode) {
                    left.set(id, closeCode);
                },
            },
            { hostname: "127.0.0.1", port: 0 },
        );
        const until = async (ready: () => boolean) => {
            const deadline = performance.now() + 2000;
            while (!ready()) {
                if (performance.now() > deadline) throw new Error("Room did not settle");
                await Bun.sleep(1);
            }
        };
        const join = async () => {
            const socket = new WebSocket(`ws://127.0.0.1:${host.port}/?intent=joinOrCreate`);
            const seat = joined.length;
            await until(() => joined.length > seat);
            return { socket, ...joined[seat]! };
        };
        try {
            const stays = await join();
            const leaves = await join();
            const lost = await join();
            const invalid = await join();
            const removed = await join();
            leaves.socket.close(4000);
            (lost.socket as Bun.WebSocket).terminate();
            invalid.socket.send("text");
            removed.world.resource(ServerSession).server!.disconnect(removed.id, 4010, "idle");
            await until(() => left.size === 4);
            expect(Object.fromEntries(left)).toEqual({
                [leaves.id]: 4000,
                [lost.id]: 1006,
                [invalid.id]: 1003,
                [removed.id]: 4010,
            });
            host.stop();
            expect(left.get(stays.id)).toBe(1001);
        } finally {
            host.stop();
        }
    });
}
