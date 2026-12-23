import { type App, createApp, type Plugin, Time, type World } from "../../engine";
import { MultiplayerPlugin, ReplicationReceiver } from ".";
import { observeNetwork } from "./diagnostics";
import {
    type ClientId,
    clientStartup,
    type Game,
    ServerSession,
    server as serverRole,
} from "./game";
import { IntentSender } from "./intent";
import { type Connection, type LinkFaults, seededLink } from "./link";
import type { PeerProxy } from "./proxy";
import { type RecordingOptions, SessionRecorder } from "./recording";
import { WebSocketConnection } from "./websocket";

export type { PeerProxy, StreamFaults } from "./proxy";

/** Composes caller-stepped test Worlds. Link faults use milliseconds; each transport round advances
 * their shared clock by one fixed tick. Socket mode uses real loopback IO. proxy opts into
 * per-peer TCP stream controls, initially disabled; it requires WebSocket transport.
 * Proxy delay and bandwidth use wall time, not stepped time.
 * Seed precedence: options.seed, then SHALLOT_MULTIPLAYER_SEED (decimal u32), then 1.
 * The environment is read only when options.seed is omitted. The seed and its source print at
 * creation; failures include the seed. Client i uses seed + i.
 * Clients run the game's onClient at their first stepped boundary. Thin clients only receive and
 * acknowledge state: their Worlds do not simulate and onClient is not called.
 * Dispose the session, not just its Worlds. Disposal closes all owned peers and fails if any World,
 * connection entity, transport or loopback listener/socket survives cleanup. Every endpoint and
 * proxy listener's release is observed through a refused TCP connection. This is an owned-resource check,
 * not a process-wide heap or handle leak detector. */
export async function createSession(
    game: Game,
    options: {
        seed?: number;
        clients: number;
        thinClients?: number;
        transport?: "link" | "websocket";
        faults?: LinkFaults;
        proxy?: boolean;
        recording?: (role: "server" | `client[${number}]`) => RecordingOptions | undefined;
    },
) {
    const { clients, thinClients = 0, transport = "link" } = options;
    const environment =
        options.seed === undefined && typeof process !== "undefined"
            ? process.env.SHALLOT_MULTIPLAYER_SEED
            : undefined;
    if (environment !== undefined && !/^\d+$/.test(environment))
        throw new Error("SHALLOT_MULTIPLAYER_SEED must be a decimal u32");
    const seed = options.seed ?? (environment === undefined ? 1 : Number(environment));
    const source =
        options.seed !== undefined
            ? "options"
            : environment !== undefined
              ? "SHALLOT_MULTIPLAYER_SEED"
              : "default";
    for (const count of [clients, thinClients])
        if (!Number.isSafeInteger(count) || count < 0)
            throw new Error("Session client counts must be nonnegative integers");
    if (clients + thinClients > game.maxClients)
        throw new Error(`Session exceeds game's peer limit seed=${seed}`);
    if (!Number.isSafeInteger(seed) || seed < 0 || seed > 0xffffffff)
        throw new Error("Session seed must be a u32");
    if (transport !== "websocket" && options.proxy)
        throw new Error("TCP proxies require WebSocket transport");
    if (transport === "websocket" && options.faults)
        throw new Error("Link faults do not impair WebSockets");
    console.info(`multiplayer session seed=${seed} source=${source} transport=${transport}`);
    const apps: App[] = [];
    const recordings: SessionRecorder[] = [];
    const links: ReturnType<typeof seededLink>[] = [];
    const sockets: WebSocket[] = [];
    let endpoint: ReturnType<typeof import("./bun").serveWebSocket> | undefined;
    const proxies: Awaited<ReturnType<typeof import("./proxy").createProxy>>[] = [];
    const retired = new Set<World>();
    const admissions = new Map<string, ClientId | undefined>();
    let clock = 0;
    let disposed = false;
    const peers: {
        name: string;
        world: World;
        connection?: Connection;
        proxy?: PeerProxy;
        input?: IntentSender;
        receiver?: ReplicationReceiver;
        dispose(): void;
    }[] = [];
    type Peer = (typeof peers)[number];
    const describe = (peer: Peer) =>
        `${peer.name} tick=${peer.world.time.fixedTick} connection=${peer.connection ? (peer.connection.closed ? "closed" : "open") : "authority"} disposed=${peer.world.signal.aborted} seed=${seed}`;
    const failure = (peer: Peer, message: string) => new Error(`${message}: ${describe(peer)}`);
    const lost = (peer: Peer) =>
        peer.world.signal.aborted && !retired.has(peer.world)
            ? failure(peer, "World disposed outside Peer.dispose")
            : undefined;
    const makePeer = (name: string, app: App, connection?: Connection): Peer => ({
        name,
        world: app.world,
        connection,
        dispose() {
            const live = !app.world.signal.aborted;
            app.dispose();
            if (live && app.world.signal.aborted) retired.add(app.world);
        },
    });
    const io = async () => {
        if (transport === "websocket") await new Promise((resolve) => setTimeout(resolve, 0));
    };
    try {
        const recordingOptions = options.recording?.("server");
        const recorder = recordingOptions && new SessionRecorder(game, "server", recordingOptions);
        if (recorder) recordings.push(recorder);
        const app = await createApp({
            defaults: false,
            plugins: [...(recorder ? [recorder.plugin] : []), serverRole(game)],
        });
        recorder?.attachServer();
        apps.push(app);
        const authority = app.world.resource(ServerSession).server!;
        const server = makePeer("server", app);
        peers.push(server);
        if (transport === "websocket") {
            const { serveWebSocket } = await import("./bun");
            const seats = new WeakMap<Connection, ClientId>();
            endpoint = serveWebSocket({
                hostname: "127.0.0.1",
                port: 0,
                connect(connection, url) {
                    const path = url?.pathname ?? "";
                    const pending = admissions.has(path) && admissions.get(path) === undefined;
                    const eid = pending ? authority.connect(connection) : undefined;
                    if (eid === undefined) connection.close();
                    else {
                        const id = authority.peers.get(eid)!.clientId;
                        seats.set(connection, id);
                        admissions.set(path, id);
                    }
                },
                disconnect(connection) {
                    const id = seats.get(connection);
                    if (id !== undefined) authority.disconnect(id);
                    seats.delete(connection);
                },
            });
        }
        const regular: Peer[] = [],
            thins: Peer[] = [];
        let nextPeer = 0;
        const join = async (thin = false) => {
            const i = nextPeer++;
            const path = `/client/${i}`;
            let connection: Connection | undefined;
            let proxy: (typeof proxies)[number] | undefined;
            let link: (typeof links)[number] | undefined;
            let socket: WebSocket | undefined;
            let clientApp: App | undefined;
            let linkSeat: ClientId | undefined;
            try {
                if (transport === "link") {
                    link = seededLink(
                        (seed + i) >>> 0,
                        options.faults ?? {
                            minDelay: 0,
                            maxDelay: 0,
                            loss: 0,
                            duplication: 0,
                        },
                    );
                    link.advance(clock);
                    connection = link.b;
                    const eid = authority.connect(link.a);
                    if (eid === undefined) throw new Error(`client[${i}] refused seed=${seed}`);
                    linkSeat = authority.peers.get(eid)!.clientId;
                } else {
                    if (options.proxy) {
                        const { createProxy } = await import("./proxy");
                        proxy = await createProxy(endpoint!.port!, (seed + i) >>> 0);
                    }
                    admissions.set(path, undefined);
                    const clientSocket = new WebSocket(
                        `ws://127.0.0.1:${proxy?.port ?? endpoint!.port}${path}`,
                    );
                    socket = clientSocket;
                    connection = new WebSocketConnection(clientSocket);
                    await new Promise<void>((resolve, reject) => {
                        clientSocket.addEventListener("open", () => resolve(), { once: true });
                        clientSocket.addEventListener(
                            "error",
                            () => reject(new Error(`client[${i}] socket error seed=${seed}`)),
                            { once: true },
                        );
                        clientSocket.addEventListener(
                            "close",
                            () => reject(new Error(`client[${i}] socket closed seed=${seed}`)),
                            { once: true },
                        );
                    });
                    if (admissions.get(path) === undefined || connection.closed)
                        throw new Error(`client[${i}] refused seed=${seed}`);
                }
                const recordingOptions = thin ? undefined : options.recording?.(`client[${i}]`);
                const clientRecorder =
                    recordingOptions && new SessionRecorder(game, "client", recordingOptions);
                const clientConnection = clientRecorder
                    ? clientRecorder.connection(connection)
                    : connection;
                const startup: Plugin = {
                    name: "SessionClient",
                    dependencies: [...game.plugins, MultiplayerPlugin],
                    initialize(world) {
                        world.onDispose(() => clientConnection.close());
                    },
                    systems: thin ? [] : [clientStartup(game, () => clientConnection)],
                };
                clientApp = await createApp({
                    defaults: false,
                    plugins: [...(clientRecorder ? [clientRecorder.plugin] : []), startup],
                });
                const app = clientApp;
                if (disposed)
                    throw new Error(`Session disposed during join: client[${i}] seed=${seed}`);
                const peer = makePeer(
                    `${thin ? "thin" : "client"}[${thin ? i - clients : i}]`,
                    app,
                    clientConnection,
                );
                if (thin) {
                    observeNetwork(app.world, clientConnection);
                    peer.input = new IntentSender(clientConnection);
                    peer.receiver = new ReplicationReceiver(
                        app.world,
                        game.schema,
                        clientConnection,
                    );
                }
                if (proxy) peer.proxy = proxy.controls;
                apps.push(app);
                if (link) links.push(link);
                if (socket) sockets.push(socket);
                if (proxy) proxies.push(proxy);
                if (clientRecorder) recordings.push(clientRecorder);
                peers.push(peer);
                (thin ? thins : regular).push(peer);
                return peer;
            } catch (error) {
                const seat = linkSeat ?? admissions.get(path);
                admissions.delete(path);
                const errors = [error];
                for (const release of [
                    () => {
                        if (seat !== undefined) authority.disconnect(seat);
                    },
                    () => clientApp?.dispose(),
                    () => connection?.close(),
                    () => socket?.close(),
                    () => proxy?.forceClose(),
                ]) {
                    try {
                        release();
                    } catch (cleanupError) {
                        errors.push(cleanupError);
                    }
                }
                for (
                    let round = 0;
                    round < 32 &&
                    ((socket && socket.readyState !== WebSocket.CLOSED) || proxy?.pendingSockets);
                    round++
                )
                    await io();
                if (socket && socket.readyState !== WebSocket.CLOSED)
                    errors.push(
                        new Error(`Join rollback leaked socket: client[${i}] seed=${seed}`),
                    );
                if (proxy) {
                    const { listenerReleased } = await import("./proxy");
                    try {
                        if (!(await listenerReleased(proxy.port)) || proxy.pendingSockets)
                            errors.push(
                                new Error(`Join rollback leaked proxy: client[${i}] seed=${seed}`),
                            );
                    } catch (cleanupError) {
                        errors.push(cleanupError);
                    }
                }
                if (errors.length > 1)
                    throw new AggregateError(
                        errors,
                        `Join rollback failed: client[${i}] seed=${seed}`,
                    );
                throw error;
            } finally {
                admissions.delete(path);
            }
        };
        for (let i = 0; i < clients + thinClients; i++) await join(i >= clients);
        const active = (peer: Peer) => {
            if (disposed) throw failure(peer, "Session disposed");
            if (!peers.includes(peer)) throw new Error(`Foreign session peer seed=${seed}`);
            if (peer.world.signal.aborted) throw failure(peer, "Peer disposed");
        };
        const count = (ticks: number) => {
            if (!Number.isSafeInteger(ticks) || ticks < 0)
                throw new Error("Tick budget must be a nonnegative integer");
        };
        const step = async (peer: Peer, ticks = 1) => {
            active(peer);
            count(ticks);
            for (let i = 0; i < ticks; i++) {
                try {
                    if (thins.includes(peer)) peer.input!.flush(peer.receiver!.flush());
                    else if (peer === server) peer.world.tick();
                    else peer.world.step(Time.FIXED_DT);
                    await io();
                    for (const proxy of proxies) proxy.check();
                } catch (error) {
                    throw failure(peer, `Step failed (${String(error)})`);
                }
            }
        };
        const advance = async (ticks = 1) => {
            active(server);
            count(ticks);
            for (let i = 0; ; i++) {
                for (const peer of peers) {
                    const error = lost(peer);
                    if (error) throw error;
                }
                if (i === ticks) return;
                clock += Time.FIXED_DT * 1000;
                for (const link of links) link.advance(clock);
                for (const peer of [...regular, ...thins, server])
                    if (!retired.has(peer.world)) await step(peer);
            }
        };
        return {
            server,
            clients: regular,
            thinClients: thins,
            /** Connects another simulated client at the current transport time. */
            join() {
                active(server);
                return join();
            },
            /** Advances only this peer: server ticks, client fixed-duration frames, thin drain/ack.
             * Does not advance the link clock. Client frames run preFixed, prediction and presentation. */
            step,
            /** Advances transport time, then all live clients and the server, in that order. */
            advance,
            /** Tests immediately, then after each full transport round, up to the tick budget. */
            async waitFor(peer: Peer, predicate: () => boolean, ticks: number, label: string) {
                active(peer);
                count(ticks);
                for (let i = 0; ; i++) {
                    try {
                        if (predicate()) return;
                    } catch (error) {
                        throw failure(peer, `Wait predicate failed: ${label} (${String(error)})`);
                    }
                    if (i === ticks) throw failure(peer, `Wait failed: ${label}; budget=${ticks}`);
                    await advance();
                }
            },
            async dispose() {
                if (disposed) return;
                disposed = true;
                const errors: Error[] = [];
                for (const recorder of recordings) {
                    try {
                        recorder.finish();
                    } catch (error) {
                        errors.push(failure(server, `Recording write failed (${String(error)})`));
                    }
                }
                for (const peer of [...peers].reverse()) {
                    const error = lost(peer);
                    if (error) errors.push(error);
                    try {
                        peer.dispose();
                    } catch (error) {
                        errors.push(failure(peer, String(error)));
                    }
                }
                for (const proxy of proxies) proxy.stop();
                const port = endpoint?.port;
                try {
                    await endpoint?.stop(true);
                } catch (error) {
                    errors.push(failure(server, `Endpoint stop failed (${String(error)})`));
                }
                if (port !== undefined) {
                    const { listenerReleased } = await import("./proxy");
                    for (const [kind, listenerPort] of [
                        ["endpoint", port],
                        ...proxies.map((proxy) => ["proxy", proxy.port] as const),
                    ] as const) {
                        try {
                            if (!(await listenerReleased(listenerPort)))
                                errors.push(
                                    failure(
                                        server,
                                        `Disposal leaked loopback ${kind} 127.0.0.1:${listenerPort}`,
                                    ),
                                );
                        } catch (error) {
                            errors.push(
                                failure(
                                    server,
                                    `Endpoint release probe failed 127.0.0.1:${listenerPort} (${String(error)})`,
                                ),
                            );
                        }
                    }
                }
                for (
                    let i = 0;
                    i < 32 &&
                    (sockets.some((socket) => socket.readyState !== 3) ||
                        proxies.some((proxy) => proxy.pendingSockets));
                    i++
                )
                    await io();
                for (const peer of peers) {
                    if (!peer.world.signal.aborted || (peer.connection && !peer.connection.closed))
                        errors.push(failure(peer, "Disposal leaked peer"));
                }
                if (authority.peers.size)
                    errors.push(
                        failure(
                            server,
                            `Disposal leaked ${authority.peers.size} connection entities`,
                        ),
                    );
                if (
                    sockets.some((socket) => socket.readyState !== 3) ||
                    endpoint?.pendingWebSockets ||
                    proxies.some((proxy) => proxy.pendingSockets)
                )
                    errors.push(failure(server, "Disposal leaked loopback sockets"));
                // Force cleanup after reporting a failed ownership path, as NetCodeTestWorld does.
                endpoint?.[Symbol.dispose]();
                for (const proxy of proxies) proxy.forceClose();
                for (const app of [...apps].reverse()) app.dispose();
                for (const link of links) link.a.close();
                for (const socket of sockets) socket.close();
                if (errors.length)
                    throw new AggregateError(
                        errors,
                        errors.map((error) => error.message).join("\n"),
                    );
            },
        };
    } catch (error) {
        for (const recorder of recordings) recorder.finish();
        for (const app of [...apps].reverse()) app.dispose();
        for (const link of links) link.a.close();
        for (const socket of sockets) socket.close();
        for (const proxy of proxies) proxy.forceClose();
        await endpoint?.stop(true);
        throw error;
    }
}
