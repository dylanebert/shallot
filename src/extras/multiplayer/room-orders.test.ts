import { expect, test } from "bun:test";
import { component, u32, type World } from "../../engine";
import { RoomBots, RoomModeration } from ".";
import { type ClientId, type Game, type PlayerId, ServerSession } from "./game";
import { seededRandom } from "./link";
import { roomHost } from "./room-host";

const Member = component("RoomOrdersMember", { order: u32 });
const MAX = 3;
const HOLD = 100;
/** How long a private code waits for its claim, and for its creator first. */
const CLAIM = 60_000;
const CREATOR = 30_000;
/** Weighted so that a held seat often ends for good, and its spent grant is tried both before and
 * after its room empties. */
const ORDER = [
    ...["find", "find", "join", "join", "join", "join", "answer", "answer", "answer", "abandon"],
    ...["drop", "drop", "quit", "resume", "resume", "wait", "wait", "wait long"],
    ...["add bot", "add bot", "remove bot", "kick", "kick", "kick", "promote", "end", "end"],
    ...["resume spent", "resume spent", "resume spent", "resume wrong"],
    ...["reserve", "claim", "claim"],
];

interface Grant {
    seat: string;
    resume: string;
}

function socket() {
    return {
        closed: false,
        code: undefined as number | undefined,
        reason: undefined as string | undefined,
        grant: undefined as Grant | undefined,
        get closeCode() {
            return this.code;
        },
        close(code?: number, reason?: string) {
            if (this.closed) return;
            this.closed = true;
            this.code = code;
            this.reason = reason;
        },
        send() {},
        receive: () => [],
    };
}

/** A human seat as its player understands it. */
interface Seat {
    room: Room;
    id: ClientId;
    socket: ReturnType<typeof socket>;
    player?: PlayerId;
    /** Set while the seat is held after a drop. */
    until?: number;
}

/** A join the game has not answered. It takes a place, and is not listed. */
interface Pending {
    room: Room;
    socket: ReturnType<typeof socket>;
    answer(admitted: boolean): void;
    settled?: Promise<void>;
    signal: AbortSignal;
    player: PlayerId;
}

interface Room {
    code: string;
    private: boolean;
    /** Until the first admission, a private room's creator. */
    reservation?: Code;
    world: World;
    /** In join order, which leadership follows. */
    seats: Seat[];
    pending: Pending[];
    leader?: Seat;
    excluded: Set<PlayerId>;
    bots: ClientId[];
    /** Final closes of held seats, newest last, that a late resume is told about. */
    ended: { grant: Grant; until: number; told: [number, string] }[];
}

type Answer = { playerId: PlayerId } | { reason: string };

interface Code {
    code: string;
    creator: string;
    issuedAt: number;
}

/** Plays one room server through `steps` random events, comparing it after each with who should hold what. */
async function play(seed: number, steps: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const log: string[] = [];
    const worlds = new Map<World, Set<ClientId>>();
    let running = 0;
    let created!: World;
    let asked!: AbortSignal;
    let joined!: { world: World; id: ClientId };
    let now = 0;
    /** Each seat's end as the game was told it, and as it should be. */
    let left: [ClientId, number | undefined][] = [];
    let leaving: [ClientId, number | undefined][] = [];
    const authenticated = draw(2) === 0;
    const maxRooms = [undefined, 1, 3][draw(3)];
    const maxPrivateRooms = [undefined, 0, 1][draw(3)];
    let gate: PromiseWithResolvers<Answer> | undefined;
    const game: Game = {
        plugins: [
            {
                name: "RoomOrders",
                components: [Member],
                recovery: "stateless",
                initialize(world) {
                    running++;
                    world.onDispose(() => running--);
                },
            },
        ],
        schema: [Member],
        maxClients: MAX,
        reconnectMs: HOLD,
        rules: () => [],
        onCreate(world) {
            created = world;
            worlds.set(world, new Set());
            world.onDispose(() => worlds.delete(world));
        },
        onJoin(world, _eid, _transport, id) {
            worlds.get(world)!.add(id);
            joined = { world, id };
        },
        onLeave(world, _eid, id, _player, code) {
            worlds.get(world)?.delete(id);
            left.push([id, code]);
        },
        validateIntent: () => false,
        applyIntent() {},
        ...(authenticated && {
            onAuth: async (credential: string | null, signal: AbortSignal) => {
                asked = signal;
                if (gate) {
                    const { promise } = gate;
                    gate = undefined;
                    return promise;
                }
                if (credential === "throw") throw new Error(credential);
                return credential === "refuse"
                    ? { reason: "Not today" }
                    : { playerId: credential! };
            },
        }),
    };
    const host = roomHost<ReturnType<typeof socket>>(game, {
        maxRooms,
        maxPrivateRooms,
        reservationNow: () => now,
        reconnectNow: () => now,
        sendToken(connection, seat, resume) {
            connection.grant = { seat, resume };
        },
    });
    let rooms: Room[] = [];
    let codes: Code[] = [];
    const spent: Grant[] = [];
    const pending = () => rooms.flatMap((room) => room.pending);
    const seats = () => rooms.flatMap((room) => room.seats);
    const pick = <T>(list: T[]): T | undefined => list[draw(Math.max(list.length, 1))];
    const preferHeld = (list: Seat[]) => {
        const away = list.filter((seat) => seat.until !== undefined);
        return away.length && draw(3) ? away : list;
    };
    const size = (room: Room) => room.seats.length + room.pending.length + room.bots.length;
    const full = () => maxRooms !== undefined && rooms.length + codes.length >= maxRooms;
    const retire = (room: Room) => {
        if (room.seats.length || room.pending.length) return;
        rooms = rooms.filter((other) => other !== room);
        for (const bot of room.bots) leaving.push([bot, undefined]);
    };
    const end = (seat: Seat, code = seat.socket.code) => {
        const { room } = seat;
        room.seats.splice(room.seats.indexOf(seat), 1);
        if (room.leader === seat) room.leader = room.seats[0];
        spent.push(seat.socket.grant!);
        leaving.push([seat.id, code]);
        retire(room);
    };
    /** The seat that may act for its room: the leader, while connected. */
    const acting = (room: Room | undefined) =>
        room?.leader?.until === undefined ? room?.leader : undefined;
    /** The server ends a seat for good. A held one leaves word for its late resume. */
    const finish = (seat: Seat, told: [number, string]) => {
        if (seat.until === undefined) check("an ended socket closes", seat.socket.code, told[0]);
        else if (seat.until > now)
            seat.room.ended = [
                ...seat.room.ended.slice(1 - MAX),
                { grant: seat.socket.grant!, until: seat.until, told },
            ];
        end(seat, told[0]);
    };
    const expire = () => {
        for (const seat of seats()) if (seat.until !== undefined && seat.until <= now) end(seat);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-12).join(", ")}`).toEqual(want);
    };

    function admitted(room: Room, stream: ReturnType<typeof socket>, player?: PlayerId) {
        check("an open room admits", [stream.closed, !!stream.grant], [false, true]);
        const seat = { room, id: joined.id, socket: stream, player };
        room.seats.push(seat);
        room.leader ??= seat;
        room.reservation = undefined;
    }

    /** The game's answer to a join: a seat, unless it refused or the room excludes the player. */
    function answered(wait: Pending, player: PlayerId) {
        const { room, socket } = wait;
        room.pending.splice(room.pending.indexOf(wait), 1);
        const refusal: Record<string, [number, string]> = {
            refuse: [4002, "Not today"],
            throw: [1008, "Admission refused"],
        };
        const told =
            refusal[player] ?? (room.excluded.has(player) ? [1008, "Kicked from room"] : undefined);
        if (!told) return admitted(room, socket, player);
        check("a refused join closes with its reason", [socket.code, socket.reason], told);
        retire(room);
    }

    async function join(room?: Room, code?: Code, creator = "", again?: Pending, as?: PlayerId) {
        expire();
        const stream = again?.socket ?? socket();
        const named = room?.code ?? code?.code;
        const wait =
            authenticated && (again || draw(3) === 0) ? Promise.withResolvers<Answer>() : undefined;
        gate = wait;
        codes = codes.filter((c) => c.issuedAt + CLAIM > now);
        const target = named
            ? rooms.find((r) => r.code === named)
            : rooms.find((r) => !r.private && size(r) < MAX);
        // A player may take several seats, and often does so beside another who leads.
        const beside = draw(2) ? target?.seats.find((seat) => seat !== target.leader) : undefined;
        const player =
            as ??
            beside?.player ??
            pick(["a", "b", "c", ...(wait || draw(2) ? [] : ["refuse", "throw"])])!;
        const claimed = code && codes.includes(code) ? code : undefined;
        const reservation = target?.reservation ?? claimed;
        const reserved =
            reservation && now < reservation.issuedAt + CREATOR && creator !== reservation.creator;
        const attempt = host.connect(
            stream,
            named
                ? { intent: "join", code: named.toLowerCase(), creator, credential: player }
                : { intent: "joinOrCreate", credential: player },
        );
        const refusal =
            named && reserved
                ? 4001
                : named && !target && !claimed
                  ? 1008
                  : target && size(target) >= MAX
                    ? 1013
                    : !named && !target && full()
                      ? 4004
                      : undefined;
        if (refusal) {
            check("a join that finds no place is refused", stream.code, refusal);
            return;
        }
        check("a join that finds a place is not refused", stream.closed, false);
        if (wait) {
            for (let i = 0; gate && i < 1000; i++) await Promise.resolve();
            check("the game is asked about a join", gate, undefined);
        } else await attempt?.ready;
        codes = codes.filter((c) => c !== claimed);
        const home: Room = target ?? {
            code: named ?? "",
            private: !!claimed,
            reservation: claimed,
            world: created,
            seats: [],
            bots: [],
            pending: [],
            excluded: new Set(),
            ended: [],
        };
        if (!target) {
            home.code ||=
                host.list().find((r) => !rooms.some((other) => other.code === r.code))?.code ?? "";
            rooms.push(home);
        }
        const held: Pending = {
            room: home,
            socket: stream,
            player,
            settled: attempt?.ready,
            signal: asked,
            answer(admit) {
                wait!.resolve(admit ? { playerId: player } : { reason: "Not today" });
            },
        };
        if (!authenticated) return admitted(home, stream);
        home.pending.push(held);
        if (!wait) answered(held, player);
        else await Promise.resolve();
    }

    /** Each way a live grant is presented wrongly, which leaves it unspent. */
    function resumeWrong(seat: Seat) {
        if (seat.until !== undefined && seat.until <= now) return;
        expire();
        const { grant } = seat.socket;
        for (const wrong of [
            { seat: "another seat" },
            { resume: "another token" },
            { intent: "join", code: "another room" },
        ]) {
            const stream = socket();
            host.connect(stream, { intent: "joinOrCreate", ...grant, ...wrong });
            check("a grant is for one seat of one room", stream.code, 1008);
        }
    }

    async function resume(grant: Grant, seat?: Seat) {
        expire();
        const stream = socket();
        const live = seat && seats().includes(seat) ? seat : undefined;
        const told = rooms
            .flatMap((room) => room.ended)
            .find((close) => close.grant === grant && close.until > now);
        const before = seat?.socket;
        host.connect(stream, { intent: "joinOrCreate", ...grant });
        if (!live) {
            check(
                "a spent grant is refused, with the final close if its room still holds one",
                [stream.code, stream.reason],
                told?.told ?? [1008, "Invalid or expired reconnection token"],
            );
            return;
        }
        check("a seat's own grant resumes it", [stream.closed, !!stream.grant], [false, true]);
        if (live.until === undefined) check("the stale socket closes", before!.closed, true);
        spent.push(grant);
        live.socket = stream;
        live.until = undefined;
    }

    try {
        for (let i = 0; i < steps; i++) {
            const op = pick(ORDER)!;
            log.push(op);
            if (op === "find") await join();
            else if (op === "join") await join(pick(rooms));
            else if (op === "drop") {
                const seat = pick(seats().filter((s) => s.until === undefined));
                if (!seat) continue;
                seat.socket.close(1006);
                host.leave(seat.socket);
                seat.until = now + HOLD;
            } else if (op === "quit") {
                const seat = pick(seats().filter((s) => s.until === undefined));
                if (!seat) continue;
                seat.socket.close(4000);
                host.leave(seat.socket, false);
                end(seat);
            } else if (op === "resume") {
                const seat = pick(seats());
                if (seat) await resume(seat.socket.grant!, seat);
            } else if (op === "resume spent") {
                const told = rooms.flatMap((room) => room.ended).map((close) => close.grant);
                const grant = pick(draw(2) && told.length ? told : spent.slice(-3));
                if (grant) await resume(grant);
            } else if (op === "resume wrong") {
                const seat = pick(seats());
                if (seat) resumeWrong(seat);
            } else if (op === "reserve") {
                codes = codes.filter((c) => c.issuedAt + CLAIM > now);
                const taken = codes.length + rooms.filter((r) => r.private).length;
                const code = host.reserve();
                const refused = full() || taken >= (maxPrivateRooms ?? Number.POSITIVE_INFINITY);
                check("a code takes a room's place", typeof code === "string", refused);
                if (typeof code === "object") codes.push({ ...code, issuedAt: now });
            } else if (op === "claim") {
                const code = pick(codes);
                if (code) await join(undefined, code, draw(3) ? code.creator : "");
            } else if (op === "answer") {
                const wait = pick(pending());
                if (!wait) continue;
                const admit = draw(4) > 0;
                wait.answer(admit);
                await wait.settled;
                answered(wait, admit ? wait.player : "refuse");
            } else if (op === "abandon") {
                const wait = pick(pending());
                if (!wait) continue;
                const reused = draw(2) > 0;
                if (!reused) wait.socket.close(1006);
                host.leave(wait.socket);
                check("leaving aborts the join's answer", wait.signal.aborted, true);
                wait.room.pending.splice(wait.room.pending.indexOf(wait), 1);
                retire(wait.room);
                // The answer to the join it gave up comes during its next one.
                if (reused) await join(undefined, undefined, "", wait);
                wait.answer(true);
                await wait.settled;
            } else if (op === "wait" || op === "wait long") {
                now += draw(op === "wait" ? 2 * HOLD : CREATOR + 5000);
                // The host sweeps on its own timer, so an expired seat can still be listed.
                if (draw(2)) continue;
                host.sweep();
                expire();
            } else if (op === "kick") {
                const room = pick(rooms);
                const target = pick(preferHeld(room?.seats ?? []));
                if (!room || !target) continue;
                const controller = room.world.resource(RoomModeration).controller!;
                const other = pick(room.seats)!;
                if (other !== acting(room))
                    check("no other seat kicks", controller.kick(other.id, target.id), false);
                const leader = acting(room);
                if (!leader) continue;
                const same = (seat: Seat) =>
                    seat === target || (!!target.player && seat.player === target.player);
                const kicks = !same(leader);
                check(
                    "the leader kicks any player but itself",
                    controller.kick(leader.id, target.id),
                    kicks,
                );
                if (!kicks) continue;
                if (target.player) room.excluded.add(target.player);
                for (const seat of room.seats.filter(same))
                    finish(seat, [4003, "Kicked from room"]);
                if (draw(2)) await join(room, undefined, "", undefined, target.player);
            } else if (op === "promote") {
                const room = pick(rooms);
                const from = pick(room?.seats ?? []);
                const to = pick(room?.seats ?? []);
                if (!room || !from || !to) continue;
                const can = from === acting(room) && to !== from && to.until === undefined;
                check(
                    "a connected leader promotes another connected human",
                    room.world.resource(RoomModeration).controller!.promote(from.id, to.id),
                    can,
                );
                if (can) room.leader = to;
            } else if (op === "end") {
                const seat = pick(preferHeld(seats()));
                if (!seat) continue;
                const { server } = seat.room.world.resource(ServerSession);
                server!.disconnect(seat.id, 4999, "Session ended");
                if (seat.until === undefined) host.leave(seat.socket);
                finish(seat, [4999, "Session ended"]);
            } else if (op === "add bot") {
                const room = pick(rooms);
                const controller = room?.world.resource(RoomBots).controller;
                const leader = acting(room);
                if (!room || !leader) continue;
                const fits = size(room) < MAX;
                const other = pick(room.seats)!;
                if (other !== leader)
                    check(
                        "no other seat adds or removes a bot",
                        [
                            await controller!.add(other.id, { seed: i, input() {} }),
                            room.bots.some((bot) => controller!.remove(other.id, bot)),
                        ],
                        [false, false],
                    );
                const added = await controller!.add(leader.id, { seed: i, input() {} });
                check("a bot fills a free seat only", added, fits);
                if (added) room.bots.push(joined.id);
            } else {
                const room = pick(rooms);
                const bot = pick(room?.bots ?? []);
                const controller = room?.world.resource(RoomBots).controller;
                const leader = acting(room);
                if (!room || !leader || bot === undefined) continue;
                check("the leader removes a bot", controller!.remove(leader.id, bot), true);
                room.bots.splice(room.bots.indexOf(bot), 1);
                leaving.push([bot, undefined]);
            }
            await Promise.resolve();
            await Promise.resolve();
            check(
                "the listed rooms are the public ones a human still holds a place in",
                host.list().map((r) => [r.code, r.clients]),
                rooms.filter((r) => !r.private).map((r) => [r.code, size(r) - r.pending.length]),
            );
            check(
                "the first human leads, until it leaves or promotes another",
                rooms.map((r) => r.world.resource(ServerSession).server!.leader),
                rooms.map((r) => r.leader?.id),
            );
            check(
                "only a connected leader manages",
                rooms.map((r) =>
                    r.seats
                        .filter((s) => r.world.resource(RoomBots).controller!.canManage(s.id))
                        .map((s) => s.id),
                ),
                rooms.map((r) => [acting(r)?.id].filter((id) => id !== undefined)),
            );
            const byId = (a: [number, unknown], b: [number, unknown]) => a[0] - b[0];
            check("each seat leaves once, with what ended it", left.sort(byId), leaving.sort(byId));
            left = [];
            leaving = [];
            check(
                "each room's World holds its occupants",
                [...worlds].map(([, ids]) => [...ids].sort()),
                rooms.map((r) => [...r.seats.map((s) => s.id), ...r.bots].sort()),
            );
            check(
                "one World runs for each room and each bot",
                running,
                rooms.reduce((total, r) => total + 1 + r.bots.length, 0),
            );
            check(
                "every seated socket is open",
                seats().filter((s) => s.until === undefined && s.socket.closed).length,
                0,
            );
        }
    } finally {
        host.stop();
    }
    check(
        "stopping aborts every answer awaited",
        pending().filter((wait) => !wait.signal.aborted).length,
        0,
    );
    check(
        "stopping closes every seat and World",
        [running, [...seats(), ...pending()].every((s) => s.socket.closed)],
        [0, true],
    );
}

test("every order of joins, drops, resumes, kicks, bots and expiry keeps rooms, seats and Worlds in step", async () => {
    for (let seed = 1; seed <= 200; seed++) await play(seed, 60);
});
