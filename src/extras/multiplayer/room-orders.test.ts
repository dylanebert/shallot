import { expect, test } from "bun:test";
import { component, u32, type World } from "../../engine";
import { RoomBots, RoomModeration } from ".";
import { type ClientId, type Game, ServerSession } from "./game";
import { seededRandom } from "./link";
import { roomHost } from "./room-host";

const Member = component("RoomOrdersMember", { order: u32 });
const MAX = 3;
const HOLD = 100;
/** Weighted so that a held seat often ends for good, and its spent grant is tried both before and
 * after its room empties. */
const ORDER = [
    ...[
        "find",
        "join",
        "drop",
        "drop",
        "quit",
        "resume",
        "wait",
        "add bot",
        "add bot",
        "remove bot",
    ],
    ...["resume spent", "resume spent", "kick", "kick", "end", "end"],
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
    /** Set while the seat is held after a drop. */
    until?: number;
}

interface Room {
    code: string;
    world: World;
    seats: Seat[];
    bots: ClientId[];
    /** Final closes of held seats, newest last, that a late resume is told about. */
    ended: { grant: Grant; until: number; told: [number, string] }[];
}

/** Plays one room server through `steps` random events, comparing it after each with who should hold what. */
async function play(seed: number, steps: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const log: string[] = [];
    const worlds = new Map<World, Set<ClientId>>();
    let running = 0;
    let joined!: { world: World; id: ClientId };
    let now = 0;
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
            worlds.set(world, new Set());
            world.onDispose(() => worlds.delete(world));
        },
        onJoin(world, _eid, _transport, id) {
            worlds.get(world)!.add(id);
            joined = { world, id };
        },
        onLeave(world, _eid, id) {
            worlds.get(world)!.delete(id);
        },
        validateIntent: () => false,
        applyIntent() {},
    };
    const host = roomHost<ReturnType<typeof socket>>(game, {
        reconnectNow: () => now,
        sendToken(connection, seat, resume) {
            connection.grant = { seat, resume };
        },
    });
    let rooms: Room[] = [];
    const spent: Grant[] = [];
    const seats = () => rooms.flatMap((room) => room.seats);
    const pick = <T>(list: T[]): T | undefined => list[draw(Math.max(list.length, 1))];
    const preferHeld = (list: Seat[]) => {
        const away = list.filter((seat) => seat.until !== undefined);
        return away.length && draw(3) ? away : list;
    };
    const size = (room: Room) => room.seats.length + room.bots.length;
    const end = (seat: Seat) => {
        seat.room.seats.splice(seat.room.seats.indexOf(seat), 1);
        spent.push(seat.socket.grant!);
        rooms = rooms.filter((room) => room.seats.length > 0);
    };
    /** The server ends a seat for good. A held one leaves word for its late resume. */
    const finish = (seat: Seat, told: [number, string]) => {
        if (seat.until === undefined) check("an ended socket closes", seat.socket.code, told[0]);
        else if (seat.until > now)
            seat.room.ended = [
                ...seat.room.ended.slice(1 - MAX),
                { grant: seat.socket.grant!, until: seat.until, told },
            ];
        end(seat);
    };
    const expire = () => {
        for (const seat of seats()) if (seat.until !== undefined && seat.until <= now) end(seat);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect({ seed, what, log, got }).toEqual({ seed, what, log, got: want });
    };

    async function join(room?: Room) {
        expire();
        const stream = socket();
        const code = room?.code;
        const open = room ? rooms.includes(room) : undefined;
        const target = room ?? rooms.find((r) => size(r) < MAX);
        await host.connect(stream, code ? { intent: "join", code } : { intent: "joinOrCreate" })
            ?.ready;
        if (open === false || (target && size(target) >= MAX)) {
            check("a full or retired room refuses", stream.closed, true);
            return;
        }
        check("an open room admits", [stream.closed, !!stream.grant], [false, true]);
        const home = target ?? {
            code: host.list().find((r) => !rooms.some((known) => known.code === r.code))!.code,
            world: joined.world,
            seats: [],
            bots: [],
            ended: [],
        };
        if (!target) rooms.push(home);
        home.seats.push({ room: home, id: joined.id, socket: stream });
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
                const grant = pick(spent.slice(-3));
                if (grant) await resume(grant);
            } else if (op === "wait") {
                now += draw(2 * HOLD);
                // The host sweeps on its own timer, so an expired seat can still be listed.
                if (draw(2)) continue;
                host.sweep();
                expire();
            } else if (op === "kick") {
                const room = pick(rooms);
                const target = pick(preferHeld(room?.seats ?? []));
                if (!room || !target) continue;
                const controller = room.world.resource(RoomModeration).controller!;
                const leader = room.seats.find((s) =>
                    room.world.resource(RoomBots).controller!.canManage(s.id),
                );
                if (!leader || leader === target) continue;
                check("the leader kicks", controller.kick(leader.id, target.id), true);
                finish(target, [4003, "Kicked from room"]);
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
                const leader = room?.seats.find((s) => controller!.canManage(s.id));
                if (!room || !leader) continue;
                const fits = size(room) < MAX;
                const added = await controller!.add(leader.id, { seed: i, input() {} });
                check("a bot fills a free seat only", added, fits);
                if (added) room.bots.push(joined.id);
            } else {
                const room = pick(rooms);
                const bot = pick(room?.bots ?? []);
                const controller = room?.world.resource(RoomBots).controller;
                const leader = room?.seats.find((s) => controller!.canManage(s.id));
                if (!room || !leader || bot === undefined) continue;
                check("the leader removes a bot", controller!.remove(leader.id, bot), true);
                room.bots.splice(room.bots.indexOf(bot), 1);
            }
            await Promise.resolve();
            await Promise.resolve();
            check(
                "the listed rooms are those a human still holds a seat in",
                host.list().map((r) => [r.code, r.clients]),
                rooms.map((r) => [r.code, size(r)]),
            );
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
        "stopping closes every seat and World",
        [running, seats().every((s) => s.socket.closed)],
        [0, true],
    );
}

test("every order of joins, drops, resumes, kicks, bots and expiry keeps rooms, seats and Worlds in step", async () => {
    for (let seed = 1; seed <= 300; seed++) await play(seed, 60);
});
