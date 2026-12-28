import { expect, test } from "bun:test";
import { component, entity, f16, f32, i32, u8, u16, u32, vec3, World } from "../../engine";
import {
    Replicate,
    type ReplicatedRows,
    ReplicationMessageKind,
    ReplicationReceiver,
    ReplicationSender,
    seededLink,
} from ".";

import { encodeIntent, IntentMessageKind } from "./intent";

const Position = component("NetworkTestPosition", { value: vec3, count: u32 });
const Target = component("NetworkTestTarget", { target: entity });
const Secret = component("NetworkTestSecret", { value: f32 });
const schema = [Position, Target, Secret];

function exercise(
    join: number,
    check: (
        server: World,
        client: World,
        receiver: ReplicationReceiver,
        rows: ReplicatedRows,
        expected: Map<number, number[]>,
        tick: number,
        target: number[] | null | undefined,
    ) => void,
) {
    const server = new World();
    const client = new World();
    // Different eid spaces, and later recycled server eids.
    for (let i = 0; i < 7; i++) client.create();
    let body = server.create();
    const owner = server.create();
    server.add(body, Position, { value: [1, 2, 3], count: 0 });
    server.add(body, Replicate);
    server.add(owner, Replicate);
    server.add(owner, Target, { target: body });
    server.add(owner, Secret, { value: 123 });
    const search = process.env.SHALLOT_MULTIPLAYER_SEARCH;
    const configuration = search ? JSON.parse(search) : undefined;
    const faults = configuration?.replication ?? {
        minDelay: 1,
        maxDelay: 8,
        loss: 0.18,
        duplication: 0.35,
    };
    const link = seededLink(configuration?.seed ?? 0x51a1107, faults);
    const rules = [
        new Map([
            [1, [Position, Target]],
            [2, [Position]],
        ]),
    ];
    const sender = new ReplicationSender(server, schema, rules, 1, link.a);
    const expected = new Map<number, Map<number, number[]>>();
    const references = new Map<number, number[] | null | undefined>();
    const confirmed: number[] = [];
    const receiver = new ReplicationReceiver(client, schema, link.b, (tick, rows) => {
        confirmed.push(tick);
        check(server, client, receiver, rows, expected.get(tick)!, tick, references.get(tick));
    });
    try {
        for (let tick = 0; tick < 80; tick++) {
            link.advance(tick);
            if (tick === 24) server.destroy(body);
            if (tick === 25) {
                body = server.create();
                server.add(body, Position);
                server.add(body, Replicate);
                server.storage(Target).target.set(owner, body);
            }
            if (server.has(body, Position)) {
                server.storage(Position).value.set(body, tick / 4, tick, -tick);
                server.storage(Position).count.set(body, tick);
            }
            if (tick === 40) server.remove(owner, Target);
            if (tick === 41) server.add(owner, Target, { target: body });
            server.tick();
            if (tick >= join) {
                const snapshot = new Map<number, number[]>();
                for (const eid of server.query([Position])) {
                    const p = server.get(eid, Position)!;
                    snapshot.set(eid, [...p.value, p.count]);
                }
                const target = server.get(owner, Target)?.target;
                references.set(
                    tick,
                    target === undefined ? undefined : target === 0 ? null : snapshot.get(target)!,
                );
                expected.set(tick, snapshot);
                sender.record(tick);
                sender.flush();
                receiver.flush();
            }
        }
        // Search checks convergence after recovery, not eventual delivery under endless loss.
        if (search) Object.assign(faults, { loss: 0, duplication: 0 });
        for (let time = 80; time < 350; time++) {
            link.advance(time);
            sender.flush(time);
            receiver.flush();
        }
        expect(confirmed).toEqual(Array.from({ length: 80 - join }, (_, i) => i + join));
        expect(link.counts.dropped).toBeGreaterThan(0);
        expect(link.counts.duplicated).toBeGreaterThan(0);
    } finally {
        server.dispose();
        client.dispose();
    }
}

function compare(
    client: World,
    receiver: ReplicationReceiver,
    rows: ReplicatedRows,
    expected: Map<number, number[]>,
) {
    const actual: number[][] = [];
    expect(receiver.entities.size).toBe(rows.size);
    expect([...client.query([Position])].length).toBe(expected.size);
    for (const [id, row] of rows) {
        const eid = receiver.entities.get(id)!;
        const p = client.get(eid, Position);
        expect(client.has(eid, Position)).toBe(row.has(0));
        expect(client.has(eid, Target)).toBe(row.has(1));
        if (p) actual.push([...p.value, p.count]);
    }
    expect(actual).toEqual([...expected.values()]);
}

test("every confirmed tick equals authoritative rows through loss, duplication and reordering", () => {
    exercise(0, (_s, c, r, rows, expected) => compare(c, r, rows, expected));
});

test("entity references resolve in the receiver's eid space across despawn and eid reuse", () => {
    exercise(0, (_s, c, _r, _rows, _expected, _tick, authoritative) => {
        const owners = [...c.query([Target])];
        expect(owners.length).toBe(authoritative === undefined ? 0 : 1);
        if (authoritative === undefined) return;
        const target = c.get(owners[0]!, Target)!.target;
        if (authoritative === null) {
            expect(target).toBe(0);
            return;
        }
        expect(target).not.toBe(0);
        const position = c.get(target, Position)!;
        expect([...position.value, position.count]).toEqual(authoritative);
    });
});

test("an undisclosed component never arrives", () => {
    exercise(0, (_s, c, _r, rows) => {
        expect([...c.query([Secret])]).toEqual([]);
        for (const row of rows.values()) expect(row.has(2)).toBe(false);
    });
});

test("a late join confirms its image cut-over and every subsequent tick exactly once", () => {
    exercise(17, (_s, c, r, rows, expected) => compare(c, r, rows, expected));
});

test("values are resent against acknowledged fields and each recipient has its own disclosure", () => {
    const server = new World();
    const clients = [new World(), new World()];
    try {
        const eid = server.create();
        server.add(eid, Replicate);
        server.add(eid, Position, { value: [1, 2, 3] });
        server.add(eid, Secret, { value: 17 });
        const rules = [
            new Map([
                [1, [Position, Secret]],
                [2, [Position]],
            ]),
        ];
        for (let i = 0; i < 2; i++) {
            const link = seededLink(1, { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 });
            const sender = new ReplicationSender(server, schema, rules, i + 1, link.a);
            const receiver = new ReplicationReceiver(clients[i]!, schema, link.b);
            sender.record(0);
            sender.flush();
            receiver.flush();
            sender.flush();
            server.storage(Position).count.set(eid, 5);
            sender.record(1);
            sender.flush();
            const changed = link.b.receive().at(-1)!;
            sender.record(2);
            sender.flush();
            const resent = link.b
                .receive()
                .find((bytes) => new DataView(bytes.buffer).getUint32(8, true) === 2)!;
            expect(resent.length).toBe(changed.length);
            // Acknowledge the actual delivered tick before recording an unchanged value.
            link.a.send(changed);
            link.a.send(resent);
            receiver.flush();
            sender.flush();
            sender.record(3);
            sender.flush();
            const unchanged = link.b
                .receive()
                .find((bytes) => new DataView(bytes.buffer).getUint32(8, true) === 3)!;
            expect(unchanged.length).toBeLessThan(resent.length);
            expect([...clients[i]!.query([Secret])].length).toBe(i === 0 ? 1 : 0);
            server.storage(Position).count.set(eid, 0);
        }
    } finally {
        server.dispose();
        for (const client of clients) client.dispose();
    }
});

test("retries are paced: a reliable link resends nothing and a stalled or slow peer gets a bounded multiple, not a resend per tick", () => {
    const ticks = 600;
    // drain: ticks between receiver flushes; 0 never acknowledges.
    function run(drain: number) {
        const server = new World(),
            client = new World();
        try {
            const eid = server.create();
            server.add(eid, Replicate);
            server.add(eid, Position);
            const link = seededLink(1, { minDelay: 1, maxDelay: 1, loss: 0, duplication: 0 });
            let frames = 0;
            const counted = {
                close: link.a.close,
                send: (bytes: Uint8Array) => {
                    frames++;
                    link.a.send(bytes);
                },
                receive: () => link.a.receive(),
            };
            const sender = new ReplicationSender(
                server,
                schema,
                [new Map([[1, schema]])],
                1,
                counted,
            );
            const receiver = new ReplicationReceiver(client, schema, link.b);
            for (let tick = 0; tick < ticks; tick++) {
                link.advance(tick);
                server.storage(Position).count.set(eid, tick);
                sender.record(tick);
                sender.flush();
                if (drain && tick % drain === 0) receiver.flush();
            }
            return { frames, confirmed: receiver.confirmed };
        } finally {
            server.dispose();
            client.dispose();
        }
    }
    // Resending every pending frame each tick would send ticks * (ticks + 1) / 2 = 180300.
    expect(run(1).frames).toBe(ticks);
    const slow = run(30);
    expect(slow.frames).toBeLessThan(ticks * 1.1);
    expect(slow.confirmed).toBeGreaterThan(ticks - 60);
    expect(run(0).frames).toBeLessThan(ticks * 4);
});

test("a frame lost twice is resent once later frames are reported held, not after its doubled timeout", () => {
    const server = new World(),
        client = new World();
    try {
        const eid = server.create();
        server.add(eid, Replicate);
        server.add(eid, Position);
        // 100 ms one way: a 12-tick round trip, so the timeout settles at 13 ticks.
        const link = seededLink(1, { minDelay: 6, maxDelay: 6, loss: 0, duplication: 0 });
        let dropped = 0;
        const lossy = {
            close: link.a.close,
            send(bytes: Uint8Array) {
                const tick = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
                if (tick === 100 && dropped < 2) dropped++;
                else link.a.send(bytes);
            },
            receive: () => link.a.receive(),
        };
        const sender = new ReplicationSender(server, schema, [new Map([[1, schema]])], 1, lossy);
        const receiver = new ReplicationReceiver(client, schema, link.b);
        let recovered = -1;
        for (let tick = 0; recovered < 0 && tick < 300; tick++) {
            link.advance(tick);
            server.storage(Position).count.set(eid, tick);
            sender.record(tick);
            sender.flush();
            receiver.flush();
            if (receiver.confirmed >= 100) recovered = tick;
        }
        expect(dropped).toBe(2);
        // The timeout path resends at 113, then 26 ticks later, arriving at 145.
        expect(recovered).toBeLessThan(140);
    } finally {
        server.dispose();
        client.dispose();
    }
});

/** One changing scalar over a link that delays and never loses, except what drop refuses. */
function heldLink(delay: number, drop: (kind: number, tick: number) => boolean) {
    const server = new World(),
        client = new World();
    const eid = server.create();
    server.add(eid, Replicate);
    server.add(eid, Position);
    const link = seededLink(1, { minDelay: delay, maxDelay: delay, loss: 0, duplication: 0 });
    let acknowledgements = 0;
    const end = (transport: typeof link.a, tickOffset: number) => ({
        close: transport.close,
        send(bytes: Uint8Array) {
            const view = new DataView(bytes.buffer, bytes.byteOffset);
            const kind = view.getUint32(0, true);
            if (kind === ReplicationMessageKind.Acknowledgement) acknowledgements++;
            if (!drop(kind, view.getUint32(tickOffset, true))) transport.send(bytes);
        },
        receive: () => transport.receive(),
    });
    const sender = new ReplicationSender(
        server,
        schema,
        [new Map([[1, schema]])],
        1,
        end(link.a, 8),
    );
    const receiver = new ReplicationReceiver(client, schema, end(link.b, 4));
    return {
        client,
        sender,
        receiver,
        get acknowledgements() {
            return acknowledgements;
        },
        /** One server tick; the client drains but does not tick. */
        step(tick: number, record = true) {
            link.advance(tick);
            server.storage(Position).count.set(eid, tick);
            if (record) sender.record(tick);
            sender.flush(tick);
            receiver.flush();
        },
        dispose() {
            server.dispose();
            client.dispose();
        },
    };
}

test("a client whose tick is held reports a missing frame, only when a drain brings one", () => {
    // Prediction holds its World's tick at its bound; frame 100 is what would release it.
    let losses = 3;
    const held = heldLink(6, (kind, tick) => {
        return kind === ReplicationMessageKind.Frame && tick === 100 && losses-- > 0;
    });
    try {
        let recovered = -1;
        for (let tick = 0; recovered < 0 && tick < 300; tick++) {
            const before = held.acknowledgements;
            held.step(tick);
            // The link delivers one new frame a tick, so one drain brings frames and the rest none.
            for (let i = 0; i < 3; i++) held.receiver.flush();
            expect(held.acknowledgements - before).toBeLessThanOrEqual(1);
            if (held.receiver.confirmed >= 100) recovered = tick;
            if (held.client.time.fixedTick < 99) held.client.tick();
        }
        // Each loss costs about one 12-tick round trip once reported, against timeouts of 13, 26
        // and 52 ticks when the client is silent.
        expect(recovered).toBeLessThan(160);
    } finally {
        held.dispose();
    }
});

test("a clean link draws one acknowledgement a tick from a client that ticks, and none while its tick is held until the server repeats itself", () => {
    const clean = heldLink(6, () => false);
    try {
        // The image arrives at tick 6, and its first confirmation comes before the client ticks.
        for (let tick = 0; tick < 100; tick++) {
            clean.step(tick);
            clean.client.tick();
        }
        expect(clean.acknowledgements).toBe(94);
        clean.step(100);
        expect(clean.acknowledgements).toBe(95);
        // Shorter than the retransmission timeout, past which the server repeats itself.
        for (let tick = 101; tick < 106; tick++) clean.step(tick);
        expect(clean.acknowledgements).toBe(95);
        expect(clean.receiver.confirmed).toBe(99);
    } finally {
        clean.dispose();
    }
});

test("a held client answers a repeated frame, so a lost acknowledgement cannot strand the next", () => {
    let acknowledgements = 1;
    let sends = 1;
    const held = heldLink(1, (kind, tick) => {
        if (kind === ReplicationMessageKind.Acknowledgement)
            return tick === 32 && acknowledgements > 0 && !!acknowledgements--;
        return tick === 33 && sends > 0 && !!sends--;
    });
    try {
        for (let tick = 0; tick < 400; tick++) {
            held.step(tick, tick <= 33);
            // The client's first tick acknowledges the image; it is then held until frame 32,
            // and the one tick after that sends the acknowledgement that is lost.
            const { fixedTick } = held.client.time;
            if (fixedTick < 1 || (fixedTick < 2 && held.receiver.confirmed === 32))
                held.client.tick();
        }
        expect([acknowledgements, sends]).toEqual([0, 0]);
        expect(held.receiver.confirmed).toBe(33);
        expect(held.sender.acknowledged).toBe(33);
    } finally {
        held.dispose();
    }
});

test("a lost frame past the acknowledgement window is resent though nothing follows it", () => {
    // Each gap leaves the next recorded tick beyond the 32 an acknowledgement reports held.
    for (const gap of [33, 40, 200]) {
        let sends = 1;
        const sparse = heldLink(
            1,
            (kind, tick) =>
                kind === ReplicationMessageKind.Frame && tick === gap && sends > 0 && !!sends--,
        );
        try {
            for (let tick = 0; tick < gap + 150; tick++) {
                sparse.step(tick, tick === 0 || tick === gap);
                sparse.client.tick();
            }
            expect(sends).toBe(0);
            expect(sparse.sender.acknowledged).toBe(gap);
        } finally {
            sparse.dispose();
        }
    }
});

test("a client that falls behind the acknowledgement window on a lossy link catches up", () => {
    // The image's first send is lost, so the client starts a second behind; then a tenth of the
    // messages are lost each way.
    const behind = Array.from({ length: 10 }, (_, seed) => {
        const server = new World(),
            client = new World();
        try {
            const eid = server.create();
            server.add(eid, Replicate);
            server.add(eid, Position);
            const link = seededLink(seed, { minDelay: 3, maxDelay: 3, loss: 0.1, duplication: 0 });
            let images = 0;
            const lossy = {
                close: link.a.close,
                send(bytes: Uint8Array) {
                    const tick = new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true);
                    if (tick > 0 || images++) link.a.send(bytes);
                },
                receive: () => link.a.receive(),
            };
            const sender = new ReplicationSender(
                server,
                schema,
                [new Map([[1, schema]])],
                1,
                lossy,
            );
            const receiver = new ReplicationReceiver(client, schema, link.b);
            for (let tick = 0; tick < 600; tick++) {
                link.advance(tick);
                server.storage(Position).count.set(eid, tick);
                sender.record(tick);
                sender.flush();
                receiver.flush();
                client.tick();
            }
            return 599 - receiver.confirmed;
        } finally {
            server.dispose();
            client.dispose();
        }
    });
    for (const ticks of behind) expect(ticks).toBeLessThan(100);
});

test("a frame that timed out past the window is resent as soon as it can be reported", () => {
    // Until tick 300 frame 10 is lost, which keeps the window short of frame 60, lost too.
    let now = 0;
    const far = heldLink(
        3,
        (kind, tick) =>
            kind === ReplicationMessageKind.Frame && (tick === 10 || tick === 60) && now < 300,
    );
    try {
        let moved = 0;
        for (; far.receiver.confirmed < 60 && now < 900; now++) {
            far.step(now);
            far.client.tick();
            if (!moved && far.receiver.confirmed === 59) moved = now;
        }
        expect(moved).toBeGreaterThan(300);
        // One round trip of 6 ticks, not what is left of the timeout it doubled to.
        expect(now - 1 - moved).toBeLessThan(15);
    } finally {
        far.dispose();
    }
});

test("a resend the client asked for times the link when no first send could", () => {
    // The image's first send is lost, so every frame up to the window was sent before it could be
    // reported. Frame 40 loses its first three sends, which leaves it only the timeout.
    let images = 1;
    let sends = 3;
    const late = heldLink(3, (kind, tick) => {
        if (kind === ReplicationMessageKind.Image) return images > 0 && !!images--;
        return tick === 40 && sends > 0 && !!sends--;
    });
    try {
        let now = 0;
        for (; late.receiver.confirmed < 40 && now < 400; now++) {
            late.step(now);
            late.client.tick();
        }
        expect(sends).toBe(0);
        // Its third send is at tick 75; the initial timeout alone would wait 60 more.
        expect(now).toBeLessThan(120);
    } finally {
        late.dispose();
    }
});

test("input before the image cannot acknowledge an unconfirmed tick", () => {
    const server = new World(),
        client = new World();
    try {
        const link = seededLink(1, { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 });
        const sender = new ReplicationSender(server, [], [], 1, link.a);
        const receiver = new ReplicationReceiver(client, [], link.b);
        sender.record(0);
        const legacyInput = new Uint8Array(4);
        const input = new Uint8Array([4, 0, 0, 0, 17]);
        link.b.send(legacyInput);
        link.b.send(input);
        const unhandled = sender.flush();
        expect(unhandled).toContainEqual(legacyInput);
        expect(unhandled).toContainEqual(input);
        const operation = encodeIntent(IntentMessageKind.Accepted, [], 42);
        link.a.send(operation);
        expect(receiver.flush()).toEqual([operation]);
        expect(receiver.confirmed).toBe(0);
    } finally {
        server.dispose();
        client.dispose();
    }
});

test("declared widths round-trip signed integers, half floats, vectors and wire references", () => {
    const Values = component("NetworkTestWidths", {
        float: f32,
        half: f16,
        signed: i32,
        unsigned: u32,
        short: u16,
        byte: u8,
        vector: vec3,
        target: entity,
    });
    const server = new World(),
        client = new World();
    try {
        client.create();
        const eid = server.create();
        server.add(eid, Replicate);
        server.add(eid, Values, {
            float: -1.25,
            half: 0.333,
            signed: -2147483648,
            unsigned: 4294967295,
            short: 65535,
            byte: 255,
            vector: [1.5, -2.5, 3.5],
            target: eid,
        });
        const link = seededLink(1, { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 });
        const sender = new ReplicationSender(
            server,
            [Values],
            [new Map([[1, [Values]]])],
            1,
            link.a,
        );
        const receiver = new ReplicationReceiver(client, [Values], link.b);
        sender.record(5);
        sender.flush();
        const image = link.b.receive()[0]!;
        expect(image.length).toBe(77);
        link.a.send(image);
        receiver.flush();
        sender.flush();
        const local = receiver.entities.values().next().value!;
        expect(client.get(local, Values)).toEqual({ ...server.get(eid, Values)!, target: local });
        expect(() => sender.record(5)).toThrow("increasing");
        sender.record(6);
        sender.flush();
        const frame = link.b.receive()[0]!;
        expect(frame.length).toBe(28);
        link.a.send(frame);
        receiver.flush();
        expect(receiver.confirmed).toBe(6);
    } finally {
        server.dispose();
        client.dispose();
    }
});

function frameSizes(entityCount: number) {
    const server = new World(),
        client = new World();
    try {
        let first = 0;
        for (let i = 0; i < entityCount; i++) {
            const eid = server.create();
            if (i === 0) first = eid;
            server.add(eid, Replicate);
            server.add(eid, Position);
            server.add(eid, Secret);
        }
        const schema = [Position, Secret];
        const link = seededLink(1, { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 });
        const sender = new ReplicationSender(server, schema, [new Map([[1, schema]])], 1, link.a);
        const receiver = new ReplicationReceiver(client, schema, link.b);
        function deliver(tick: number) {
            sender.record(tick);
            sender.flush();
            const bytes = link.b.receive()[0]!;
            link.a.send(bytes);
            receiver.flush();
            sender.flush();
            expect(receiver.confirmed).toBe(tick);
            return bytes.length;
        }
        deliver(0);
        const unchanged = deliver(1);
        server.storage(Secret).value.set(first, 1.5);
        const scalar = deliver(2);
        const local = receiver.entities.values().next().value!;
        expect(client.get(local, Secret)!.value).toBe(1.5);
        return { unchanged, scalar };
    } finally {
        server.dispose();
        client.dispose();
    }
}

test("an entity disclosed after the image arrives before it holds any disclosed component", () => {
    const server = new World();
    const client = new World();
    try {
        const link = seededLink(1, { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 });
        const rules = [new Map([[1, [Position]]])];
        const sender = new ReplicationSender(server, [Position], rules, 1, link.a);
        const receiver = new ReplicationReceiver(client, [Position], link.b);
        function deliver(tick: number) {
            sender.record(tick);
            sender.flush();
            receiver.flush();
            sender.flush();
            expect(receiver.confirmed).toBe(tick);
        }
        deliver(0);
        const eid = server.create();
        server.add(eid, Replicate);
        deliver(1);
        const [local] = receiver.entities.values();
        expect(local).toBeDefined();
        expect(client.has(local!, Position)).toBe(false);
        server.add(eid, Position, { value: [1, 2, 3], count: 4 });
        deliver(2);
        expect(client.get(local!, Position)).toEqual({ value: [1, 2, 3], count: 4 });
    } finally {
        server.dispose();
        client.dispose();
    }
});

test("unchanged frames have constant size at 1, 10 and 100 entities", () => {
    expect([1, 10, 100].map((count) => frameSizes(count).unchanged)).toEqual([28, 28, 28]);
});

test("one changed scalar adds only its entity, component, lane bits and value", () => {
    const sizes = [1, 10, 100].map(frameSizes);
    expect(sizes.map((size) => size.scalar)).toEqual([48, 48, 48]);
    expect(sizes.map((size) => size.scalar - size.unchanged)).toEqual([20, 20, 20]);
});
