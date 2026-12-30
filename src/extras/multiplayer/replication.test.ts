import { expect, test } from "bun:test";
import { component, entity, f16, f32, i32, u8, u16, u32, vec3, World } from "../../engine";
import {
    Replicate,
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

test("unchanged frames have constant size at 1, 10 and 100 entities", () => {
    expect([1, 10, 100].map((count) => frameSizes(count).unchanged)).toEqual([28, 28, 28]);
});

test("one changed scalar adds only its entity, component, lane bits and value", () => {
    const sizes = [1, 10, 100].map(frameSizes);
    expect(sizes.map((size) => size.scalar)).toEqual([48, 48, 48]);
    expect(sizes.map((size) => size.scalar - size.unchanged)).toEqual([20, 20, 20]);
});
