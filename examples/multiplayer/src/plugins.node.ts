import { expect, setDefaultTimeout, test } from "bun:test";
import { Body, BodyType, Character, GlobalTransform, Time, Transform } from "@dylanebert/shallot";
import { InterpolationTarget } from "@dylanebert/shallot/multiplayer";
import { createSession } from "@dylanebert/shallot/multiplayer/testing";
import { readRenderGlobalTransform } from "@dylanebert/shallot/rendering";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { ClientSession, GAME, scene } from "./network";
import { LocalPlayer, Player, PlayerInput } from "./player";

setDefaultTimeout(TIMEOUT.node);
for (const simulated of [false, true]) {
    test(`a server and two clients move separate avatars and push the shared server-owned cubes${simulated ? " at 100 ms and 2% loss" : ""}`, async () => {
        const session = await createSession(GAME, {
            seed: 10,
            clients: 2,
            faults: {
                minDelay: simulated ? 50 : 0,
                maxDelay: simulated ? 50 : 0,
                loss: simulated ? 0.02 : 0,
                duplication: 0,
            },
        });
        try {
            const server = session.server;
            const clients = session.clients.map((peer) => {
                peer.world.step(0);
                return peer.world.resource(ClientSession).client!;
            });
            const arena = scene(server.world);
            await session.advance(20);
            const before = arena.cubes.map(
                (cube) => server.world.get(cube, GlobalTransform)!.translation,
            );
            const display = new Float32Array(12);
            const viewer = clients[0]!.world;
            const remotePlayer = scene(viewer).players[1]!.player;
            let interpolationLag = 0;
            for (let i = 0; i < 150; i++) {
                for (const [slot, client] of clients.entries()) {
                    if (slot === 1 && i < 45) continue;
                    client.record([slot === 0 ? 0 : 1, slot === 0 ? 1 : 0.65, 0, 0, 0, 0, 0, 0]);
                }
                await session.advance();
                readRenderGlobalTransform(viewer, remotePlayer, display);
                interpolationLag = Math.max(
                    interpolationLag,
                    viewer.storage(GlobalTransform).translation.x.get(remotePlayer) - display[0]!,
                );
            }
            const pos = server.world.storage(GlobalTransform).translation;
            expect(pos.z.get(arena.players[0]!.player)).toBeLessThan(13);
            expect(pos.x.get(arena.players[1]!.player)).toBeGreaterThan(6);
            expect(
                arena.cubes.some(
                    (cube, i) =>
                        Math.hypot(
                            pos.x.get(cube) - before[i]![0],
                            pos.z.get(cube) - before[i]![2],
                        ) > 0.25,
                ),
            ).toBe(true);
            expect(interpolationLag).toBeGreaterThan(0.01);
            expect(clients.map((c) => c.slot)).toEqual([0, 1]);
            for (const client of clients)
                expect(
                    scene(client.world).cubes.every((cube) => client.prediction.predicted(cube)),
                ).toBe(true);
            expect(
                arena.cubes.every(
                    (cube) => server.world.storage(Body).type.get(cube) === BodyType.Dynamic,
                ),
            ).toBe(true);
            for (const [slot, client] of clients.entries()) {
                const own = scene(client.world).players[slot]!.player;
                const remote = scene(client.world).players[1 - slot]!.player;
                expect(client.prediction.predicted(own)).toBe(true);
                expect(client.prediction.predicted(remote)).toBe(false);
                expect(client.world.has(remote, InterpolationTarget)).toBe(true);
                expect(client.world.has(own, Character)).toBe(true);
                for (const component of [Character, Player, PlayerInput])
                    expect(client.world.has(remote, component)).toBe(false);
            }
        } finally {
            await session.dispose();
        }
    });
}

test("the local camera follows its avatar's interpolated placement between fixed ticks", async () => {
    const session = await createSession(GAME, { seed: 10, clients: 1 });
    try {
        const peer = session.clients[0]!;
        peer.world.step(0);
        const client = peer.world.resource(ClientSession).client!;
        const { player, eye } = scene(peer.world).players[client.slot]!;
        peer.world.add(player, LocalPlayer);
        peer.world.storage(LocalPlayer).camera.set(player, eye);
        for (let i = 0; i < 60; i++) {
            client.record([0, 1, 0, 0, 0, 0, 0, 0]);
            await session.advance();
        }
        const z: number[] = [];
        for (let i = 0; i < 12; i++) {
            client.record([0, 1, 0, 0, 0, 0, 0, 0]);
            peer.world.step(Time.FIXED_DT / 2);
            z.push(peer.world.storage(Transform).translation.z.get(eye));
        }
        for (let i = 1; i < z.length; i++) expect(z[i]).toBeLessThan(z[i - 1]!);
    } finally {
        await session.dispose();
    }
});

test("a seat is clear while empty, and its next player starts where the seat does, at rest", async () => {
    const session = await createSession(GAME, { seed: 3, clients: 2 });
    try {
        const { world } = session.server;
        const { player } = scene(world).players[1]!;
        const pose = () => world.get(player, GlobalTransform)!.translation;
        const enabled = (seat: number) =>
            world.storage(Body).isEnabled.get(scene(world).players[seat]!.player);
        await session.advance(30);
        const start = pose();
        expect([0, 1, 2, 3].map(enabled)).toEqual([1, 1, 0, 0]);
        // Walking off, looking away and mid-jump.
        const { client } = session.clients[1]!.world.resource(ClientSession);
        client!.record([0, 1, 1.5, 0.3, 0, 5, 0, 0]);
        await session.advance(20);
        const left = pose();
        expect(Math.hypot(left[0] - start[0], left[2] - start[2])).toBeGreaterThan(0.5);
        session.clients[1]!.dispose();
        await session.advance(20);
        expect(enabled(1)).toBe(0);
        const late = await session.join();
        for (let tick = 0; tick < 30; tick++) {
            await session.advance();
            if (!enabled(1)) continue;
            const [x, y, z] = pose();
            expect([x, z]).toEqual([start[0], start[2]]);
            expect(y).toBeLessThan(1.46);
        }
        const fresh = late.world.resource(ClientSession).client!;
        expect(fresh.slot).toBe(1);
        const seen = late.world.get(scene(late.world).players[1]!.player, GlobalTransform)!;
        expect(seen.translation[0]).toBeCloseTo(start[0], 3);
        expect(seen.translation[2]).toBeCloseTo(start[2], 3);
    } finally {
        await session.dispose();
    }
});
