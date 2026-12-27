import { expect, setDefaultTimeout, test } from "bun:test";
import { Body, GlobalTransform, qRotate, Shape, Transform, type World } from "@dylanebert/shallot";
import { createSession } from "@dylanebert/shallot/multiplayer/testing";
import {
    applyLinearImpulseToCenter,
    getBodyTransform,
    getContactData,
    isAwake,
    setTransform,
} from "@dylanebert/shallot/standard/physics";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { EDGE_CUBE_START, EDGE_GAME } from "../tests/edge-fixture";
import { ArenaPlugin, startPosition, startView } from "./arena";
import { GrabHand, HeldCube } from "./cubes";
import { ClientSession, GAME, scene } from "./network";
import { Player } from "./player";

setDefaultTimeout(TIMEOUT.node);

const GRAB = [0, 0, 0, -0.39, 0, 0, 1, 0];
const COUNTER_GRAB = [0, 0, Math.PI, -0.39, 0, 0, 1, 0];
const fixture = {
    ...GAME,
    plugins: [
        ...GAME.plugins,
        {
            name: "Isolated grab subject",
            dependencies: [ArenaPlugin],
            recovery: "stateless" as const,
            initialize(world: World) {
                const { cubes, players } = scene(world);
                world.storage(Transform).translation.set(cubes[0]!, 7, 0.9, 12);
                for (const [seat, [x, z]] of [
                    [7, 15],
                    [10, 10],
                    [7, 9],
                    [11, 13],
                ].entries())
                    world.storage(Transform).translation.set(players[seat]!.player, x!, 1.45, z!);
            },
        },
    ],
};
const sessionWithFour = (observe?: (world: World) => void) =>
    createSession(
        observe
            ? {
                  ...fixture,
                  plugins: [
                      ...fixture.plugins,
                      {
                          name: "ObserveCubes",
                          recovery: "stateless",
                          systems: [{ name: "observe", group: "postFixed", update: observe }],
                      },
                  ],
              }
            : fixture,
        {
            // Both presses of a simultaneous grab reach the server on one tick under this seed.
            seed: 11,
            clients: 4,
            faults: { minDelay: 50, maxDelay: 50, loss: 0.02, duplication: 0 },
        },
    );
const client = ({ world }: { world: World }) => world.resource(ClientSession).client!;
const holder = (world: World) => world.get(scene(world).cubes[0]!, HeldCube)!.seat;
const pose = (world: World, cube = scene(world).cubes[0]!) => world.get(cube, GlobalTransform)!;
const distance = (a: readonly number[], b: readonly number[]) =>
    Math.hypot(a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!);
function worldPoint(
    { translation, rotation }: ReturnType<typeof pose>,
    x: number,
    y: number,
    z: number,
) {
    const offset = qRotate(...rotation, x, y, z);
    return translation.map((v, i) => v + offset[i]!);
}
function cornerDrift(from: ReturnType<typeof pose>, to: ReturnType<typeof pose>) {
    let max = 0;
    for (const x of [-0.4, 0.4])
        for (const y of [-0.4, 0.4])
            for (const z of [-0.4, 0.4])
                max = Math.max(max, distance(worldPoint(from, x, y, z), worldPoint(to, x, y, z)));
    return max;
}

test("simultaneous grabs reconcile to the lower seat without taking the cube back", async () => {
    let authority: World;
    const pressedAt: number[] = [];
    const session = await sessionWithFour((world) => {
        if (world !== authority) return;
        for (const [i, slot] of [0, 2].entries())
            if (world.get(scene(world).players[slot]!.player, GrabHand)!.consumed)
                pressedAt[i] ??= world.time.fixedTick;
    });
    authority = session.server.world;
    try {
        await session.advance(30);
        const worlds = [authority, ...session.clients.map(({ world }) => world)];
        const histories = worlds.map(() => [] as number[]);
        client(session.clients[0]!).record(GRAB);
        client(session.clients[2]!).record(COUNTER_GRAB);
        for (let i = 0; i < 45; i++) {
            await session.advance();
            for (const [i, world] of worlds.entries()) {
                const history = histories[i]!;
                const value = holder(world);
                if (history.at(-1) !== value) history.push(value);
            }
        }
        expect(pressedAt).toHaveLength(2);
        expect(pressedAt[0]).toBe(pressedAt[1]!);
        expect(histories).toEqual([[0, 1], [1], [0, 1], [3, 1], [0, 1]]);
        const before = worlds.map((world) => pose(world).translation[0]!);
        // Change the aim after many corrections: every World still has to move the held body.
        client(session.clients[0]!).record([0, 0, -0.55, 0, 0, 0, 1, 0]);
        // The cube swings freely from the grabbed point, so a one-tick turn takes seconds to die out.
        await session.advance(360);
        const resting = worlds.map((world) => pose(world));
        for (const [i, world] of worlds.entries()) {
            expect(holder(world)).toBe(1);
            const current = pose(world);
            expect(current.translation[0]! - before[i]!).toBeGreaterThan(0.5);
            const { target, anchor } = world.get(scene(world).cubes[0]!, HeldCube)!;
            expect(distance(worldPoint(current, ...anchor), target), `World ${i}`).toBeLessThan(
                0.05,
            );
        }
        // Sample consecutive prediction rounds while corrections keep arriving.
        let drift = 0;
        for (let tick = 0; tick < 30; tick++) {
            await session.advance();
            for (const [i, world] of worlds.entries())
                drift = Math.max(drift, cornerDrift(resting[i]!, pose(world)));
        }
        expect(drift).toBeLessThan(0.01);
    } finally {
        await session.dispose();
    }
});

test("a held cube does not chatter against the pile under link faults", async () => {
    const session = await createSession(GAME, {
        clients: 2,
        seed: 10,
        faults: { minDelay: 50, maxDelay: 50, loss: 0.02, duplication: 0 },
    });
    const { world } = session.server;
    const { cubes } = scene(world);
    const aim = startView(0);
    try {
        await session.advance(30);
        const input = client(session.clients[0]!);
        input.record([0, 0, aim.yaw, aim.pitch, 0, 0, 1, 0]);
        await session.advance(60);
        const index = cubes.findIndex((cube) => world.get(cube, HeldCube)!.seat === 1);
        expect(index).toBeGreaterThanOrEqual(0);
        const held = cubes[index]!;
        input.record([0, 0, aim.yaw, 0.25, 0, 0, 1, 0]);
        await session.advance(35);
        input.record([0, 1, aim.yaw, 0.25, 0, 0, 1, 0]);
        await session.advance(14);
        input.record([0, 0, 0.45, 0.25, 0, 0, 1, 0]);
        await session.advance(45);
        input.record([0, 0, 0.45, -0.04, 0, 0, 1, 0]);
        await session.advance(100);
        let contacts = 0;
        const worlds = [world, ...session.clients.map((peer) => peer.world)];
        const rest = worlds.map((w) => pose(w, scene(w).cubes[index]!));
        let drift = 0;
        for (let tick = 0; tick < 30; tick++) {
            await session.advance();
            if (cubes.some((cube) => cube !== held && getContactData(world, held, cube)))
                contacts++;
            for (const [i, w] of worlds.entries()) {
                const cube = scene(w).cubes[index]!;
                expect(w.get(cube, HeldCube)!.seat).toBe(1);
                drift = Math.max(drift, cornerDrift(rest[i]!, pose(w, cube)));
            }
        }
        expect(contacts).toBe(30);
        expect(drift).toBeLessThan(0.01);
    } finally {
        await session.dispose();
    }
});

test("a thrown cube and a player who walks off both return under link faults", async () => {
    const session = await createSession(EDGE_GAME, {
        clients: 3,
        seed: 10,
        faults: { minDelay: 50, maxDelay: 50, loss: 0.02, duplication: 0 },
    });
    const peers = [session.server, ...session.clients];
    const { world } = session.server;
    try {
        await session.advance(65);
        const start = EDGE_CUBE_START;
        const thrower = client(session.clients[0]!);
        const walker = client(session.clients[1]!);
        thrower.record([0, 0, -Math.PI / 2, -0.4, 0, 0, 1, 0]);
        await session.advance(40);
        expect(holder(world)).toBe(1);
        thrower.record([0, 0, -Math.PI / 2, 0.18, 0, 0, 1, 0]);
        await session.advance(50);
        const walking = () => pose(world, scene(world).players[1]!.player).translation;
        const launch = world.time.fixedTick;
        thrower.record([0, 0, -Math.PI / 2, 0.18, 0, 0, 1, 1]);
        walker.record([0, 1, -Math.PI / 2, 0, 0, 0, 0, 0]);
        await session.waitFor(session.server, () => walking()[1] < 0, 70, "player below the floor");
        expect(walking()[0]).toBeGreaterThan(22.5);
        walker.record([0, 0, -Math.PI / 2, 0, 0, 0, 0, 0]);
        await session.waitFor(
            session.server,
            () => pose(world).translation[1] < 0,
            80,
            "thrown cube below the floor",
        );
        expect(pose(world).translation[0]).toBeGreaterThan(22.5);
        const [x, z] = startPosition(1);
        await session.waitFor(
            session.server,
            () =>
                peers.every(({ world: w }) => {
                    const cube = pose(w).translation;
                    const player = pose(w, scene(w).players[1]!.player).translation;
                    return (
                        Math.hypot(cube[0] - start[0], cube[2] - start[2]) < 0.15 &&
                        cube[1] > 1.55 &&
                        Math.hypot(player[0] - x, player[2] - z) < 0.15 &&
                        player[1] > 1
                    );
                }),
            launch + 180 - world.time.fixedTick,
            "cube and avatar back in every World within three seconds of launch",
        );
        await session.advance(80);
        for (const { world: w } of peers) {
            const { cubes } = scene(w);
            expect(w.get(cubes[0]!, HeldCube)).toMatchObject({ seat: 0, lastSeat: 0 });
            const returned = pose(w).translation;
            expect(returned[1] - pose(w, cubes[4]!).translation[1]).toBeCloseTo(0.8, 1);
            expect(Math.hypot(...pose(w).linearVelocity)).toBeLessThan(0.02);
        }
    } finally {
        await session.dispose();
    }
});

test("a player cannot grab the cube under their feet", async () => {
    const session = await createSession(fixture, { clients: 1 });
    try {
        await session.advance(30);
        for (const { world } of [session.server, ...session.clients])
            setTransform(world, scene(world).players[0]!.player, [7, 2.25, 12], [0, 0, 0, 1]);
        await session.advance(20);
        client(session.clients[0]!).record([0, 0, 0, -1.565, 0, 0, 1, 0]);
        await session.advance(25);
        const { world } = session.server;
        expect(world.get(scene(world).players[0]!.player, GrabHand)!.consumed).toBe(1);
        expect(holder(world)).toBe(0);
    } finally {
        await session.dispose();
    }
});

test("an earlier grab keeps the cube even when a lower seat presses next", async () => {
    const session = await sessionWithFour();
    try {
        await session.advance(30);
        const { world } = session.server;
        const consumed = (slot: number) =>
            world.get(scene(world).players[slot]!.player, GrabHand)!.consumed;
        client(session.clients[2]!).record(COUNTER_GRAB);
        await session.waitFor(
            session.server,
            () => consumed(2) === 1,
            30,
            "higher seat press consumed",
        );
        const first = world.time.fixedTick;
        expect(consumed(0)).toBe(0);
        expect(holder(world)).toBe(3);
        client(session.clients[0]!).record(GRAB);
        await session.waitFor(
            session.server,
            () => consumed(0) === 1,
            45,
            "lower seat press consumed",
        );
        expect(world.time.fixedTick).toBeGreaterThan(first);
        expect(holder(world)).toBe(3);
        await session.advance(30);
        expect([session.server, ...session.clients].map(({ world }) => holder(world))).toEqual([
            3, 3, 3, 3, 3,
        ]);
    } finally {
        await session.dispose();
    }
});

test("grab and throw take effect on the local tick that reads each press", async () => {
    const session = await sessionWithFour();
    try {
        await session.advance(55);
        const peer = session.clients[0]!;
        const { world } = peer;
        const start = pose(world).translation;
        client(peer).record(GRAB);
        world.tick();
        expect(holder(world)).toBe(1);
        expect(distance(start, pose(world).translation)).toBeLessThan(0.001);
        expect(holder(session.server.world)).toBe(0);
        world.tick();
        expect(distance(start, pose(world).translation)).toBeGreaterThan(0.001);
        const { prediction } = client(peer);
        await session.waitFor(
            peer,
            () =>
                holder(session.server.world) === 1 &&
                world.time.fixedTick < prediction.receiver.confirmed + prediction.maxAhead,
            60,
            "confirmed grab and room for a local tick",
        );
        const held = pose(world).translation;
        client(peer).record([0, 0, 0, 0, 0, 0, 1, 1]);
        world.tick();
        expect(holder(world)).toBe(0);
        expect(held[2]! - pose(world).translation[2]!).toBeGreaterThan(0.1);
        expect(holder(session.server.world)).toBe(1);
    } finally {
        await session.dispose();
    }
});

test("a throw from the first seat hits the aimed cube's front face before another cube", async () => {
    const session = await createSession(GAME, { clients: 1 });
    const { world } = session.server;
    const { players, cubes } = scene(world);
    const held = cubes[1]!;
    const target = cubes[2]!;
    const player = players[0]!.player;
    try {
        await session.advance(30);
        const input = client(session.clients[0]!);
        const start = startView(0);
        input.record([0, 0, start.yaw, start.pitch, 0, 0, 1, 0]);
        await session.advance(52);
        expect(world.get(held, HeldCube)!.seat).toBe(1);
        for (const peer of [session.server, ...session.clients])
            setTransform(peer.world, scene(peer.world).cubes[2]!, [-0.5, 0.9, 12], [0, 0, 0, 1]);
        await session.advance(10);
        const [px, py, pz] = pose(world, player).translation;
        const [tx, ty, tz] = pose(world, target).translation;
        const dx = tx - px,
            dy = ty - py - world.get(player, Player)!.eyeHeight;
        const dz = tz + 0.4 - pz;
        const yaw = Math.atan2(-dx, -dz),
            pitch = Math.atan2(dy, Math.hypot(dx, dz));
        input.record([0, 0, yaw, pitch, 0, 0, 1, 0]);
        await session.advance(52);
        input.record([0, 0, yaw, pitch, 0, 0, 1, 1]);
        let first: { cube: number; normalZ: number } | undefined;
        for (let i = 0; i < 45 && !first; i++) {
            await session.advance();
            if (world.get(held, HeldCube)!.seat !== 0) continue;
            for (const cube of cubes) {
                if (cube === held) continue;
                const contact = getContactData(world, held, cube);
                if (!contact) continue;
                const face = contact.manifolds
                    .slice(0, contact.manifoldCount)
                    .find((manifold) =>
                        manifold.points
                            .slice(0, manifold.pointCount)
                            .some((point) => point.totalNormalImpulse > 0),
                    );
                if (face) {
                    first = { cube, normalZ: Math.abs(face.normal.z) };
                    break;
                }
            }
        }
        expect(first?.cube).toBe(target);
        expect(first?.normalZ).toBeGreaterThan(0.8);
    } finally {
        await session.dispose();
    }
});

test("a surface nearer than the carried cube does not redirect the throw", async () => {
    const session = await createSession(fixture, { clients: 1 });
    const { world } = session.server;
    const held = scene(world).cubes[0]!;
    const player = scene(world).players[0]!.player;
    try {
        await session.advance(30);
        const input = client(session.clients[0]!);
        input.record(GRAB);
        await session.advance(50);
        input.record([0, 0, 0, 0, 0, 0, 1, 0]);
        await session.advance(75);
        expect(holder(world)).toBe(1);
        const [x, y, z] = pose(world, player).translation;
        const wall = world.create();
        world.add(wall, Transform, {
            translation: [x, y + world.get(player, Player)!.eyeHeight, z - 1],
            scale: [0.5, 0.5, 0.25],
        });
        world.add(wall, Body);
        world.add(wall, Shape);
        await session.advance(5);
        expect(pose(world, held).translation[2]).toBeLessThan(z - 2);
        input.record([0, 0, 0, 0, 0, 0, 1, 1]);
        await session.waitFor(session.server, () => holder(world) === 0, 25, "forward release");
        const [vx, vy, vz] = pose(world, held).linearVelocity;
        expect(vx).toBeCloseTo(0, 4);
        expect(vy).toBeCloseTo(-9.8 / 60, 2);
        expect(vz).toBeCloseTo(-20, 4);
    } finally {
        await session.dispose();
    }
});

test("a set-down keeps the cube's motion and adds no throw velocity", async () => {
    const session = await sessionWithFour();
    try {
        await session.advance(30);
        const peer = session.clients[0]!;
        const { world } = peer;
        client(peer).record(GRAB);
        await session.advance(45);
        client(peer).record([0, 0, 0.3, 0.32, 0, 0, 1, 0]);
        await session.advance(12);
        expect(holder(world)).toBe(1);
        const before = pose(world);
        expect(Math.abs(before.linearVelocity[0])).toBeGreaterThan(0.2);
        client(peer).record([0, 0, 0.3, 0.32, 0, 0, 2, 0]);
        world.tick();
        expect(holder(world)).toBe(0);
        const after = pose(world);
        expect(after.linearVelocity[0]).toBeCloseTo(before.linearVelocity[0], 2);
        expect(after.linearVelocity[2]).toBeCloseTo(before.linearVelocity[2], 2);
        expect(after.linearVelocity[1] - before.linearVelocity[1]).toBeCloseTo(-9.8 / 60, 2);
    } finally {
        await session.dispose();
    }
});

test("a player sets a cube down on another and every client sees the stack settle", async () => {
    const session = await sessionWithFour();
    const worlds = [session.server, ...session.clients].map(({ world }) => world);
    const support = (world: World) => scene(world).cubes[5]!;
    try {
        await session.advance(30);
        const input = client(session.clients[0]!);
        // Gripped at the middle of a face, a free cube hangs level beneath the grip.
        input.record([0, 0, 0, -0.45, 0, 0, 1, 0]);
        await session.advance(60);
        const above = [0, 0, -Math.PI / 2, 0.15, 0, 0];
        input.record([...above, 1, 0]);
        await session.advance(360);
        // A free joint: the center rests under the grabbed point, not beside it as a leveled cube's would.
        for (const world of worlds) {
            const [x, y, z] = pose(world).translation;
            const { target } = world.get(scene(world).cubes[0]!, HeldCube)!;
            expect(Math.hypot(x - target[0], z - target[2])).toBeLessThan(0.2);
            expect(target[1] - y).toBeGreaterThan(0.35);
        }
        // The held cube hangs from the point 2 m along the aim; its support goes beneath that.
        for (const world of worlds) setTransform(world, support(world), [9, 0.9, 15], [0, 0, 0, 1]);
        await session.advance(40);
        for (const world of worlds) expect(holder(world)).toBe(1);
        input.record([...above, 2, 0]);
        await session.advance(160);
        const authority = worlds[0]!;
        const settled = pose(authority).translation;
        for (const world of worlds) {
            const base = pose(world, support(world)).translation;
            expect(holder(world)).toBe(0);
            expect(isAwake(world, scene(world).cubes[0]!)).toBe(false);
            expect(pose(world).translation).toEqual(settled);
            expect(settled[1] - base[1]).toBeCloseTo(0.8, 2);
            expect(Math.hypot(settled[0] - base[0], settled[2] - base[2])).toBeLessThan(0.4);
        }
    } finally {
        await session.dispose();
    }
});

test("a disturbed four-high stack settles and agrees within a millimeter for 120 ticks", async () => {
    const observers = new Map<World, () => void>();
    const session = await sessionWithFour((world) => observers.get(world)?.());
    try {
        await session.advance(20);
        for (const { world } of [session.server, ...session.clients]) {
            for (const [layer, cube] of scene(world).cubes.slice(1, 5).entries())
                setTransform(world, cube, [9, 0.9 + layer * 0.8, 7], [0, 0, 0, 1]);
        }
        await session.advance(100);
        const authority = session.server.world;
        const stack = scene(authority).cubes.slice(1, 5);
        const top = stack.at(-1)!;
        const before = pose(authority, top).translation;
        expect(stack.every((cube) => !isAwake(authority, cube))).toBe(true);
        applyLinearImpulseToCenter(authority, top, { x: 2, y: 0, z: 0 });
        await session.advance(5);
        expect(distance(before, pose(authority, top).translation)).toBeGreaterThan(0.001);
        await session.advance(120);
        expect(stack.every((cube) => !isAwake(authority, cube))).toBe(true);
        const settled = stack.map((cube) => pose(authority, cube));
        let max = 0;
        const seen = session.clients.map(({ world }) => {
            const cubes = scene(world).cubes.slice(1, 5);
            const start = cubes.map((cube) => pose(world, cube));
            expect(cubes).toHaveLength(4);
            expect(start).toEqual(settled);
            expect(cubes.every((cube) => !isAwake(world, cube))).toBe(true);
            for (let i = 1; i < start.length; i++)
                expect(start[i]!.translation[1]! - start[i - 1]!.translation[1]!).toBeCloseTo(
                    0.8,
                    1,
                );
            const first = world.time.fixedTick;
            const seen = new Set<number>();
            observers.set(world, () => {
                const tick = world.time.fixedTick;
                if (tick <= first || tick > first + 120) return;
                seen.add(tick);
                for (const [index, cube] of cubes.entries())
                    max = Math.max(max, cornerDrift(start[index]!, pose(world, cube)));
            });
            return seen;
        });
        await session.waitFor(
            session.server,
            () => seen.every((ticks) => ticks.size === 120),
            180,
            "120 measured ticks per client",
        );
        expect(max).toBeLessThan(0.001);
        expect(stack.map((cube) => pose(authority, cube))).toEqual(settled);
        for (const { world } of session.clients)
            expect(
                scene(world)
                    .cubes.slice(1, 5)
                    .map((cube) => pose(world, cube)),
            ).toEqual(settled);
    } finally {
        await session.dispose();
    }
});

test("a replacement fourth client sees the changed pile", async () => {
    const session = await sessionWithFour();
    try {
        await session.advance(50);
        const authority = session.server.world;
        const start = pose(authority).translation;
        client(session.clients[0]!).record(GRAB);
        await session.advance(30);
        client(session.clients[0]!).record([0, 0, -0.7, 0, 0, 0, 1, 1]);
        await session.advance(180);
        expect(distance(start, pose(authority).translation)).toBeGreaterThan(1);
        session.clients[3]!.dispose();
        await session.advance(6);
        const late = await session.join();
        await session.advance(60);
        expect(client(late).slot).toBe(3);
        for (const [i, cube] of scene(authority).cubes.entries()) {
            const local = scene(late.world).cubes[i]!;
            expect(late.world.has(local, GlobalTransform)).toBe(true);
            const actual = pose(late.world, local);
            const expected = pose(authority, cube);
            expect(distance(actual.translation, expected.translation)).toBeLessThan(0.001);
            expect(
                Math.hypot(...actual.rotation.map((v, axis) => v - expected.rotation[axis]!)),
            ).toBeLessThan(0.001);
            const actualBody = getBodyTransform(late.world, local)!;
            const expectedBody = getBodyTransform(authority, cube)!;
            expect(
                Math.hypot(
                    actualBody.p.x - expectedBody.p.x,
                    actualBody.p.y - expectedBody.p.y,
                    actualBody.p.z - expectedBody.p.z,
                ),
            ).toBeLessThan(0.001);
            expect(
                Math.hypot(
                    actualBody.q.v.x - expectedBody.q.v.x,
                    actualBody.q.v.y - expectedBody.q.v.y,
                    actualBody.q.v.z - expectedBody.q.v.z,
                    actualBody.q.s - expectedBody.q.s,
                ),
            ).toBeLessThan(0.001);
        }
    } finally {
        await session.dispose();
    }
});

test("a client that joins while a cube is held sees it held", async () => {
    // No delay: the image is waiting before the joiner's physics has seen a body, as it is on a page.
    const session = await createSession(fixture, { seed: 10, clients: 4 });
    try {
        await session.advance(30);
        session.clients[3]!.dispose();
        client(session.clients[0]!).record(GRAB);
        await session.advance(30);
        expect(holder(session.server.world)).toBe(1);
        const late = await session.join();
        await session.advance(60);
        expect(holder(late.world)).toBe(1);
        const { target, anchor } = late.world.get(scene(late.world).cubes[0]!, HeldCube)!;
        expect(distance(worldPoint(pose(late.world), ...anchor), target)).toBeLessThan(0.05);
    } finally {
        await session.dispose();
    }
});

test("the departing holder drops the cube on the server and remaining clients", async () => {
    const session = await sessionWithFour();
    try {
        await session.advance(50);
        const authority = session.server.world;
        const peer = session.clients[0]!;
        client(peer).record(GRAB);
        await session.advance(30);
        client(peer).record([0, 0, -Math.PI / 2, 0.45, 0, 0, 1, 0]);
        await session.advance(35);
        expect(holder(authority)).toBe(1);
        const height = pose(authority).translation[1]!;
        peer.dispose();
        await session.advance(75);
        for (const { world } of [session.server, ...session.clients.slice(1)]) {
            expect(holder(world)).toBe(0);
            expect(height - pose(world).translation[1]!).toBeGreaterThan(1);
        }
    } finally {
        await session.dispose();
    }
});

for (const obstacle of ["out of reach", "held", "behind a wall"] as const) {
    test(`the server refuses a named cube ${obstacle} and a press aimed at it`, async () => {
        const session = await sessionWithFour();
        try {
            await session.advance(50);
            const { world } = session.server;
            const { cubes, players } = scene(world);
            const cube = cubes[0]!;
            if (obstacle === "out of reach") setTransform(world, cube, [7, 0.9, 7], [0, 0, 0, 1]);
            if (obstacle === "held") {
                setTransform(world, players[2]!.player, [7, 1.45, 10.5], [0, 0, 0, 1]);
                client(session.clients[2]!).record([0, 0, Math.PI, -0.65, 0, 0, 1, 0]);
                await session.advance(30);
                expect(holder(world)).toBe(3);
            }
            if (obstacle === "behind a wall") {
                const wall = world.create();
                world.add(wall, Transform, { translation: [7, 1.3, 14], scale: [1, 2, 0.25] });
                world.add(wall, Body);
                world.add(wall, Shape);
                await session.advance(10);
            }
            const expected = holder(world);
            const peer = session.clients[0]!;
            const player = players[0]!.player;
            const [px, py, pz] = pose(world, player).translation;
            const [x, y, z] = pose(world).translation;
            const yaw = Math.atan2(px - x, pz - z);
            const { eyeHeight } = world.get(player, Player)!;
            const pitch = Math.atan2(y - py - eyeHeight, Math.hypot(x - px, z - pz));
            const press = [0, 0, yaw, pitch, 0, 0, 1, 0];
            client(peer).record([...press, cube]);
            await session.advance(client(peer).prediction.maxAhead + 8);
            expect(world.get(player, GrabHand)!.consumed).toBe(0);
            expect(holder(world)).toBe(expected);
            client(peer).record(press);
            await session.waitFor(
                session.server,
                () => world.get(player, GrabHand)!.consumed === 1,
                45,
                "valid press consumed",
            );
            expect(holder(world)).toBe(expected);
        } finally {
            await session.dispose();
        }
    });
}
