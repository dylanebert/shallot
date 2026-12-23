import { expect, setDefaultTimeout, test } from "bun:test";
import { GlobalTransform, Transform } from "@dylanebert/shallot";
import { IntentSender } from "@dylanebert/shallot/multiplayer";
import { createSession } from "@dylanebert/shallot/multiplayer/testing";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { GAME, scene } from "./network";
import { PlayerInput } from "./player";

setDefaultTimeout(TIMEOUT.node);
const invalid = [
    ["extra target entity", [0, 1, 0, 0, 0, 0, 1, 0, 4]],
    ["missing field", [0, 1, 0, 0, 0, 0, 0]],
    ["nonfinite movement", [0, NaN, 0, 0, 0, 0, 0, 0]],
    ["nonfinite yaw", [0, 1, Infinity, 0, 0, 0, 0, 0]],
    ["lateral speed", [2, 0, 0, 0, 0, 0, 0, 0]],
    ["forward speed", [0, 2, 0, 0, 0, 0, 0, 0]],
    ["unbounded yaw", [0, 1, 1e7, 0, 0, 0, 0, 0]],
    ["pitch", [0, 1, 0, Math.PI, 0, 0, 0, 0]],
    ["sprint", [0, 1, 0, 0, 2, 0, 0, 0]],
    ["fractional jump", [0, 1, 0, 0, 0, 0.5, 0, 0]],
    ["negative jump", [0, 1, 0, 0, 0, -1, 0, 0]],
    ["overflowed jump", [0, 1, 0, 0, 0, 2 ** 32, 0, 0]],
    ["fractional grab", [0, 1, 0, 0, 0, 0, 0.5, 0]],
    ["negative grab", [0, 1, 0, 0, 0, 0, -1, 0]],
    ["overflowed grab", [0, 1, 0, 0, 0, 0, 2 ** 32, 0]],
    ["fractional throw", [0, 1, 0, 0, 0, 0, 0, 0.5]],
    ["negative throw", [0, 1, 0, 0, 0, 0, 0, -1]],
    ["overflowed throw", [0, 1, 0, 0, 0, 0, 0, 2 ** 32]],
] as const;
for (const [name, values] of invalid) {
    test(`server refuses intent with ${name}`, async () => {
        const session = await createSession(GAME, { seed: 5, clients: 1 });
        const app = session.server;
        try {
            const player = scene(app.world).players[0]!.player;
            const [startX, , startZ] = app.world.get(player, Transform)!.translation;
            const input = new IntentSender(session.clients[0]!.connection!);
            input.record(1, "input", [...values]);
            input.flush();
            await session.step(session.server);
            expect(app.world.get(player, PlayerInput)?.move ?? [0, 0]).toEqual([0, 0]);
            expect(app.world.get(player, PlayerInput)?.sprint ?? 0).toBe(0);
            expect(app.world.get(player, PlayerInput)?.jumpPresses ?? 0).toBe(0);
            expect(app.world.get(player, PlayerInput)?.grabPresses ?? 0).toBe(0);
            expect(app.world.get(player, PlayerInput)?.throwPresses ?? 0).toBe(0);
            expect(app.world.storage(GlobalTransform).translation.x.get(player)).toBe(startX);
            expect(app.world.storage(GlobalTransform).translation.z.get(player)).toBe(startZ);
        } finally {
            await session.dispose();
        }
    });
}

test("the connection selects the avatar; operations and requested future ticks cannot move another player", async () => {
    const session = await createSession(GAME, { seed: 1, clients: 2 });
    const app = session.server;
    try {
        const [own, other] = scene(app.world).players;
        const ownZ = app.world.get(own!.player, Transform)!.translation[2];
        const [otherX, , otherZ] = app.world.get(other!.player, Transform)!.translation;
        const input = new IntentSender(session.clients[0]!.connection!);
        input.record(1, "operation", [0, 1, 0, 0, 0, 0, 0, 0]);
        input.flush();
        await session.step(session.server);
        const pose = app.world.storage(GlobalTransform).translation;
        expect(pose.z.get(own!.player)).toBe(ownZ);
        input.record(10, "input", [0, 1, 0, 0, 0, 0, 0, 0]);
        input.flush();
        await session.step(session.server, 8);
        expect(pose.z.get(own!.player)).toBe(ownZ);
        await session.step(session.server);
        expect(pose.z.get(own!.player)).toBeLessThan(ownZ);
        expect(pose.x.get(other!.player)).toBe(otherX);
        expect(pose.z.get(other!.player)).toBe(otherZ);
        await session.step(session.server, 30);
        expect(pose.z.get(other!.player)).toBe(otherZ);
    } finally {
        await session.dispose();
    }
});
