import { Transform } from "@dylanebert/shallot";
import type { Game } from "@dylanebert/shallot/multiplayer";
import { setTransform } from "@dylanebert/shallot/standard/physics";
import { ArenaPlugin } from "../src/arena";
import { ConnectionSlot, GAME, scene } from "../src/network";

/** The game with these seats starting elsewhere than the arena puts them. */
export const startingAt = (starts: readonly (readonly [number, number, number])[]): Game => ({
    ...GAME,
    onJoin(world, eid, ...rest) {
        GAME.onJoin!(world, eid, ...rest);
        const { slot } = world.get(eid, ConnectionSlot)!;
        const start = starts[slot];
        if (start) setTransform(world, scene(world).players[slot]!.player, start, [0, 0, 0, 1]);
    },
});

export const EDGE_GAME: Game = {
    ...startingAt([
        [14, 1.45, 16],
        [22.3, 2.45, 21],
    ]),
    plugins: [
        ...GAME.plugins,
        {
            name: "Curb return fixture",
            dependencies: [ArenaPlugin],
            recovery: "stateless" as const,
            initialize(world: Parameters<typeof scene>[0]) {
                const { cubes } = scene(world);
                const placement = world.storage(Transform).translation;
                const start = world.get(cubes[0]!, Transform)!.translation;
                placement.set(cubes[4]!, ...start);
                placement.set(cubes[0]!, 17, 0.9, 16);
            },
        },
    ],
};
export const EDGE_CUBE_START = [1.24, 0.9, 12.5] as const;
