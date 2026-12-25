import { Transform } from "@dylanebert/shallot";
import { ArenaPlugin } from "../src/arena";
import { GAME, scene } from "../src/network";

export const EDGE_GAME = {
    ...GAME,
    plugins: [
        ...GAME.plugins,
        {
            name: "Curb return fixture",
            dependencies: [ArenaPlugin],
            recovery: "stateless" as const,
            initialize(world: Parameters<typeof scene>[0]) {
                const { cubes, players } = scene(world);
                const placement = world.storage(Transform).translation;
                const start = world.get(cubes[0]!, Transform)!.translation;
                placement.set(cubes[4]!, ...start);
                placement.set(cubes[0]!, 17, 0.9, 16);
                placement.set(players[0]!.player, 14, 1.45, 16);
                placement.set(players[1]!.player, 22.3, 2.45, 21);
            },
        },
    ],
};
export const EDGE_CUBE_START = [1.24, 0.9, 12.5] as const;
