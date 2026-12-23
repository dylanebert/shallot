import {
    Body,
    BodyType,
    Character,
    CharacterPlugin,
    component,
    type Plugin,
    type Resource,
    Shape,
    ShapeKind,
    setTargetTransform,
    Transform,
    vec4,
    type World,
} from "@dylanebert/shallot";
import { addCubeRig, Cubes, GrabHand } from "./cubes";
import { Player, PlayerPlugin } from "./player";

export const Tint = component("Tint", { color: vec4 });
// Aperture Carbon amber and teal, with rose and lilac companions.
export const SEAT_COLORS = [
    [0.72, 0.4, 0.05, 1],
    [0.04, 0.43, 0.53, 1],
    [0.67, 0.16, 0.25, 1],
    [0.34, 0.23, 0.68, 1],
] as const;
const NEUTRAL_CUBE = [0.36, 0.34, 0.31, 1] as const;
const CUBE_COUNT = 32;
export const Lift = component("Lift", {});
const SPAWNS = [
    [2, 15],
    [-2, 10],
    [2, 9],
    [-4, 13],
] as const;
export const SLOTS = SPAWNS.map((_, slot) => slot);
export const Route: Resource<{ entities: ReturnType<typeof route> | null }> = {
    create: () => ({ entities: null }),
};

function block(
    world: World,
    at: readonly [number, number, number],
    size: readonly [number, number, number],
    color: readonly [number, number, number, number],
    type: BodyType = BodyType.Static,
) {
    const eid = world.create();
    world.add(eid, Transform, { translation: at, scale: size });
    world.add(eid, Body, { type });
    world.add(eid, Shape, type === BodyType.Dynamic ? { density: 20 } : undefined);
    world.add(eid, Tint, { color });
    return eid;
}
function avatar(world: World, x: number, z: number, seat: number) {
    const eye = world.create();
    world.add(eye, Transform);
    const player = world.create();
    world.add(player, Transform, { translation: [x, 1.45, z] });
    world.add(player, Body, { type: BodyType.Kinematic });
    world.add(player, Shape, {
        kind: ShapeKind.Capsule,
        capsuleCenter1: [0, -0.6, 0],
        capsuleCenter2: [0, 0.6, 0],
        radius: 0.3,
    });
    world.add(player, Character);
    world.add(player, Player, { camera: eye });
    world.add(player, Tint, { color: SEAT_COLORS[seat]! });
    return { player, eye };
}
export function route(world: World) {
    const players = SPAWNS.map(([x, z], seat) => avatar(world, x, z, seat));
    for (const [index, { player }] of players.entries())
        world.add(player, GrabHand, { seat: index + 1 });
    block(world, [0, 0, -5], [32, 1, 52], [0.085, 0.08, 0.072, 1]);
    for (const [at, size] of [
        [
            [0, 0.75, 3],
            [6, 0.5, 3],
        ],
        [
            [0, 1.25, 0],
            [6, 0.5, 3],
        ],
        [
            [0, 1.75, -3],
            [6, 0.5, 3],
        ],
    ] as const)
        block(world, at, size, [0.15, 0.14, 0.125, 1]);
    const lift = block(
        world,
        [0, 1.75, -6.5],
        [6, 0.5, 4],
        [0.22, 0.2, 0.17, 1],
        BodyType.Kinematic,
    );
    world.add(lift, Lift);
    for (const [at, size, color] of [
        [
            [0.7, 2.5, -10],
            [4.4, 1, 2.4],
            [0.06, 0.057, 0.052, 1],
        ],
        [
            [-0.7, 3.5, -12.3],
            [3.6, 1, 2.4],
            [0.06, 0.057, 0.052, 1],
        ],
        [
            [0.7, 4.5, -14.5],
            [4.4, 1, 3],
            [0.11, 0.105, 0.095, 1],
        ],
    ] as const)
        block(world, at, size, color);
    const box = block(world, [2, 0.9, 12], [0.8, 0.8, 0.8], NEUTRAL_CUBE, BodyType.Dynamic);
    const cubes = [box];
    for (let i = 0; i < 4; i++) {
        cubes.push(
            block(world, [5, 0.9 + i * 0.8, 12], [0.8, 0.8, 0.8], NEUTRAL_CUBE, BodyType.Dynamic),
        );
    }
    for (let i = 0; cubes.length < CUBE_COUNT; i++) {
        const column = i % 9;
        const nearSpawn = i >= 18;
        cubes.push(
            block(
                world,
                [
                    (column % 3) * 0.84 + (nearSpawn ? -1.2 : -2),
                    0.9 + (nearSpawn ? 0 : Math.floor(i / 9) * 0.8),
                    (nearSpawn ? 13 : 7) - Math.floor(column / 3) * 0.84,
                ],
                [0.8, 0.8, 0.8],
                NEUTRAL_CUBE,
                BodyType.Dynamic,
            ),
        );
    }
    for (const cube of cubes) addCubeRig(world, cube);
    return { players, box, cubes, lift };
}
export const Demo: Plugin = {
    name: "Route",
    dependencies: [PlayerPlugin, Cubes],
    components: [Tint, Lift],
    recovery: "stateless",
    initialize(world) {
        world.resource(Route).entities = route(world);
    },
    systems: [
        {
            name: "lift",
            group: "fixed",
            before: CharacterPlugin.systems,
            update(world) {
                const y = 1.75 + 0.75 * (1 - Math.cos(2 * world.time.elapsed * 0.65));
                for (const eid of world.query([Lift]))
                    setTargetTransform(world, eid, [0, y, -6.5], [0, 0, 0, 1]);
            },
        },
    ],
};
