import {
    Body,
    BodyType,
    Character,
    component,
    type Plugin,
    type Resource,
    Shape,
    ShapeKind,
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
const START_X = [2.5, 3.65, 1.35, 4.8] as const;
export const SLOTS = START_X.map((_, seat) => seat);
export const startView = (seat: number) => ({
    yaw: Math.atan2(START_X[seat]! - 2.35, 4),
    pitch: -0.25,
});
export const Arena: Resource<{ entities: ReturnType<typeof arena> | null }> = {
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
    world.add(player, Player, { camera: eye, ...startView(seat) });
    world.add(player, Tint, { color: SEAT_COLORS[seat]! });
    return { player, eye };
}
function arena(world: World) {
    const players = START_X.map((x, seat) => avatar(world, x, 16, seat));
    for (const [index, { player }] of players.entries())
        world.add(player, GrabHand, { seat: index + 1 });

    block(world, [2.5, 0, 7], [24, 1, 24], [0.085, 0.08, 0.072, 1]);
    const edge = [0.16, 0.15, 0.135, 1] as const;
    for (const x of [-9.3, 14.3]) block(world, [x, 1, 7], [0.4, 1, 24], edge);
    for (const z of [-4.8, 18.8]) block(world, [2.5, 1, z], [23.2, 1, 0.4], edge);

    const cubes: number[] = [];
    // A low front row and rising tiers leave several faces free to pick from.
    for (const [layer, [firstRow, width]] of [
        [0, 4],
        [1, 4],
        [2, 2],
    ].entries()) {
        for (let row = firstRow; row < 4; row++) {
            for (let column = (4 - width) / 2; column < (4 + width) / 2; column++) {
                const cube = block(
                    world,
                    [1.24 + column * 0.84, 0.9 + layer * 0.8, 12.5 - row * 0.84],
                    [0.8, 0.8, 0.8],
                    NEUTRAL_CUBE,
                    BodyType.Dynamic,
                );
                cubes.push(cube);
                addCubeRig(world, cube);
            }
        }
    }
    return { players, cubes };
}

export const ArenaPlugin: Plugin = {
    name: "Cube arena",
    dependencies: [PlayerPlugin, Cubes],
    components: [Tint],
    recovery: "stateless",
    initialize(world) {
        world.resource(Arena).entities = arena(world);
    },
};
