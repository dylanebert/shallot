import {
    Body,
    BodyType,
    Character,
    component,
    GlobalTransform,
    GroundState,
    type Plugin,
    type Resource,
    Shape,
    ShapeKind,
    Transform,
    u32,
    vec3,
    vec4,
    type World,
} from "@dylanebert/shallot";
import {
    overlapAABB,
    setAngularVelocity,
    setLinearVelocity,
    setTransform,
} from "@dylanebert/shallot/standard/physics";
import { addCubeRig, Cubes, dropCube, GrabHand, HeldCube } from "./cubes";
import { PlayerMotion } from "./motion";
import { DrivePlayerSystem, Player, PlayerPlugin } from "./player";

const KILL_HEIGHT = -6;
const IDENTITY = [0, 0, 0, 1] as const;
const STOPPED = { x: 0, y: 0, z: 0 };
export const ArenaReturn = component("ArenaReturn", { count: u32 });
const ArenaSpawn = component("ArenaSpawn", { position: vec3 });

function returnBody(world: World, body: number, position: readonly [number, number, number]) {
    setLinearVelocity(world, body, STOPPED);
    setAngularVelocity(world, body, STOPPED);
    setTransform(world, body, position, IDENTITY);
    const returns = world.storage(ArenaReturn).count;
    returns.set(body, returns.get(body) + 1);
}

function cubeReturnHeight(world: World, cube: number, x: number, y: number, z: number) {
    // Start above the original pile, and climb clear of anything stacked there since.
    for (let height = y + 3; ; height++) {
        let blocked = false;
        overlapAABB(
            world,
            {
                lowerBound: { x: x - 0.4, y: height - 0.4, z: z - 0.4 },
                upperBound: { x: x + 0.4, y: height + 0.4, z: z + 0.4 },
            },
            (_, body) => {
                if (body === cube) return true;
                blocked = true;
                return false;
            },
        );
        if (!blocked) return height;
    }
}

export const Tint = component("Tint", { color: vec4 });
// Aperture Carbon amber and teal, with rose and lilac companions.
export const SEAT_COLORS = [
    [0.72, 0.4, 0.05, 1],
    [0.04, 0.43, 0.53, 1],
    [0.67, 0.16, 0.25, 1],
    [0.34, 0.23, 0.68, 1],
] as const;
const NEUTRAL_CUBE = [0.36, 0.34, 0.31, 1] as const;
const STARTS = [
    { at: [2.5, 16], face: [2.35, 12], pitch: -0.25 },
    { at: [7.65, 9.05], face: [3.76, 9.98], pitch: -0.25 },
    { at: [-2.7, 11.35], face: [1.24, 11.35], pitch: -0.25 },
    { at: [2.5, 6.05], face: [2.35, 9.98], pitch: -0.25 },
] as const;
export const SLOTS = STARTS.map((_, seat) => seat);
export const startPosition = (seat: number) => STARTS[seat]!.at;
export function startView(seat: number) {
    const {
        at: [x, z],
        face: [aimX, aimZ],
        pitch,
    } = STARTS[seat]!;
    return { yaw: Math.atan2(x - aimX, z - aimZ), pitch };
}
export const Arena: Resource<{
    entities: ReturnType<typeof arena> | null;
    predicts?: (eid: number) => boolean;
}> = {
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
    world.add(eid, Body, { type, isBullet: type === BodyType.Dynamic ? 1 : 0 });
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
    const players = STARTS.map(({ at: [x, z] }, seat) => avatar(world, x, z, seat));
    for (const [index, { player }] of players.entries()) {
        world.add(player, GrabHand, { seat: index + 1 });
        const [x, z] = startPosition(index);
        world.add(player, ArenaSpawn, { position: [x, 1.45, z] });
        world.add(player, ArenaReturn);
    }

    block(world, [2.5, 0, 13], [40, 1, 40], [0.085, 0.08, 0.072, 1]);
    const edge = [0.16, 0.15, 0.135, 1] as const;
    for (const x of [-17.3, 22.3]) block(world, [x, 1, 13], [0.4, 1, 40], edge);
    for (const z of [-6.8, 32.8]) block(world, [2.5, 1, z], [39.2, 1, 0.4], edge);

    const cubes: number[] = [];
    // A low front row and rising tiers leave several faces free to pick from.
    for (const [layer, [firstRow, width]] of [
        [0, 4],
        [1, 4],
        [2, 2],
    ].entries()) {
        for (let row = firstRow; row < 4; row++) {
            for (let column = (4 - width) / 2; column < (4 + width) / 2; column++) {
                const position = [
                    1.24 + column * 0.84,
                    0.9 + layer * 0.8,
                    12.5 - row * 0.84,
                ] as const;
                const cube = block(
                    world,
                    position,
                    [0.8, 0.8, 0.8],
                    NEUTRAL_CUBE,
                    BodyType.Dynamic,
                );
                cubes.push(cube);
                addCubeRig(world, cube);
                world.add(cube, ArenaSpawn, { position });
                world.add(cube, ArenaReturn);
            }
        }
    }
    return { players, cubes };
}

export const ArenaPlugin: Plugin = {
    name: "Cube arena",
    dependencies: [PlayerPlugin, Cubes],
    components: [Tint, ArenaSpawn, ArenaReturn],
    systems: [
        {
            name: "return-fallen-arena-bodies",
            group: "fixed",
            before: [DrivePlayerSystem, ...Cubes.systems!],
            update(world) {
                const { entities: arena, predicts } = world.resource(Arena);
                const height = world.storage(GlobalTransform).translation.y;
                const held = world.storage(HeldCube);
                for (const cube of arena!.cubes) {
                    if (height.get(cube) >= KILL_HEIGHT || (predicts && !predicts(cube))) continue;
                    const [x, y, z] = world.get(cube, ArenaSpawn)!.position;
                    held.seat.set(cube, 0);
                    held.lastSeat.set(cube, 0);
                    returnBody(world, cube, [x, cubeReturnHeight(world, cube, x, y, z), z]);
                }
                const character = world.storage(Character);
                for (const [seat, { player }] of arena!.players.entries()) {
                    if (height.get(player) >= KILL_HEIGHT || (predicts && !predicts(player)))
                        continue;
                    dropCube(world, seat + 1);
                    character.velocity.set(player, 0, 0, 0, 0);
                    character.groundState.set(player, GroundState.InAir);
                    if (world.has(player, PlayerMotion)) {
                        const motion = world.storage(PlayerMotion);
                        motion.carry.set(player, 0, 0, 0, 0);
                        motion.buffer.set(player, 0);
                        motion.coyote.set(player, 0);
                    }
                    returnBody(world, player, world.get(player, ArenaSpawn)!.position);
                }
            },
        },
    ],
    recovery: "stateless",
    initialize(world) {
        world.resource(Arena).entities = arena(world);
    },
};
