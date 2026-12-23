import {
    Body,
    BodyType,
    component,
    entity,
    GlobalTransform,
    MotorJoint,
    type Plugin,
    Shape,
    Transform,
    u32,
    vec3,
    type World,
} from "@dylanebert/shallot";
import {
    castRay,
    castShape,
    SyncPhysicsSystem,
    setAwake,
    setLinearVelocity,
    setTargetTransform,
} from "@dylanebert/shallot/standard/physics";
import { Player, PlayerInput } from "./player";

// A zero seat is free; other values are one-based so seat zero can hold a cube.
export const HeldCube = component("HeldCube", {
    seat: u32,
    lastSeat: u32,
    target: vec3,
});
const CubeRig = component("CubeRig", { target: entity, joint: entity });
export const GrabHand = component("GrabHand", { seat: u32, consumed: u32, thrown: u32 });
const REACH = 4;
const HOLD_DISTANCE = 2.25;
// Leave the sightline and the space below the actual carried body visible for placement.
const HOLD_ABOVE_AIM = 0.9;

export function addCubeRig(world: World, cube: number) {
    world.add(cube, HeldCube);
    // Reserve the local rig identities before replication assigns its entity mappings.
    world.add(cube, CubeRig, { target: world.create(), joint: world.create() });
}

export function dropCube(world: World, seat: number) {
    const held = world.storage(HeldCube);
    for (const cube of world.query([HeldCube]))
        if (held.seat.get(cube) === seat) held.seat.set(cube, 0);
}

function viewRay(world: World, player: number, yaw: number, pitch: number) {
    const cosPitch = Math.cos(pitch);
    const sinYaw = Math.sin(yaw);
    const cosYaw = Math.cos(yaw);
    const x = -sinYaw * cosPitch;
    const y = Math.sin(pitch);
    const z = -cosYaw * cosPitch;
    const p = world.storage(GlobalTransform).translation;
    return {
        x,
        y,
        z,
        up: { x: y * sinYaw, y: cosPitch, z: y * cosYaw },
        origin: {
            x: p.x.get(player),
            y: p.y.get(player) + world.storage(Player).eyeHeight.get(player),
            z: p.z.get(player),
        },
    };
}

// Like Half-Life 2's pickup rule: you cannot lift what you are standing on.
function underfoot(world: World, player: number, cube: number) {
    const p = world.storage(GlobalTransform).translation;
    const shape = world.storage(Shape);
    let hitCube = false;
    castShape(
        world,
        {
            x: p.x.get(player),
            y: p.y.get(player) + shape.capsuleCenter1.y.get(player) + 0.12,
            z: p.z.get(player),
        },
        { points: [{ x: 0, y: 0, z: 0 }], count: 1, radius: shape.radius.get(player) },
        { x: 0, y: -0.18, z: 0 },
        (hit) => {
            if (hit.body !== cube || hit.normal.y < 0.3) return -1;
            hitCube = true;
            return 0;
        },
    );
    return hitCube;
}

function viewHit(
    world: World,
    player: number,
    ray: ReturnType<typeof viewRay>,
    distance: number,
    held?: number,
) {
    let closest: { body: number; point: { x: number; y: number; z: number } } | undefined;
    const { origin, x, y, z } = ray;
    castRay(world, origin, { x: x * distance, y: y * distance, z: z * distance }, (hit) => {
        if (hit.body === player || hit.body === held) return -1;
        closest = { body: hit.body, point: { ...hit.point } };
        return hit.fraction;
    });
    return closest;
}

function grabHit(world: World, player: number, ray: ReturnType<typeof viewRay>) {
    const body = viewHit(world, player, ray, REACH)?.body;
    return body !== undefined &&
        world.has(body, HeldCube) &&
        world.storage(HeldCube).seat.get(body) === 0 &&
        !underfoot(world, player, body)
        ? body
        : undefined;
}

const THROW_SPEED = 10;
const THROW_AIM_DISTANCE = 32;

function throwCube(world: World, player: number, cube: number, ray: ReturnType<typeof viewRay>) {
    const { origin, x, y, z } = ray;
    const point = viewHit(world, player, ray, THROW_AIM_DISTANCE, cube)?.point ?? {
        x: origin.x + x * THROW_AIM_DISTANCE,
        y: origin.y + y * THROW_AIM_DISTANCE,
        z: origin.z + z * THROW_AIM_DISTANCE,
    };
    const pose = world.storage(GlobalTransform).translation;
    const dx = point.x - pose.x.get(cube);
    const dy = point.y - pose.y.get(cube);
    const dz = point.z - pose.z.get(cube);
    // A target behind the carried body cannot pull the throw back across the player.
    if (dx * x + dy * y + dz * z <= 0) {
        setLinearVelocity(world, cube, {
            x: x * THROW_SPEED,
            y: y * THROW_SPEED,
            z: z * THROW_SPEED,
        });
        return;
    }
    const speed = THROW_SPEED / Math.hypot(dx, dy, dz);
    setLinearVelocity(world, cube, { x: speed * dx, y: speed * dy, z: speed * dz });
}

export function aimedCube(world: World, player: number, yaw: number, pitch: number) {
    return grabHit(world, player, viewRay(world, player, yaw, pitch));
}

export const Cubes: Plugin = {
    name: "Cubes",
    recovery: "stateless",
    components: [HeldCube, CubeRig, GrabHand],
    systems: [
        {
            name: "grab-cubes",
            group: "fixed",
            before: [SyncPhysicsSystem],
            update(world) {
                const held = world.storage(HeldCube);
                const rigs = world.storage(CubeRig);
                const hands = world.storage(GrabHand);
                const input = world.storage(PlayerInput);
                const cubes = [...world.query([HeldCube, CubeRig])];
                const players = [...world.query([GrabHand, Player, PlayerInput, GlobalTransform])];
                players.sort((a, b) => hands.seat.get(a) - hands.seat.get(b));
                for (const player of players) {
                    const seat = hands.seat.get(player);
                    const presses = input.grabPresses.get(player);
                    const throws = input.throwPresses.get(player);
                    const pressed = presses !== hands.consumed.get(player);
                    const throwing = throws !== hands.thrown.get(player);
                    if (pressed) hands.consumed.set(player, presses);
                    if (throwing) hands.thrown.set(player, throws);
                    let cube = cubes.find((cube) => held.seat.get(cube) === seat);
                    if (!pressed && cube === undefined) continue;
                    const ray = viewRay(
                        world,
                        player,
                        input.yaw.get(player),
                        input.pitch.get(player),
                    );
                    const { x, y, z, up, origin } = ray;
                    if (cube !== undefined && underfoot(world, player, cube)) {
                        held.seat.set(cube, 0);
                        continue;
                    }
                    if ((pressed || throwing) && cube !== undefined) {
                        held.seat.set(cube, 0);
                        if (throwing) throwCube(world, player, cube, ray);
                        continue;
                    }
                    if (pressed) {
                        const hit = grabHit(world, player, ray);
                        if (hit !== undefined) {
                            cube = hit;
                            held.seat.set(cube, seat);
                            held.lastSeat.set(cube, seat);
                            setAwake(world, cube, true);
                        }
                    }
                    if (cube !== undefined)
                        held.target.set(
                            cube,
                            origin.x + HOLD_DISTANCE * x + HOLD_ABOVE_AIM * up.x,
                            origin.y + HOLD_DISTANCE * y + HOLD_ABOVE_AIM * up.y,
                            origin.z + HOLD_DISTANCE * z + HOLD_ABOVE_AIM * up.z,
                        );
                }
                for (const cube of cubes) {
                    const target = rigs.target.get(cube),
                        joint = rigs.joint.get(cube);
                    if (held.seat.get(cube) === 0) {
                        if (world.has(target, Body)) {
                            world.remove(joint, MotorJoint);
                            world.remove(target, Body);
                        }
                        continue;
                    }
                    const { target: position } = world.get(cube, HeldCube)!;
                    if (!world.has(target, Body)) {
                        world.add(target, Transform, { translation: position });
                        world.add(target, Body, { type: BodyType.Kinematic, enableSleep: 0 });
                    } else setTargetTransform(world, target, position, [0, 0, 0, 1]);
                    if (!world.has(joint, MotorJoint))
                        world.add(joint, MotorJoint, {
                            a: target,
                            b: cube,
                            linearHertz: 7.5,
                            linearDampingRatio: 1,
                            maxSpringForce: 500,
                            angularHertz: 6,
                            angularDampingRatio: 1,
                            maxSpringTorque: 120,
                        });
                }
            },
        },
    ],
};
