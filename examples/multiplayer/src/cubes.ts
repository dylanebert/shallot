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
    getLocalPoint,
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
    anchor: vec3,
    target: vec3,
});
const CubeRig = component("CubeRig", { target: entity, joint: entity });
export const GrabHand = component("GrabHand", { seat: u32, consumed: u32 });
const REACH = 4;
const HOLD_DISTANCE = 1.7;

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
    const x = -Math.sin(yaw) * cosPitch;
    const y = Math.sin(pitch);
    const z = -Math.cos(yaw) * cosPitch;
    const p = world.storage(GlobalTransform).translation;
    return {
        x,
        y,
        z,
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

function grabHit(world: World, player: number, ray: ReturnType<typeof viewRay>) {
    let body = 0;
    const point = { x: 0, y: 0, z: 0 };
    const { origin, x, y, z } = ray;
    castRay(world, origin, { x: x * REACH, y: y * REACH, z: z * REACH }, (hit) => {
        if (hit.body === player) return -1;
        body = hit.body;
        Object.assign(point, hit.point);
        return hit.fraction;
    });
    return body &&
        world.has(body, HeldCube) &&
        world.storage(HeldCube).seat.get(body) === 0 &&
        !underfoot(world, player, body)
        ? { body, point }
        : undefined;
}

export function aimedCube(world: World, player: number, yaw: number, pitch: number) {
    return grabHit(world, player, viewRay(world, player, yaw, pitch))?.body;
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
                    const pressed = presses !== hands.consumed.get(player);
                    hands.consumed.set(player, presses);
                    const ray = viewRay(
                        world,
                        player,
                        input.yaw.get(player),
                        input.pitch.get(player),
                    );
                    const { x, y, z, origin } = ray;
                    let cube = cubes.find((cube) => held.seat.get(cube) === seat);
                    if (cube !== undefined && underfoot(world, player, cube)) {
                        held.seat.set(cube, 0);
                        continue;
                    }
                    if (pressed && cube !== undefined) {
                        held.seat.set(cube, 0);
                        setLinearVelocity(world, cube, { x: 10 * x, y: 10 * y, z: 10 * z });
                        continue;
                    }
                    if (pressed) {
                        const hit = grabHit(world, player, ray);
                        if (hit) {
                            const anchor = getLocalPoint(world, hit.body, hit.point);
                            if (anchor) {
                                cube = hit.body;
                                held.seat.set(cube, seat);
                                held.lastSeat.set(cube, seat);
                                held.anchor.set(cube, anchor.x, anchor.y, anchor.z);
                                setAwake(world, cube, true);
                            }
                        }
                    }
                    if (cube !== undefined)
                        held.target.set(
                            cube,
                            origin.x + HOLD_DISTANCE * x,
                            origin.y + HOLD_DISTANCE * y,
                            origin.z + HOLD_DISTANCE * z,
                        );
                }
                for (const cube of cubes) {
                    const target = rigs.target.get(cube),
                        joint = rigs.joint.get(cube);
                    if (held.seat.get(cube) === 0) {
                        world.remove(joint, MotorJoint);
                        world.remove(target, Body);
                        continue;
                    }
                    const { target: position, anchor } = world.get(cube, HeldCube)!;
                    if (!world.has(target, Body)) {
                        world.add(target, Transform, { translation: position });
                        world.add(target, Body, { type: BodyType.Kinematic, enableSleep: 0 });
                    } else setTargetTransform(world, target, position, [0, 0, 0, 1]);
                    if (!world.has(joint, MotorJoint))
                        world.add(joint, MotorJoint, {
                            a: target,
                            b: cube,
                            localAnchorB: anchor,
                            linearHertz: 7.5,
                            linearDampingRatio: 1,
                            maxSpringForce: 500,
                            maxVelocityTorque: 2,
                        });
                    else {
                        const frame = world.storage(MotorJoint).localAnchorB;
                        const [x, y, z] = anchor;
                        if (
                            frame.x.get(joint) !== x ||
                            frame.y.get(joint) !== y ||
                            frame.z.get(joint) !== z
                        )
                            frame.set(joint, x, y, z);
                    }
                }
            },
        },
    ],
};
