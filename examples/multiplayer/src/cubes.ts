import {
    Body,
    BodyType,
    component,
    entity,
    f32,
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
    getMassData,
    PhysicsWorldDefinition,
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
    anchor: vec3,
    distance: f32,
});
const CubeRig = component("CubeRig", { target: entity, joint: entity });
export const GrabHand = component("GrabHand", { seat: u32, consumed: u32, thrown: u32 });
const REACH = 6;
const HOLD_DISTANCE = 2;
const REEL_SPEED = 20;
const THROW_SPEED = 20;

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

function viewHit(world: World, player: number, ray: ReturnType<typeof viewRay>, distance: number) {
    let closest: { body: number; point: { x: number; y: number; z: number } } | undefined;
    const { origin, x, y, z } = ray;
    castRay(world, origin, { x: x * distance, y: y * distance, z: z * distance }, (hit) => {
        if (hit.body === player) return -1;
        closest = { body: hit.body, point: { ...hit.point } };
        return hit.fraction;
    });
    return closest;
}

function grabHit(world: World, player: number, ray: ReturnType<typeof viewRay>) {
    const hit = viewHit(world, player, ray, REACH);
    if (!hit) return;
    const { body } = hit;
    return world.has(body, HeldCube) &&
        world.storage(HeldCube).seat.get(body) === 0 &&
        !underfoot(world, player, body)
        ? hit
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
                    const { x, y, z, origin } = ray;
                    if (cube !== undefined && underfoot(world, player, cube)) {
                        held.seat.set(cube, 0);
                        continue;
                    }
                    if ((pressed || throwing) && cube !== undefined) {
                        held.seat.set(cube, 0);
                        if (throwing)
                            setLinearVelocity(world, cube, {
                                x: x * THROW_SPEED,
                                y: y * THROW_SPEED,
                                z: z * THROW_SPEED,
                            });
                        continue;
                    }
                    if (pressed) {
                        const hit = grabHit(world, player, ray);
                        const anchor = hit && getLocalPoint(world, hit.body, hit.point);
                        if (hit && anchor) {
                            cube = hit.body;
                            const { point } = hit;
                            held.anchor.set(cube, anchor.x, anchor.y, anchor.z);
                            held.distance.set(
                                cube,
                                Math.hypot(
                                    point.x - origin.x,
                                    point.y - origin.y,
                                    point.z - origin.z,
                                ),
                            );
                            held.target.set(cube, point.x, point.y, point.z);
                            held.seat.set(cube, seat);
                            held.lastSeat.set(cube, seat);
                            setAwake(world, cube, true);
                        }
                        continue;
                    }
                    if (cube !== undefined) {
                        const distance = held.distance.get(cube);
                        const remaining = HOLD_DISTANCE - distance;
                        const reeled =
                            distance +
                            Math.sign(remaining) *
                                Math.min(Math.abs(remaining), REEL_SPEED * world.time.deltaTime);
                        held.distance.set(cube, reeled);
                        held.target.set(
                            cube,
                            origin.x + reeled * x,
                            origin.y + reeled * y,
                            origin.z + reeled * z,
                        );
                    }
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
                    const { target: position, anchor } = world.get(cube, HeldCube)!;
                    if (!world.has(target, Body)) {
                        world.add(target, Transform, { translation: position });
                        world.add(target, Body, { type: BodyType.Kinematic, enableSleep: 0 });
                    } else setTargetTransform(world, target, position, [0, 0, 0, 1]);
                    const motor = world.get(joint, MotorJoint);
                    if (!motor) {
                        const mass = getMassData(world, cube)!;
                        const g = world.resource(PhysicsWorldDefinition).gravity;
                        const weight = mass.mass * Math.hypot(g.x, g.y, g.z);
                        const { cx, cy, cz } = mass.inertia;
                        const lever = Math.sqrt((cx.x + cy.y + cz.z) / (3 * mass.mass));
                        world.add(joint, MotorJoint, {
                            a: target,
                            b: cube,
                            localAnchorB: anchor,
                            linearHertz: 7.5,
                            linearDampingRatio: 1,
                            maxSpringForce: 100 * weight,
                            maxVelocityTorque: 0.5 * lever * weight,
                            angularHertz: 6,
                            angularDampingRatio: 1,
                            maxSpringTorque: 5 * lever * weight,
                        });
                    } else if (motor.localAnchorB.some((value, axis) => value !== anchor[axis])) {
                        // Reconciliation can replace a predicted grip without freeing the cube.
                        world.storage(MotorJoint).localAnchorB.set(joint, ...anchor);
                    }
                }
            },
        },
    ],
};
