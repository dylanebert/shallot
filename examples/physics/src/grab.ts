import {
    Body,
    BodyType,
    Camera,
    Devices,
    GlobalTransform,
    InputPlugin,
    MotorJoint,
    Outline,
    OutlinePlugin,
    type Plugin,
    qRotate,
    recoverResource,
    type System,
    Transform,
    type World,
} from "@dylanebert/shallot";
import { Orbit, OrbitMode } from "@dylanebert/shallot/extras";
import { viewportToWorld } from "@dylanebert/shallot/rendering";
import {
    castRayClosest,
    emptyQueryHit,
    getLocalPoint,
    getMassData,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    setAwake,
    setTargetTransform,
} from "@dylanebert/shallot/standard/physics";
import { CharacterSample, characterDrag } from "./character";
import { CollisionState } from "./collision";
import { CollisionDebug, debugDrag } from "./collision-debug";
import { collisionDrag } from "./collision-drag";
import { ManifoldSample } from "./manifold";
import { manifoldDrag } from "./manifold-drag";

export const Grab = {
    create: () => ({
        outlined: 0,
        mouse: 0,
        joint: 0,
        body: 0,
        fraction: 0,
        point: [0, 0, 0] as [number, number, number],
        pending: false,
        held: false,
        camera: 0,
        orbitMode: OrbitMode.Free as number,
        origin: { x: 0, y: 0, z: 0 },
        translation: { x: 0, y: 0, z: 0 },
        hit: emptyQueryHit(),
    }),
};

export function release(world: World): void {
    const grab = world.resource(Grab);
    if (grab.joint) world.destroy(grab.joint);
    if (grab.mouse) world.destroy(grab.mouse);
    grab.mouse = grab.joint = grab.body = 0;
    if (grab.camera) {
        world.storage(Orbit).mode.set(grab.camera, grab.orbitMode);
        grab.camera = 0;
    }
}

export function pick(world: World, sampled = false): void {
    const grab = world.resource(Grab);
    release(world);
    if (!sampled && !castRayClosest(world, grab.origin, grab.translation, grab.hit)) return;
    const body = grab.hit.body;
    if (world.storage(Body).type.get(body) !== BodyType.Dynamic) return;
    const mass = getMassData(world, body);
    if (!mass) return;
    const hit = grab.hit;
    grab.point = [hit.point.x, hit.point.y, hit.point.z];
    grab.fraction = hit.fraction;
    grab.body = body;
    const anchor = getLocalPoint(world, body, hit.point)!;
    grab.mouse = world.create();
    world.add(grab.mouse, Transform, { translation: grab.point });
    world.add(grab.mouse, Body, { type: BodyType.Kinematic, enableSleep: 0 });
    const gravity = world.resource(PhysicsWorldDefinition).gravity;
    const f = Math.fround;
    const g = f(
        Math.sqrt(
            f(f(f(gravity.x * gravity.x) + f(gravity.y * gravity.y)) + f(gravity.z * gravity.z)),
        ),
    );
    const mg = f(mass.mass * g);
    const trace = f(f(mass.inertia.cx.x + mass.inertia.cy.y) + mass.inertia.cz.z);
    const lever = mass.mass > 0 ? f(Math.sqrt(f(trace / f(3 * mass.mass)))) : 0;
    grab.joint = world.create();
    world.add(grab.joint, MotorJoint, {
        a: grab.mouse,
        b: body,
        localAnchorB: [anchor.x, anchor.y, anchor.z],
        linearHertz: 7.5,
        linearDampingRatio: 1,
        maxSpringForce: f(100 * mg),
        maxVelocityTorque: f(f(0.5 * lever) * mg),
    });
    setAwake(world, body, true);
}

const SampleGrab: System = {
    name: "sample-grab",
    group: "setup",
    update(world) {
        const grab = world.resource(Grab);
        const devices = world.resource(Devices);
        grab.held = devices.enabled && devices.pointer.left;
        if (!grab.held) grab.pending = false;
        let pointerX = devices.pointer.x;
        let pointerY = devices.pointer.y;
        for (const event of devices.pointer.buttonEvents) {
            if (event.button === "left" && event.pressed && grab.held) {
                grab.pending = true;
                pointerX = event.x;
                pointerY = event.y;
            }
        }
        for (const camera of world.query([Camera])) {
            if (
                world.has(camera, Orbit) &&
                world.storage(Orbit).mode.get(camera) === OrbitMode.Manual
            ) {
                release(world);
                grab.pending = grab.held = false;
                if (grab.outlined && world.has(grab.outlined, Outline))
                    world.remove(grab.outlined, Outline);
                grab.outlined = 0;
                return;
            }
            const ray = viewportToWorld(world, camera, pointerX, pointerY);
            if (!ray) continue;
            grab.origin.x = ray.origin[0];
            grab.origin.y = ray.origin[1];
            grab.origin.z = ray.origin[2];
            const q = world.storage(GlobalTransform).rotation;
            const x = q.x.get(camera),
                y = q.y.get(camera),
                z = q.z.get(camera),
                w = q.w.get(camera);
            const [forwardX, forwardY, forwardZ] = qRotate(x, y, z, w, 0, 0, -1);
            const cameraStorage = world.storage(Camera);
            // Keep the fraction between the near and far planes, as Camera::BuildPickRay does.
            const reach =
                (cameraStorage.far.get(camera) - cameraStorage.near.get(camera)) /
                (ray.dir[0] * forwardX + ray.dir[1] * forwardY + ray.dir[2] * forwardZ);
            grab.translation.x = ray.dir[0] * reach;
            grab.translation.y = ray.dir[1] * reach;
            grab.translation.z = ray.dir[2] * reach;
            const collision = world.resource(CollisionState).scene;
            const debug = world.resource(CollisionDebug).scene === "shapeDistance";
            if (
                world.resource(ManifoldSample).scene ||
                world.resource(CharacterSample).scene ||
                collision === "shapeCast" ||
                collision === "overlapWorld" ||
                debug
            ) {
                const tracking = (
                    world.resource(ManifoldSample).scene
                        ? manifoldDrag
                        : debug
                          ? debugDrag
                          : collision === "shapeCast" || collision === "overlapWorld"
                            ? collisionDrag
                            : characterDrag
                )(world, grab.origin, grab.translation, grab.pending, grab.held);
                grab.pending = false;
                if (tracking && !grab.camera && world.has(camera, Orbit)) {
                    grab.camera = camera;
                    grab.orbitMode = world.storage(Orbit).mode.get(camera);
                    world.storage(Orbit).mode.set(camera, OrbitMode.Locked);
                } else if (!tracking) release(world);
                break;
            }
            const hit =
                devices.enabled &&
                (devices.pointer.hover || grab.pending) &&
                castRayClosest(world, grab.origin, grab.translation, grab.hit);
            const hovered =
                hit && world.storage(Body).type.get(grab.hit.body) === BodyType.Dynamic
                    ? grab.hit.body
                    : 0;
            if (!grab.held) release(world);
            if (grab.pending) {
                if (hovered) pick(world, true);
                grab.pending = false;
                if (grab.body && world.has(camera, Orbit)) {
                    grab.camera = camera;
                    grab.orbitMode = world.storage(Orbit).mode.get(camera);
                    world.storage(Orbit).mode.set(camera, OrbitMode.Locked);
                }
            }
            const target = grab.body || hovered;
            if (target !== grab.outlined) {
                if (grab.outlined && world.has(grab.outlined, Outline))
                    world.remove(grab.outlined, Outline);
                if (target) world.add(target, Outline, { color: 0xeee9df, width: 4 });
                grab.outlined = target;
            }
            break;
        }
    },
};
const UpdateGrab: System = {
    name: "update-grab",
    group: "fixed",
    before: StandardPhysicsPlugin.systems?.filter((system) => system.group === "fixed"),
    update(world) {
        const grab = world.resource(Grab);
        const collision = world.resource(CollisionState).scene;
        if (
            world.resource(ManifoldSample).scene ||
            world.resource(CharacterSample).scene ||
            collision === "shapeCast" ||
            collision === "overlapWorld"
        )
            return;
        // Destroying the held body clears its joint's end.
        if (!grab.held || (grab.joint && !world.storage(MotorJoint).b.get(grab.joint))) {
            release(world);
            return;
        }
        if (grab.pending) {
            pick(world);
            grab.pending = false;
        }
        if (!grab.mouse) return;
        const o = grab.origin,
            t = grab.translation;
        grab.point[0] = o.x + grab.fraction * t.x;
        grab.point[1] = o.y + grab.fraction * t.y;
        grab.point[2] = o.z + grab.fraction * t.z;
        setTargetTransform(world, grab.mouse, grab.point, [0, 0, 0, 1]);
    },
};
export const GrabPlugin: Plugin = {
    name: "Grab",
    dependencies: [InputPlugin, OutlinePlugin],
    systems: [SampleGrab, UpdateGrab],
    recovery: recoverResource(Grab),
};
