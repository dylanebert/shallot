import { expect, test } from "bun:test";
import { expectWarning } from "../../../scripts/test-console";
import {
    Body,
    BodyType,
    Compounds,
    PhysicsMeshes,
    Shape,
    ShapeKind,
    SphericalJoint,
} from "../../core/physics";
import { GlobalTransform, Transform } from "../../core/transform";
import { createApp, type System, Time, type World } from "../../engine";
import {
    applyAngularImpulse,
    applyForce,
    applyForceToCenter,
    applyLinearImpulse,
    applyLinearImpulseToCenter,
    applyTorque,
    applyWind,
    Character,
    CharacterPlugin,
    castBodyRay,
    castBodyShape,
    castRay,
    castRayClosest,
    castShape,
    castShapeClosest,
    collideBodyMover,
    collideMover,
    computeBodyAABB,
    emptyQueryHit,
    explode,
    getAngularVelocity,
    getBodyTransform,
    getContactData,
    getInverseMass,
    getJointLinearSeparation,
    getLocalPoint,
    getMassData,
    getPogoJointCurrentLength,
    getPogoJointCurrentSpeed,
    getPogoJointImpulse,
    getSensorData,
    getWorldInverseRotationalInertia,
    isAwake,
    overlapAABB,
    overlapBodyShape,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    setAngularVelocity,
    setAwake,
    setLinearVelocity,
    setMassData,
    setTargetTransform,
    setTransform,
    stepPhysics,
    timeOfImpactBodyMover,
} from ".";

function spawnBall(world: World): number {
    const eid = world.create();
    world.add(eid, Body, { type: BodyType.Dynamic });
    world.add(eid, Shape, { kind: ShapeKind.Sphere, radius: 0.5 });
    return eid;
}

function reads(world: World, eid: number) {
    return [
        isAwake(world, eid),
        getMassData(world, eid),
        computeBodyAABB(world, eid),
        getLocalPoint(world, eid, { x: 0, y: 0, z: 0 }),
    ];
}

test("a body destroyed or recycled since the last fixed sync reads null and publishes no predecessor state", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const world = app.world;
        const falling = spawnBall(world);
        for (let i = 0; i < 30; i++) world.tick();
        expect(reads(world, falling).every((value) => value !== null)).toBe(true);
        world.destroy(falling);
        expect(reads(world, falling)).toEqual([null, null, null, null]);

        const recycled = spawnBall(world);
        expect(recycled).toBe(falling);
        expect(reads(world, recycled)).toEqual([null, null, null, null]);
        const velocity = () => Array.from(world.get(recycled, GlobalTransform)!.linearVelocity);
        setTransform(world, recycled, [0, 10, 0], [0, 0, 0, 1]);
        expect(velocity()).toEqual([0, 0, 0]);
        setLinearVelocity(world, recycled, { x: 0, y: 3, z: 0 });
        expect(velocity()).toEqual([0, 0, 0]);

        world.tick();
        expect(isAwake(world, recycled)).toBe(true);
        expect(world.get(recycled, GlobalTransform)!.linearVelocity[1]).toBeLessThan(0);
    } finally {
        app.dispose();
    }
});

const round = (value: { x: number; y: number; z: number }) =>
    [value.x, value.y, value.z].map((lane) => Number(lane.toPrecision(4)) + 0);

test("each force, impulse and velocity call moves its body along every axis", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const { world } = app;
        world.resource(PhysicsWorldDefinition).gravity = { x: 0, y: 0, z: 0 };
        const v = { x: 1, y: 2, z: 3 };
        const dt = Time.FIXED_DT;
        const at = { x: 0, y: 0, z: 0 };
        // About the origin, a push p at the point r turns the body by r x p.
        const off = { x: 0, y: 0, z: 1 };
        const turned = { x: -2, y: 1, z: 0 };
        const none = { x: 0, y: 0, z: 0 };
        const cases: [string, (eid: number) => void, object, object, number][] = [
            ["setLinearVelocity", (eid) => setLinearVelocity(world, eid, v), v, none, 1],
            ["setAngularVelocity", (eid) => setAngularVelocity(world, eid, v), none, v, 1],
            ["applyForceToCenter", (eid) => applyForceToCenter(world, eid, v), v, none, dt],
            ["applyForce", (eid) => applyForce(world, eid, v, off), v, turned, dt],
            ["applyTorque", (eid) => applyTorque(world, eid, v), none, v, dt],
            ["applyLinearImpulse", (eid) => applyLinearImpulse(world, eid, v, off), v, turned, 1],
            ["to center", (eid) => applyLinearImpulseToCenter(world, eid, v), v, none, 1],
            ["applyAngularImpulse", (eid) => applyAngularImpulse(world, eid, v), none, v, 1],
        ];
        for (const [name, call, linear, angular, scale] of cases) {
            const eid = world.create();
            world.add(eid, Body, { type: BodyType.Dynamic });
            world.tick();
            const unit = {
                cx: { x: 1, y: 0, z: 0 },
                cy: { x: 0, y: 1, z: 0 },
                cz: { x: 0, y: 0, z: 1 },
            };
            setMassData(world, eid, { mass: 1, center: at, inertia: unit });
            // The calls share their scratch vector: nothing of an earlier one may remain.
            applyForce(world, eid, none, none);
            call(eid);
            world.tick();
            const [x, y, z] = world.get(eid, GlobalTransform)!.linearVelocity as [
                number,
                number,
                number,
            ];
            const scaled = (value: object) =>
                round(
                    Object.fromEntries(
                        Object.entries(value).map(([k, n]) => [k, n * scale]),
                    ) as never,
                );
            expect([name, round({ x, y, z })]).toEqual([name, scaled(linear)]);
            // The step turns a spinning body, which rounds its momentum.
            const spin = getAngularVelocity(world, eid)!;
            for (const [axis, lane] of Object.entries(angular))
                expect(spin[axis as "x"]).toBeCloseTo((lane as number) * scale, 2);
            world.destroy(eid);
        }
    } finally {
        await app.dispose();
    }
});

test("a joint's linear separation is the distance between its anchors", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const { world } = app;
        const [a, b] = [0, 5].map((x) => {
            const eid = world.create();
            world.add(eid, Transform, { translation: [x, 0, 0] });
            world.add(eid, Body);
            return eid;
        });
        const joint = world.create();
        world.add(joint, SphericalJoint, { a, b, localAnchorA: [2, 0, 0] });
        expect(getJointLinearSeparation(world, joint)).toBeNull();
        world.tick();
        expect(getJointLinearSeparation(world, joint)).toBeCloseTo(3);
        world.remove(joint, SphericalJoint);
        expect(getJointLinearSeparation(world, joint)).toBeNull();
    } finally {
        await app.dispose();
    }
});

test("every call ignores an entity the solver does not hold", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const { world } = app;
        world.tick();
        const eid = spawnBall(world);
        const v = { x: 1, y: 2, z: 3 };
        const placed = { p: v, q: { v: { x: 0, y: 0, z: 0 }, s: 1 } };
        const ball = { points: [{ x: 0, y: 0, z: 0 }], count: 1, radius: 1 };
        const mover = { center1: v, center2: v, radius: 1 };
        const before = world.get(eid, GlobalTransform);
        const mass = {
            mass: 1,
            center: v,
            inertia: { cx: { ...v }, cy: { ...v }, cz: { ...v } },
        };
        setLinearVelocity(world, eid, v);
        setAngularVelocity(world, eid, v);
        setTargetTransform(world, eid, [1, 2, 3], [0, 0, 0, 1]);
        applyForce(world, eid, v, v);
        applyForceToCenter(world, eid, v);
        applyTorque(world, eid, v);
        applyLinearImpulse(world, eid, v, v);
        applyLinearImpulseToCenter(world, eid, v);
        applyAngularImpulse(world, eid, v);
        applyWind(world, eid, v, 1, 1, 10, true);
        setMassData(world, eid, mass);
        setAwake(world, eid, false);
        explode(world, { maskBits: 1n, position: v, radius: 9, falloff: 1, impulsePerArea: 9 });
        expect(world.get(eid, GlobalTransform)).toEqual(before);
        expect([
            getBodyTransform(world, eid),
            getAngularVelocity(world, eid),
            getInverseMass(world, eid),
            getWorldInverseRotationalInertia(world, eid),
            getMassData(world, eid),
            getJointLinearSeparation(world, eid),
            getPogoJointImpulse(world, eid),
            getPogoJointCurrentSpeed(world, eid),
            getPogoJointCurrentLength(world, eid),
            getContactData(world, eid, eid),
            getSensorData(world, eid),
        ]).toEqual(Array(11).fill(null));
        for (const cast of [
            (out: ReturnType<typeof emptyQueryHit>) =>
                castBodyRay(world, eid, v, v, placed as never, out),
            (out: ReturnType<typeof emptyQueryHit>) =>
                castBodyShape(world, eid, v, ball as never, v, placed as never, out),
        ]) {
            const out = { ...emptyQueryHit(), shape: 9, fraction: 1 };
            expect(cast(out)).toBe(false);
            expect(out).toEqual(emptyQueryHit());
        }
        expect(overlapBodyShape(world, eid, v, ball as never, placed as never)).toBe(false);
        expect(collideBodyMover(world, eid, v, mover, placed as never).count).toBe(0);
        const toi = timeOfImpactBodyMover(
            world,
            eid,
            v,
            mover,
            v,
            placed as never,
            placed as never,
        );
        expect([toi.shape, toi.body, toi.fraction]).toEqual([0, 0, 1]);
        world.tick();
        expect(getAngularVelocity(world, eid)).toEqual({ x: 0, y: 0, z: 0 });
        expect(isAwake(world, eid)).toBe(true);
    } finally {
        await app.dispose();
    }
});

test("queries report every field of a hit on a mesh triangle and a compound child", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const { world } = app;
        // Two triangles facing +z, the second to the right.
        const mesh = world.resource(PhysicsMeshes).add({
            name: "wall",
            vertices: new Float32Array([0, 0, 0, 2, 0, 0, 0, 2, 0, 4, 0, 0, 6, 0, 0, 4, 2, 0]),
            indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
        });
        const material = (userMaterialId: bigint) => ({
            friction: 0.5,
            restitution: 0,
            rollingResistance: 0,
            tangentVelocity: [0, 0, 0] as [number, number, number],
            userMaterialId,
            customColor: 0,
        });
        const compound = world.resource(Compounds).add({
            name: "pair",
            spheres: [
                { center: [0, 0, 0], radius: 1, material: material(3n) },
                { center: [4, 0, 0], radius: 1, material: material(1n << 40n) },
            ],
        });
        const wall = world.create();
        world.add(wall, Body);
        world.add(wall, Shape, { kind: ShapeKind.Mesh, geometry: mesh, userMaterialIdHigh: 7 });
        const balls = world.create();
        world.add(balls, Transform, { translation: [0, 10, 0] });
        world.add(balls, Body);
        world.add(balls, Shape, { kind: ShapeKind.Compound, geometry: compound });
        world.tick();
        const point = { points: [{ x: 0, y: 0, z: 0 }], count: 1, radius: 0.25 };
        const down = { x: 0, y: 0, z: -4 };
        const cases = [
            {
                body: wall,
                from: { x: 4.5, y: 0.5, z: 3 },
                z: 0,
                triangle: 1,
                child: 0,
                id: 7n << 32n,
            },
            {
                body: balls,
                from: { x: 4, y: 10, z: 3 },
                z: 1,
                triangle: undefined,
                child: 1,
                id: 1n << 40n,
            },
        ];
        for (const { body, from, z, triangle, child, id } of cases) {
            const hits: ReturnType<typeof emptyQueryHit>[] = [];
            const keep = (hit: ReturnType<typeof emptyQueryHit>) => {
                hits.push(structuredClone(hit));
                return hit.fraction;
            };
            castRay(world, from, down, keep);
            castShape(world, from, point as never, down, keep);
            const closest = [emptyQueryHit(), emptyQueryHit()];
            expect(castRayClosest(world, from, down, closest[0]!)).toBe(true);
            expect(castShapeClosest(world, from, point as never, down, closest[1]!)).toBe(true);
            expect(hits).toEqual(closest);
            for (const [i, hit] of hits.entries()) {
                expect([hit.shape, hit.body, hit.childIndex, hit.userMaterialId]).toEqual([
                    body,
                    body,
                    child,
                    id,
                ]);
                if (triangle !== undefined) expect(hit.triangleIndex).toBe(triangle);
                expect(hit.point.x).toBeCloseTo(from.x, 4);
                expect(hit.point.y).toBeCloseTo(from.y, 4);
                expect(hit.point.z).toBeCloseTo(z, 2);
                expect(round(hit.normal)).toEqual([0, 0, 1]);
                expect(hit.fraction).toBeCloseTo((3 - z - (i ? 0.25 : 0)) / 4, 2);
            }
            const mover = {
                center1: { x: 0, y: 0, z: 0 },
                center2: { x: 0, y: 0.1, z: 0 },
                radius: 0.5,
            };
            const near = { ...from, z: z + 0.4 };
            const planes = collideMover(world, near, mover);
            expect(planes.count).toBe(1);
            const { shape, plane } = planes.records[0]!;
            expect([shape, plane.childIndex]).toEqual([body, child]);
            if (triangle !== undefined) expect(plane.triangleIndex).toBe(triangle);
            expect(collideMover(world, near, mover, 0).count).toBe(0);
        }
        // Between the triangles, one shape offers two planes.
        const between = { x: 3, y: 0.5, z: 0.5 };
        const wide = { center1: { x: 0, y: 0, z: 0 }, center2: { x: 0, y: 0.1, z: 0 }, radius: 2 };
        expect(collideMover(world, between, wide).count).toBe(2);
        expect(collideMover(world, between, wide, 1).count).toBe(1);
    } finally {
        await app.dispose();
    }
});

test("a closest cast inside a callback leaves the outer query's callback in place", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const { world } = app;
        for (const x of [2, 4, 6]) {
            const eid = world.create();
            world.add(eid, Transform, { translation: [x, 0, 0] });
            world.add(eid, Body);
            world.add(eid, Shape, { kind: ShapeKind.Sphere });
        }
        world.tick();
        const seen: number[] = [];
        const out = emptyQueryHit();
        const origin = { x: 0, y: 0, z: 0 };
        const bounds = {
            lowerBound: { x: 0, y: -1, z: -1 },
            upperBound: { x: 10, y: 1, z: 1 },
        };
        overlapAABB(world, bounds, (_, body) => {
            seen.push(body);
            expect(castRayClosest(world, origin, { x: 10, y: 0, z: 0 }, out)).toBe(true);
            return true;
        });
        expect(seen.sort()).toEqual([1, 2, 3]);
        expect(out.body).toBe(1);
    } finally {
        await app.dispose();
    }
});

test("stepPhysics refuses a timestep or substep count it cannot solve", async () => {
    const refused: unknown[] = [];
    const caller: System = {
        name: "caller",
        group: "fixed",
        update(world) {
            for (const [dt, substeps] of [
                [-1, 4],
                [Number.NaN, 4],
                [Number.POSITIVE_INFINITY, 4],
                [0.01, 0],
                [0.01, -1],
                [0.01, 1.5],
            ] as const)
                try {
                    stepPhysics(world, dt, substeps);
                } catch (error) {
                    refused.push((error as Error).message);
                }
        },
    };
    const app = await createApp({
        defaults: false,
        plugins: [
            StandardPhysicsPlugin,
            { name: "Caller", systems: [caller], recovery: "stateless" },
        ],
    });
    try {
        app.world.tick();
        const step = "stepPhysics requires a finite non-negative timeStep";
        const substeps = "stepPhysics requires a positive integer subStepCount";
        expect(refused).toEqual([step, step, step, substeps, substeps, substeps]);
    } finally {
        await app.dispose();
    }
});

test("a Character moves only a uniformly scaled kinematic capsule, and marks the pose it writes", async () => {
    const app = await createApp({ defaults: false, plugins: [CharacterPlugin] });
    try {
        const { world } = app;
        const eid = world.create();
        world.add(eid, Transform);
        world.add(eid, Body, { type: BodyType.Kinematic });
        world.add(eid, Shape, { kind: ShapeKind.Capsule });
        world.add(eid, Character, { velocity: [6, 0, 0] });
        // No step publishes the pose here, so the move alone marks it.
        world.resource(PhysicsWorldDefinition).enableAutomaticStep = false;
        const translation = world.fieldStorage(Transform, "translation");
        const x = () => world.storage(Transform).translation.x.get(eid);
        world.tick();
        expect(x()).toBeCloseTo(0.1);
        world.incrementChangeTick();
        const since = world.incrementChangeTick();
        world.tick();
        expect(translation.changeTicks[eid >>> 5]).toBeGreaterThan(since);
        // An uneven scale has no capsule: the shape is refused and the character waits.
        const before = x();
        world.storage(Transform).scale.set(eid, 1, 2, 1);
        expectWarning(/requires uniform body Transform.scale/);
        world.tick();
        expect(x()).toBe(before);
        world.storage(Transform).scale.set(eid, 1, 1, 1);
        world.tick();
        expect(x()).toBeGreaterThan(before);
        world.storage(Body).type.set(eid, BodyType.Dynamic);
        expect(() => world.tick()).toThrow(
            `Character entity ${eid} requires a kinematic capsule Body`,
        );
    } finally {
        await app.dispose();
    }
});
