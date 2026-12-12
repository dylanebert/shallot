import { expect, test } from "bun:test";
import { Body, BodyType, PhysicsMeshes, PhysicsPlugin, Shape, ShapeKind } from "../../core/physics";
import { GlobalTransform, Transform, TransformPlugin } from "../../core/transform";
import { createApp, Time, World } from "../../engine";
import { characterScratch } from "./character";
import {
    Character,
    CharacterPlugin,
    GroundState,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    setLinearVelocity,
} from "./index";
import { shapeBodyId } from "./kernel/filtercolumns";
import { artifact } from "./kernel/kernel";
import { physicsBodyIndex, physicsState } from "./runtime";

async function scene(workerCount?: number) {
    const world = new World();
    for (const plugin of [TransformPlugin, PhysicsPlugin, CharacterPlugin])
        for (const registration of plugin.components!) world.registry.register(registration);
    if (workerCount !== undefined) world.resource(PhysicsWorldDefinition).workerCount = workerCount;
    await StandardPhysicsPlugin.initialize!(world);
    await StandardPhysicsPlugin.warm!(world);
    for (const system of [...StandardPhysicsPlugin.systems!, ...CharacterPlugin.systems!])
        world.addSystem(system);
    const eid = world.create();
    world.add(eid, Transform, { translation: [0, 0.9, 0] });
    world.add(eid, Body, { type: BodyType.Kinematic });
    world.add(eid, Shape, { kind: ShapeKind.Capsule });
    world.storage(Shape).capsuleCenter1.set(eid, 0, -0.5, 0, 0);
    world.storage(Shape).capsuleCenter2.set(eid, 0, 0.5, 0, 0);
    world.storage(Shape).radius.set(eid, 0.3);
    world.add(eid, Character);
    return {
        world,
        eid,
        dispose: () => {
            StandardPhysicsPlugin.dispose!(world);
            world.dispose();
        },
    };
}

test("the kinematic capsule mirrors the resolved endpoint without a second move or the rigid solver's speed cap", async () => {
    const { world, eid, dispose } = await scene();
    try {
        world.storage(Transform).translation.set(eid, 0, 100, 0);
        const c = world.storage(Character);
        c.velocity.set(eid, 1200, 0, 0, 0);
        world.step(Time.FIXED_DT);
        const endpoint = Math.fround(1200 * Math.fround(Time.FIXED_DT));
        expect(world.storage(Transform).translation.x.get(eid)).toBe(endpoint);
        expect(world.storage(Body).type.get(eid)).toBe(BodyType.Kinematic);
        const position = world.storage(GlobalTransform).translation;
        expect([position.x.get(eid), position.y.get(eid), position.z.get(eid)]).toEqual([
            endpoint,
            100,
            0,
        ]);
        expect(c.velocity.x.get(eid)).toBe(1200);
        expect(world.storage(GlobalTransform).translation.x.get(eid)).toBe(endpoint);
        for (let tick = 0; tick < 60; ++tick) {
            c.velocity.set(eid, 3, 0, 0, 0);
            world.step(Time.FIXED_DT);
            expect(world.storage(GlobalTransform).translation.x.get(eid)).toBe(
                world.storage(Transform).translation.x.get(eid),
            );
        }
    } finally {
        dispose();
    }
});

test("ascending platform carry stays grounded, but a jump relative to that platform leaves ground", async () => {
    const { world, eid, dispose } = await scene();
    try {
        const platform = floor(world, BodyType.Kinematic);
        StandardPhysicsPlugin.systems![0].update!(world);
        setLinearVelocity(world, platform, { x: 0, y: 2, z: 0 });
        const c = world.storage(Character);
        c.velocity.set(eid, 0, 2, 0, 0);
        world.step(Time.FIXED_DT);
        expect(c.groundState.get(eid)).toBe(GroundState.OnGround);
        expect(c.groundVelocity.y.get(eid)).toBe(2);
        c.velocity.set(eid, 0, 7, 0, 0);
        world.step(Time.FIXED_DT);
        expect(c.groundState.get(eid)).toBe(GroundState.InAir);
        expect(c.groundVelocity.y.get(eid)).toBe(0);
        expect(c.pogoVelocity.get(eid)).toBe(0);
    } finally {
        dispose();
    }
});

const floor = (world: World, type: BodyType = BodyType.Static) => {
    const eid = world.create();
    world.add(eid, Transform, { translation: [0, -0.5, 0] });
    world.add(eid, Body, { type });
    world.add(eid, Shape, { scale: [40, 1, 40, 0] });
    return eid;
};

test("a stepped character excludes every shape on its own body from planes and its pogo ray", async () => {
    const { world, eid, dispose } = await scene();
    try {
        floor(world);
        StandardPhysicsPlugin.systems![0].update!(world);
        // The ray starts inside the capsule, so a second own shape makes exclusion observable on the ray too.
        for (const [x, y] of [
            [0, -0.7],
            [0.8, 0],
        ]) {
            const shape = world.create();
            world.add(shape, Shape, { body: eid, kind: ShapeKind.Sphere });
            world.storage(Shape).sphereCenter.set(shape, x, y, 0, 0);
            world.storage(Shape).radius.set(shape, 0.1);
        }
        world.storage(Character).velocity.set(eid, 36, -12, 0, 0);
        world.step(Time.FIXED_DT);
        const s = world.resource(characterScratch);
        expect(s.groundShape).toBeGreaterThanOrEqual(0);
        const state = physicsState(world)!;
        const own = physicsBodyIndex(world, eid);
        expect(shapeBodyId(state, s.groundShape)).not.toBe(own);
        expect(s.count).toBeGreaterThan(0);
        for (let i = 0; i < s.count; ++i) expect(shapeBodyId(state, s.shapes[i])).not.toBe(own);
        expect(world.storage(Character).groundNormal.y.get(eid)).toBe(1);
        expect(world.storage(Transform).translation.x.get(eid)).toBeCloseTo(0.6, 6);
    } finally {
        dispose();
    }
});

test("ground above maxSlope reports steep ground and its normal", async () => {
    const { world, eid, dispose } = await scene();
    try {
        const slope = world.create();
        world.add(slope, Transform, {
            rotation: [0, 0, Math.sin(0.25), Math.cos(0.25)],
        });
        world.add(slope, Body);
        world.add(slope, Shape, { scale: [40, 0.2, 40, 0] });
        world.storage(Transform).translation.set(eid, 0, 1.8, 0);
        const c = world.storage(Character);
        c.maxSlope.set(eid, 0.1);
        c.velocity.set(eid, 3, -3, 1, 0);
        world.step(Time.FIXED_DT);
        expect(c.groundState.get(eid)).toBe(GroundState.OnSteepGround);
        expect(c.groundNormal.y.get(eid)).toBeGreaterThan(0);
        expect(c.groundNormal.y.get(eid)).toBeLessThan(Math.cos(c.maxSlope.get(eid)));
        c.maxSlope.set(eid, Math.PI / 4);
        c.velocity.set(eid, 0, -3, 0, 0);
        world.step(Time.FIXED_DT);
        expect(c.groundState.get(eid)).toBe(GroundState.OnGround);
    } finally {
        dispose();
    }
});

test("a sideways-moving kinematic platform reports velocity but does not carry the character", async () => {
    const { world, eid, dispose } = await scene();
    try {
        const platform = floor(world, BodyType.Kinematic);
        StandardPhysicsPlugin.systems![0].update!(world);
        setLinearVelocity(world, platform, { x: 2, y: 0, z: 0 });
        const c = world.storage(Character);
        for (let tick = 0; tick < 12; ++tick) {
            c.velocity.set(eid, 0, -1, 0, 0);
            world.step(Time.FIXED_DT);
            expect(c.groundState.get(eid)).toBe(GroundState.OnGround);
            expect([
                c.groundVelocity.x.get(eid),
                c.groundVelocity.y.get(eid),
                c.groundVelocity.z.get(eid),
            ]).toEqual([2, 0, 0]);
            expect(world.storage(Transform).translation.x.get(eid)).toBe(0);
            expect(c.velocity.x.get(eid)).toBe(0);
        }
        expect(world.storage(GlobalTransform).translation.x.get(platform)).toBeGreaterThan(0);
    } finally {
        dispose();
    }
});

test("walkable floors hold commanded horizontal speed uphill and downhill, but steep ground blocks", async () => {
    const speed = 3.1;
    const ticks = 60;
    const samples = [];
    for (const degrees of [0, -15, 15, -30, 30, 44, 60]) {
        const { world, eid, dispose } = await scene();
        try {
            const angle = (degrees * Math.PI) / 180;
            const slope = world.create();
            world.add(slope, Transform, {
                translation: [0.5 * Math.sin(angle), -0.5 * Math.cos(angle), 0],
                rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
            });
            world.add(slope, Body);
            world.add(slope, Shape, { scale: [40, 1, 40, 0] });
            const position = world.storage(Transform).translation;
            position.set(eid, 0, 0.55 + 0.3 / Math.cos(angle), 0);
            const c = world.storage(Character);
            c.pogoRest.set(eid, 1 + 0.05 / 0.3);
            c.steepWalls.set(eid, 1);
            const startY = position.y.get(eid);
            const grade = Math.tan(angle);
            let grounded = 0;
            let maxError = 0;
            let furthest = 0;
            for (let tick = 0; tick < ticks; ++tick) {
                const x = position.x.get(eid);
                c.velocity.set(eid, speed, 0, 0, 0);
                world.tick();
                if (c.groundState.get(eid) === GroundState.OnGround) ++grounded;
                if (degrees !== 60) {
                    expect(c.velocity.y.get(eid)).toBeCloseTo(0, 4);
                    expect(
                        Math.abs(position.y.get(eid) - startY - position.x.get(eid) * grade),
                    ).toBeLessThan(0.06);
                }
                furthest = Math.max(furthest, position.x.get(eid));
                maxError = Math.max(
                    maxError,
                    Math.abs((position.x.get(eid) - x) / Time.FIXED_DT - speed),
                    Math.abs(c.velocity.x.get(eid) - speed),
                );
            }
            samples.push({
                grounded,
                maxError,
                speed: position.x.get(eid) / (ticks * Time.FIXED_DT),
                furthest,
                state: c.groundState.get(eid),
            });
        } finally {
            dispose();
        }
    }
    const flat = samples[0].speed;
    expect(Math.abs(flat - speed)).toBeLessThan(speed * 0.01);
    for (const sample of samples.slice(0, -1)) {
        expect(sample.grounded).toBe(ticks);
        expect(Math.abs(sample.speed - flat)).toBeLessThan(flat * 0.01);
        expect(sample.maxError).toBeLessThan(flat * 0.01);
    }
    const steep = samples.at(-1)!;
    expect(steep.state).toBe(GroundState.OnSteepGround);
    expect(steep.furthest).toBeLessThan(0.05);
});

function joinedFloors(world: World, before: number, after: number) {
    const geometry = world.resource(PhysicsMeshes).add({
        name: "joined floors",
        vertices: new Float32Array([
            -4,
            -4 * before,
            -2,
            -4,
            -4 * before,
            2,
            0,
            0,
            -2,
            0,
            0,
            2,
            4,
            4 * after,
            -2,
            4,
            4 * after,
            2,
        ]),
        indices: new Uint32Array([0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5]),
    });
    const floor = world.create();
    world.add(floor, Transform);
    world.add(floor, Body);
    world.add(floor, Shape, { kind: ShapeKind.Mesh, geometry });
}

for (const [kernel, workers] of [
    ["single", 0],
    ["shared", 2],
] as const) {
    for (const edge of ["ramp foot", "crest", "walkable boundary"] as const) {
        test(`${kernel} kernel follows ${edge}`, async () => {
            const { world, eid, dispose } = await scene(workers);
            try {
                expect(artifact(world)).toBe(kernel);
                const boundary = edge === "walkable boundary";
                const before =
                    edge === "ramp foot" ? 0 : Math.tan((Math.PI / 180) * (boundary ? 29.9 : 30));
                const after =
                    edge === "crest" ? 0 : Math.tan((Math.PI / 180) * (boundary ? 30.1 : 30));
                joinedFloors(world, before, after);
                const position = world.storage(Transform).translation;
                const c = world.storage(Character);
                if (boundary) c.maxSlope.set(eid, Math.PI / 6);
                c.pogoRest.set(eid, 1 + 0.01 / 0.3);
                const startX = boundary ? -0.05 : -0.22;
                const radius = 0.3;
                const support = (x: number) => {
                    const left = before * x + radius * Math.hypot(1, before);
                    const right = after * x + radius * Math.hypot(1, after);
                    if (edge !== "crest") return Math.max(left, right);
                    if (x <= -radius * Math.sin(Math.PI / 6)) return left;
                    if (x >= 0) return right;
                    return Math.sqrt(radius * radius - x * x);
                };
                position.set(eid, startX, 0.5 + support(startX), 0);
                const samples = [];
                for (let tick = 0; tick < (boundary ? 1 : 8); ++tick) {
                    const x = position.x.get(eid);
                    c.velocity.set(eid, 3.1, 0, 0, 0);
                    world.tick();
                    const end = position.x.get(eid);
                    samples.push({
                        x: end,
                        clearance: position.y.get(eid) - 0.5 - support(end),
                        speed: (end - x) / Time.FIXED_DT,
                        vy: c.velocity.y.get(eid),
                        vx: c.velocity.x.get(eid),
                        state: c.groundState.get(eid),
                    });
                }
                if (boundary) {
                    const [sample] = samples;
                    expect(sample.vx).toBeLessThan(3);
                    expect(sample.speed).toBeLessThan(3);
                    expect(sample.x).toBeLessThan(0);
                    expect(sample.state).toBe(GroundState.OnGround);
                    expect(sample.clearance).toBeGreaterThan(-0.007);
                    expect(sample.clearance).toBeLessThan(0.02);
                    // The steep face clips into its tangent, not into the walkable floor's motion.
                    expect(sample.vy).toBeCloseTo((3.1 * after) / (1 + after * after), 4);
                } else {
                    for (const sample of samples) expect(Math.abs(sample.vy)).toBeLessThan(0.001);
                    for (const sample of samples) {
                        expect(sample.state).toBe(GroundState.OnGround);
                        expect(Math.abs(sample.speed - 3.1)).toBeLessThan(0.031);
                        expect(Math.abs(sample.vx - 3.1)).toBeLessThan(0.031);
                        expect(sample.clearance).toBeGreaterThan(-0.007);
                        expect(sample.clearance).toBeLessThan(0.02);
                    }
                }
            } finally {
                dispose();
            }
        });
    }
}

async function walkInto(stepHeight: number, steepWalls: number): Promise<number> {
    const { world, eid, dispose } = await scene();
    try {
        floor(world);
        const step = world.create();
        world.add(step, Transform, { translation: [0, stepHeight / 2, -3] });
        world.add(step, Body, { type: BodyType.Static });
        world.add(step, Shape, { scale: [8, stepHeight, 2, 0] });
        const c = world.storage(Character);
        c.pogoRest.set(eid, 1 + 0.05 / 0.3);
        c.steepWalls.set(eid, steepWalls);
        let furthest = 0;
        for (let tick = 0; tick < 120; ++tick) {
            const grounded = c.groundState.get(eid) === GroundState.OnGround;
            c.velocity.set(
                eid,
                0,
                grounded ? 0 : c.velocity.y.get(eid) - 30 * Time.FIXED_DT,
                -4,
                0,
            );
            world.step(Time.FIXED_DT);
            furthest = Math.min(furthest, world.storage(GlobalTransform).translation.z.get(eid));
        }
        return furthest;
    } finally {
        dispose();
    }
}

test("without steep walls a capsule rides its rounding up a step edge", async () => {
    expect(await walkInto(0.15, 0)).toBeLessThan(-4);
});

test("steep walls stop a capsule riding its rounding up that step edge", async () => {
    expect(await walkInto(0.15, 1)).toBeGreaterThan(-2);
});

// The far platform puts an awake body's center 10 km from the origin, where f32 spacing is coarse.
const FAR = 10000;
const RISE = 0.05;

async function grounds() {
    const app = await createApp({ defaults: false, plugins: [CharacterPlugin] });
    const world = app.world;
    const ground = (x: number, type: BodyType) => {
        const eid = world.create();
        world.add(eid, Transform, { translation: [x, -0.5, 0] });
        world.add(eid, Body, { type });
        world.add(eid, Shape, { scale: [4, 1, 4, 0] });
    };
    const character = (x: number) => {
        const eid = world.create();
        world.add(eid, Transform, { translation: [x, 1.4, 0] });
        world.add(eid, Body, { type: BodyType.Kinematic });
        world.add(eid, Shape, { kind: ShapeKind.Capsule, radius: 0.3 });
        world.add(eid, Character);
        return eid;
    };
    const rise = (eid: number) => {
        world.storage(Character).velocity.set(eid, 0, RISE, 0, 0);
        world.tick();
        return world.storage(Character).groundState.get(eid);
    };
    return { app, world, ground, character, rise };
}

async function riseAlone(): Promise<number> {
    const { app, ground, character, rise, world } = await grounds();
    try {
        ground(0, BodyType.Static);
        const eid = character(0);
        world.tick();
        return rise(eid);
    } finally {
        app.dispose();
    }
}

test("a character's ground state does not depend on another character's position", async () => {
    const alone = await riseAlone();
    expect(alone).toBe(GroundState.InAir);
    const { app, ground, character, rise, world } = await grounds();
    try {
        ground(FAR, BodyType.Kinematic);
        character(FAR);
        ground(0, BodyType.Static);
        const eid = character(0);
        world.tick();
        expect(rise(eid)).toBe(alone);
    } finally {
        app.dispose();
    }
});

test("a character's ground state does not depend on the platform it stood on before", async () => {
    const alone = await riseAlone();
    const { app, ground, character, rise, world } = await grounds();
    try {
        ground(FAR, BodyType.Kinematic);
        ground(0, BodyType.Static);
        const eid = character(FAR);
        world.tick();
        world.storage(Transform).translation.set(eid, 0, 1.4, 0);
        world.tick();
        expect(rise(eid)).toBe(alone);
    } finally {
        app.dispose();
    }
});

test("a restored world agrees with an unbroken run after the character changed ground", async () => {
    const { app, ground, character, rise, world } = await grounds();
    try {
        ground(FAR, BodyType.Kinematic);
        ground(0, BodyType.Static);
        const eid = character(0);
        world.tick();
        const saved = world.snapshot();
        const unbroken = rise(eid);
        world.storage(Transform).translation.set(eid, FAR, 1.4, 0);
        world.tick();
        world.restore(saved);
        expect(rise(eid)).toBe(unbroken);
    } finally {
        app.dispose();
    }
});
