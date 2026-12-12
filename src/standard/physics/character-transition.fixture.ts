import { Body, BodyType, PhysicsMeshes, Shape, ShapeKind } from "../../core/physics";
import { Transform } from "../../core/transform";
import { createApp, Time } from "../../engine";
import { Character, CharacterPlugin, PhysicsWorldDefinition } from "./index";
import { artifact } from "./kernel/kernel";

export const artifacts = [
    ["single", 0],
    ["shared", 2],
] as const;
export const transitions = ["ramp foot", "crest", "walkable boundary"] as const;

export function transition(edge: (typeof transitions)[number]) {
    const boundary = edge === "walkable boundary";
    const before = edge === "ramp foot" ? 0 : Math.tan((Math.PI / 180) * (boundary ? 29.9 : 30));
    const after = edge === "crest" ? 0 : Math.tan((Math.PI / 180) * (boundary ? 30.1 : 30));
    const radius = 0.3;
    const support = (x: number) => {
        const left = before * x + radius * Math.hypot(1, before);
        const right = after * x + radius * Math.hypot(1, after);
        if (edge !== "crest") return Math.max(left, right);
        if (x <= -radius * Math.sin(Math.PI / 6)) return left;
        if (x >= 0) return right;
        return Math.sqrt(radius * radius - x * x);
    };
    const x = boundary ? -0.05 : -0.22;
    return {
        after,
        support,
        vertices: [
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
        ],
        indices: [0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5],
        position: [x, 0.5 + support(x), 0] as const,
        velocity: [3.1, 0, 0] as const,
        radius,
        center1: [0, -0.5, 0] as const,
        center2: [0, 0.5, 0] as const,
        rest: 1 + 0.01 / radius,
        slope: Math.fround(Math.PI / (boundary ? 6 : 4)),
        dt: Time.FIXED_DT,
        ticks: boundary ? 1 : 8,
    };
}

export async function walkTransition(input: ReturnType<typeof transition>, workerCount: number) {
    const app = await createApp({
        defaults: false,
        plugins: [CharacterPlugin],
        setup(world) {
            world.resource(PhysicsWorldDefinition).workerCount = workerCount;
        },
    });
    try {
        const { world } = app;
        const geometry = world.resource(PhysicsMeshes).add({
            name: "joined floors",
            vertices: new Float32Array(input.vertices),
            indices: new Uint32Array(input.indices),
        });
        const floor = world.create();
        world.add(floor, Transform);
        world.add(floor, Body);
        world.add(floor, Shape, { kind: ShapeKind.Mesh, geometry });

        const eid = world.create();
        world.add(eid, Transform, { translation: [...input.position] });
        world.add(eid, Body, { type: BodyType.Kinematic });
        world.add(eid, Shape, {
            kind: ShapeKind.Capsule,
            capsuleCenter1: [...input.center1, 0],
            capsuleCenter2: [...input.center2, 0],
            radius: input.radius,
        });
        world.add(eid, Character, { pogoRest: input.rest, maxSlope: input.slope });
        const position = world.storage(Transform).translation;
        const c = world.storage(Character);
        const frames = [];
        for (let tick = 0; tick < input.ticks; ++tick) {
            c.velocity.set(eid, ...input.velocity, 0);
            world.tick();
            frames.push({
                position: [position.x.get(eid), position.y.get(eid), position.z.get(eid)],
                velocity: [c.velocity.x.get(eid), c.velocity.y.get(eid), c.velocity.z.get(eid)],
                groundState: c.groundState.get(eid),
            });
        }
        return { artifact: artifact(world), frames };
    } finally {
        app.dispose();
    }
}
