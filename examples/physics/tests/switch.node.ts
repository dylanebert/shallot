import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import {
    Body,
    createApp,
    DistanceJoint,
    FilterJoint,
    GlobalTransform,
    hashPhysics,
    MotorJoint,
    MoverJoint,
    ParallelJoint,
    type Plugin,
    PogoJoint,
    PrismaticJoint,
    RevoluteJoint,
    Shape,
    SphericalJoint,
    Transform,
    WeldJoint,
    WheelJoint,
    type World,
} from "@dylanebert/shallot";
import { PhysicsEvents, PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { AppPlugin } from "../src/app";
import { BenchmarkVillageState } from "../src/benchmark-village";
import { BenchmarkSample } from "../src/benchmarks";
import { BodySampleState } from "../src/bodies";
import { CastState } from "../src/cast";
import { CharacterSample } from "../src/character";
import { CollisionState } from "../src/collision";
import { CollisionDebug } from "../src/collision-debug";
import { CollisionGeometry } from "../src/collision-geometry";
import { ContinuousState, ContinuousStepObserver } from "../src/continuous";
import { DeterminismState } from "../src/determinism";
import { DrivingState } from "../src/driving";
import { DynamicMoverState } from "../src/dynamic-mover-scene";
import { EventSample } from "../src/events";
import { GeometricMoverState } from "../src/geometric-mover";
import { Geometry } from "../src/geometry";
import { Grab, GrabPlugin, pick } from "../src/grab";
import { DoorState } from "../src/joints";
import { ManifoldSample } from "../src/manifold-state";
import { MeshSampleState } from "../src/mesh";
import { HeightFieldState } from "../src/mesh-height-field";
import { MeshCreationState, MeshInspectorState } from "../src/mesh-inspector";
import { ReflectionState } from "../src/mesh-reflection";
import { PrecessionState } from "../src/precession";
import { QuerySample } from "../src/queries";
import { RagdollState } from "../src/ragdoll";
import { RestitutionState } from "../src/restitution";
import { RigidBodyState } from "../src/rigid-body";
import { RobustnessState } from "../src/robustness";
import { sceneSwitcher } from "../src/sample";
import {
    categories,
    changeControl,
    controlValues,
    createScene,
    enabledControls,
    type Scene,
} from "../src/scenes";
import { SensorSample } from "../src/sensor";
import { ShapeControlsState, WindState } from "../src/shapes";
import { StackingImpulses } from "../src/stacking";
import { TreeBenchmarkState } from "../src/tree";
import { TreeSample } from "../src/trees";
import { VillageState } from "../src/village";
import { WorldSampleState } from "../src/world";
import { advanceIteration } from "./iteration";

setDefaultTimeout(TIMEOUT.node);

// The app without what draws it, so a scene's state is compared and no device is needed.
const drawing = [
    "Material(PhysicsShape)",
    "Text",
    "Lines",
    "Grab",
    "SampleViewer",
    "DiagnosticsOverlay",
];
const plugins: Plugin[] = [
    ...AppPlugin.dependencies!.filter((plugin) => !drawing.includes(plugin.name)),
    { name: "Held", systems: [GrabPlugin.systems![1]!], recovery: GrabPlugin.recovery },
];
const authored = [
    Body,
    Shape,
    Transform,
    DistanceJoint,
    FilterJoint,
    MotorJoint,
    MoverJoint,
    PogoJoint,
    ParallelJoint,
    PrismaticJoint,
    RevoluteJoint,
    SphericalJoint,
    WeldJoint,
    WheelJoint,
];

const states = new Map<string, { create(): unknown }>(
    Object.entries({
        BenchmarkVillageState,
        BenchmarkSample,
        BodySampleState,
        CastState,
        CharacterSample,
        CollisionDebug,
        CollisionGeometry,
        CollisionState,
        ContinuousState,
        ContinuousStepObserver,
        DeterminismState,
        DrivingState,
        DynamicMoverState,
        EventSample,
        GeometricMoverState,
        Geometry,
        Grab,
        DoorState,
        ManifoldSample,
        HeightFieldState,
        MeshInspectorState,
        MeshCreationState,
        ReflectionState,
        MeshSampleState,
        PrecessionState,
        QuerySample,
        RagdollState,
        RestitutionState,
        RigidBodyState,
        RobustnessState,
        SensorSample,
        WindState,
        ShapeControlsState,
        StackingImpulses,
        TreeBenchmarkState,
        TreeSample,
        VillageState,
        WorldSampleState,
    }),
);
// What outlives a switch on purpose: the page's picker, its drawing and its tree save slot.
const kept = [
    "FreeSmoothness",
    "GrabFeedback",
    "SavedTree",
    "SceneRestart",
    "ShapeMaterials",
    "Viewer",
];
test("every state a scene can leave behind is compared", () => {
    const src = new URL("../src/", import.meta.url);
    const declared = readdirSync(src)
        .filter((file) => file.endsWith(".ts"))
        .flatMap((file) => [
            ...readFileSync(new URL(file, src), "utf8").matchAll(
                /^(?:export )?const ([A-Z]\w+)(?:: [^=]+)? = \{\s*create\b/gm,
            ),
        ])
        .map(([, name]) => name!);
    expect(declared.sort()).toEqual([...states.keys(), ...kept].sort());
});

// What a state was timed at, which no two runs share.
const timed: Record<string, readonly string[]> = {
    MeshCreationState: ["time"],
    TreeBenchmarkState: ["buildTime", "rayTime", "overlapTime", "closestTime"],
};
// The field that says how much of a reused list is this step's.
const lengths: Record<string, string> = {
    points: "pointCount",
    records: "count",
    simplexes: "simplexCount",
    vertices: "count",
};
/** A copy of the plain data a state holds, without what a list holds past its count. */
function data(value: unknown): unknown {
    if (value instanceof Map) return [...value].map(data);
    if (value instanceof Set) return [...value];
    if (Array.isArray(value)) return value.map(data);
    if (typeof value === "function") return undefined;
    if (value === null || typeof value !== "object" || ArrayBuffer.isView(value)) return value;
    const fields = value as Record<string, unknown>;
    return Object.fromEntries(
        Object.entries(fields)
            .filter(([, held]) => held !== undefined)
            .map(([key, held]) => {
                const length = fields[lengths[key] ?? ""];
                return [
                    key,
                    data(
                        Array.isArray(held) && length !== undefined
                            ? held.slice(0, length as number)
                            : held,
                    ),
                ];
            }),
    );
}

/** The simulation at each step, and at the first and last also every state, which costs more. */
function observed(world: World, step: number, last: number) {
    const hash = hashPhysics(world);
    if (step % last) return { hash };
    return {
        hash,
        entities: world.entities().length,
        states: [...states].map(([name, state]) => {
            const held = data(world.resource(state)) as Record<string, unknown>;
            for (const key of timed[name] ?? []) delete held[key];
            return [name, held];
        }),
        events: Object.values(world.resource(PhysicsEvents)).map((channel) =>
            data(channel.records.slice(0, channel.count)),
        ),
        definition: data(world.resource(PhysicsWorldDefinition)),
    };
}
const fields = (world: World) =>
    authored.map((component) =>
        [...world.query([component])]
            .sort((a, b) => a - b)
            .map((eid) => [eid, world.get(eid, component)]),
    );

function random(seed: number) {
    let state = seed;
    return () => {
        state = (Math.imul(state, 1664525) + 1013904223) | 0;
        return (state >>> 8) / 2 ** 24;
    };
}

const maximumMemory = 4 * 1024 ** 3;
let app: Awaited<ReturnType<typeof createApp>>;
let select: ReturnType<typeof sceneSwitcher>;
beforeAll(async () => {
    app = await createApp({
        defaults: false,
        plugins,
        setup(world) {
            Object.assign(world.resource(PhysicsWorldDefinition), {
                workerCount: 1,
                maximumMemory,
            });
        },
    });
    select = sceneSwitcher(app.world);
});
afterAll(() => app?.dispose());

/** Plays a scene as a person might: its controls, its keys and a grab, between ticks. */
function play(scene: Scene, bodies: number[], next: () => number): void {
    const { world } = app;
    const values = controlValues(scene);
    for (let turn = 0; turn < 2; turn++) {
        for (const [name, control] of Object.entries(enabledControls(scene, values, world))) {
            if (control.read || next() < 0.3) continue;
            const [low, high] = control.bounds?.(values, world) ?? [control.min, control.max];
            const value = control.options
                ? control.options[Math.floor(next() * control.options.length)]!.value
                : low === undefined || high === undefined
                  ? Number(next() < 0.7)
                  : low +
                    Math.round((next() * (high - low)) / (control.step ?? 1)) * (control.step ?? 1);
            changeControl(world, scene, bodies, values, name, value);
        }
        for (const state of states.values()) {
            const { keys } = world.resource(state) as { keys?: Record<string, number> };
            for (const key in keys) keys[key] = Number(next() < 0.5);
        }
        const body = bodies[Math.floor(next() * bodies.length)];
        if (body && world.has(body, GlobalTransform) && !world.resource(Grab).mouse) {
            const [x, y, z] = world.get(body, GlobalTransform)!.translation;
            const grab = world.resource(Grab);
            grab.origin = { x, y, z: z + 10 };
            grab.translation = { x: 0, y: 0, z: -20 };
            grab.held = true;
            pick(world);
        }
        for (let tick = 0; tick < 3; tick++) world.tick();
    }
}

// A benchmark's step costs up to 50 ms.
const iterations = (scene: Scene) => (categories[0]!.scenes.some(({ id }) => id === scene) ? 1 : 5);
const order = categories.flatMap(({ scenes }) => scenes).filter(({ id }) => id !== "largeWorld");
const next = random(5);
for (let i = order.length - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    [order[i], order[j]] = [order[j]!, order[i]!];
}
for (const { id, name } of order)
    test(`${name} equals a fresh build after another scene, and after itself was played, and replays from a snapshot`, async () => {
        const fresh = await createApp({
            defaults: false,
            plugins,
            setup: (world) => void createScene(world, id),
        });
        const last = iterations(id);
        const built = fields(fresh.world);
        const steps: ReturnType<typeof observed>[] = [];
        try {
            for (let i = 0; i <= last; i++) {
                if (i) advanceIteration(fresh.world, id);
                steps.push(observed(fresh.world, i, last));
            }
        } finally {
            fresh.dispose();
        }
        for (const before of ["another scene", "itself"]) {
            const bodies = select(id);
            expect(fields(app.world), `after ${before}, construction`).toEqual(built);
            for (const [step, expected] of steps.entries()) {
                if (step) advanceIteration(app.world, id);
                expect(observed(app.world, step, last), `after ${before}, step ${step}`).toEqual(
                    expected,
                );
            }
            play(id, bodies, next);
        }
        const image = app.world.snapshot();
        const replays = [0, 1].map((replay) => {
            if (replay) app.world.restore(image);
            advanceIteration(app.world, id);
            return observed(app.world, 0, last);
        });
        expect(replays[1], "a restored step").toEqual(replays[0]);
    });
