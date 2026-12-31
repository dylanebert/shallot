import { afterAll, afterEach, beforeAll, beforeEach, expect, mock, spyOn, test } from "bun:test";
import * as core from "../../core/physics";
import { GlobalTransform, Transform } from "../../core/transform";
import { type App, type Component, createApp, type World } from "../../engine";
import {
    hashPhysics,
    isAwake,
    overlapAABB,
    PhysicsEvents,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    setAwake,
    setBodyType,
    setTransform,
} from ".";
import { BodyField, bodyField } from "./kernel/bodyrecords";
import * as columns from "./kernel/columns";
import { readJointFlag, readJointFloat } from "./kernel/jointcolumns";
import { JointField, jointDrawScale, jointField } from "./kernel/jointrecords";
import { kernel } from "./kernel/kernel";
import { ShapeField, ShapeFlags, shapeField, shapeFlag, shapeScalar } from "./kernel/shaperecords";
import { physicsBodyIndex, physicsState } from "./runtime";
import {
    computeShapeAABB,
    getShapeFilter,
    getShapeGeometryScale,
    getShapeMaterials,
    getShapeType,
    isSensorShape,
} from "./shapes/shape";
import { JointType } from "./solver/joint";
import { jointIds } from "./solver/joint.fixture";
import { BodyProperty, bodyGetProperty, bodyGetType, getMassData } from "./world/body";
import { worldCounters } from "./world/world";

const { Body, BodyType, Shape, ShapeKind, Sleeping } = core;
const SEEDS = 100;
const REPLAYS = 30;
/** Split so that each test keeps the cheap tier's local time. */
const PARTS = 10;
const seeds = (part: number, count: number) =>
    Array.from({ length: count / PARTS }, (_, i) => (part * count) / PARTS + i + 1);
const parts = Array.from({ length: PARTS }, (_, part) => part);
const STEPS = 60;

type Value = number | readonly number[];
type Values = Record<string, Value>;

const JOINTS = {
    Distance: [core.DistanceJoint, "DJ"],
    Filter: [core.FilterJoint, "-"],
    Motor: [core.MotorJoint, "MJ"],
    Parallel: [core.ParallelJoint, "PLJ"],
    Prismatic: [core.PrismaticJoint, "PJ"],
    Revolute: [core.RevoluteJoint, "RJ"],
    Spherical: [core.SphericalJoint, "SJ"],
    Weld: [core.WeldJoint, "WJ"],
    Wheel: [core.WheelJoint, "WHJ"],
    Mover: [core.MoverJoint, "MVJ"],
    Pogo: [core.PogoJoint, "PGJ"],
} as const;
type Kind = keyof typeof JOINTS;
const KINDS = Object.keys(JOINTS) as Kind[];
const COMPONENTS: Component[] = [Body, Shape, ...KINDS.map((kind) => JOINTS[kind][0] as Component)];

const HALF = Math.SQRT1_2;
const TURNS = [
    [0, 0, 0, 1],
    [0, HALF, 0, HALF],
    [HALF, 0, 0, -HALF],
] as const;
const VECTORS = [
    [0, 0, 0],
    [1, 2, 3],
    [-0.5, 0.25, 0],
] as const;
const FLAG = [0, 1];
const WORD = [0xffffffff, 1, 0x80000001];
const SCALAR = [0, 0.5, 2, 7];

/** Values a field takes at spawn and by a later edit alike, so either path ends in one solver state. */
const DOMAIN: Record<string, readonly Value[]> = {
    type: [BodyType.Static, BodyType.Kinematic, BodyType.Dynamic],
    motionLocks: [0, 5, 63],
    localAnchorA: VECTORS,
    localAnchorB: VECTORS,
    localRotationA: TURNS,
    localRotationB: TURNS,
    targetRotation: TURNS,
    linearVelocity: VECTORS,
    angularVelocity: VECTORS,
    motorVelocity: VECTORS,
    tangentVelocity: VECTORS,
    normal: [
        [0, 1, 0],
        [1, 0, 0],
    ],
    length: [0.5, 1, 4],
    minLength: [0, 0.5],
    maxLength: [1, 2],
    coneAngle: [0, 0.5, 1.5],
    targetAngle: [-3, 0, 1],
    radius: [0.25, 0.5, 1],
    sphereCenter: VECTORS,
    capsuleCenter1: [
        [0, -0.5, 0],
        [0.25, -1, 0],
    ],
    capsuleCenter2: [
        [0, 0.5, 0],
        [0.25, 1, 0.5],
    ],
    scale: [
        [1, 1, 1],
        [2, 0.5, 1],
        [-1, 1, 1],
    ],
    hullPosition: VECTORS,
    hullRotation: TURNS,
    density: [0, 500, 1000],
    customColor: [0, 0xff8000, 0xffffffff],
    filterCategoryLow: WORD,
    filterCategoryHigh: WORD,
    filterMaskLow: WORD,
    filterMaskHigh: WORD,
    userMaterialIdLow: WORD,
    userMaterialIdHigh: WORD,
    filterGroupIndex: [0, -2, 3],
    kind: Object.values(ShapeKind),
};
/** Fields whose later edit is refused, unsaid or read only at spawn. */
const SPAWN_ONLY = new Set([
    ...["Body.linearVelocity", "Body.angularVelocity", "Body.isAwake"],
    ...["PogoJoint.impulse", "PogoJoint.velocity"],
]);
/** Always left at the default: mass then follows from the shapes alone. */
const FIXED = new Set(["Shape.updateBodyMass"]);
const LIMITS = /^(lower|upper|min|max)(?:.*(?:Limit|Angle|Translation|Length)|SpringForce)$/;

const nameOf = (component: Component) =>
    component === Body
        ? "Body"
        : component === Shape
          ? "Shape"
          : `${KINDS.find((kind) => JOINTS[kind][0] === component)}Joint`;

function domainOf(field: string): readonly Value[] {
    if (DOMAIN[field]) return DOMAIN[field];
    if (/^(enable|is|allow|invoke|collide)/.test(field)) return FLAG;
    const limit = LIMITS.exec(field);
    if (limit) return limit[1] === "lower" || limit[1] === "min" ? [-1, -0.5, 0] : [0, 1, 2];
    return SCALAR;
}

/** Edits a solver setter refuses, as [component, field, value, the field its warning names]. */
const REFUSED: [Component, string, Value, string][] = [
    [Body, "type", 7, "type"],
    [Body, "linearDamping", -1, "linearDamping"],
    [Body, "angularDamping", Number.NaN, "angularDamping"],
    [Body, "gravityScale", Number.POSITIVE_INFINITY, "gravityScale"],
    [Body, "safetyFactor", -1, "safetyFactor"],
    [Body, "motionLocks", 64, "motionLocks"],
    ...KINDS.flatMap((kind): [Component, string, Value, string][] => {
        const joint = JOINTS[kind][0] as Component;
        return [
            [joint, "forceThreshold", -1, "forceThreshold"],
            [joint, "torqueThreshold", Number.NaN, "torqueThreshold"],
            [joint, "torqueThreshold", Number.POSITIVE_INFINITY, "torqueThreshold"],
            [joint, "constraintHertz", -1, "constraint tuning"],
            [joint, "constraintDampingRatio", Number.NaN, "constraint tuning"],
            [joint, "localAnchorA", [Number.NaN, 0, 0], "localFrameA"],
            [joint, "localRotationB", [0, 0, 0, 2], "localFrameB"],
        ];
    }),
    [core.MoverJoint, "maxForce", -1, "maxForce"],
    [core.MoverJoint, "linearVelocity", [0, Number.NaN, 0], "linearVelocity"],
    [core.PogoJoint, "normal", [0, 2, 0], "normal"],
    ...["restLength", "hertz", "dampingRatio", "maxTensionForce", "maxCompressionForce"].map(
        (field): [Component, string, Value, string] => [core.PogoJoint, field, -1, field],
    ),
    [
        core.DistanceJoint,
        "lowerSpringForce",
        Number.POSITIVE_INFINITY,
        "lowerSpringForce/upperSpringForce",
    ],
    [
        core.DistanceJoint,
        "upperSpringForce",
        Number.NEGATIVE_INFINITY,
        "lowerSpringForce/upperSpringForce",
    ],
    ...["hertz", "dampingRatio", "maxTorque"].map((field): [Component, string, Value, string] => [
        core.ParallelJoint,
        field,
        -1,
        field,
    ]),
    ...["hertz", "dampingRatio", "maxMotorForce"].map(
        (field): [Component, string, Value, string] => [core.PrismaticJoint, field, -1, field],
    ),
    [core.PrismaticJoint, "targetTranslation", Number.NaN, "targetTranslation"],
    [core.PrismaticJoint, "motorSpeed", Number.NaN, "motorSpeed"],
    [core.PrismaticJoint, "lowerTranslation", Number.NaN, "lowerTranslation/upperTranslation"],
    [core.PrismaticJoint, "upperTranslation", Number.NaN, "lowerTranslation/upperTranslation"],
    ...["hertz", "dampingRatio", "maxMotorTorque"].flatMap(
        (field): [Component, string, Value, string][] => [
            [core.RevoluteJoint, field, -1, field],
            [core.SphericalJoint, field, -1, field],
        ],
    ),
    [core.RevoluteJoint, "motorSpeed", Number.NaN, "motorSpeed"],
    [core.RevoluteJoint, "targetAngle", 3.5, "targetAngle"],
    [core.RevoluteJoint, "targetAngle", -3.5, "targetAngle"],
    [core.RevoluteJoint, "lowerAngle", Number.NaN, "lowerAngle/upperAngle"],
    [core.RevoluteJoint, "upperAngle", Number.NaN, "lowerAngle/upperAngle"],
    [core.SphericalJoint, "coneAngle", 1.6, "coneAngle"],
    [core.SphericalJoint, "coneAngle", -0.1, "coneAngle"],
    [core.SphericalJoint, "targetRotation", [0, 0, 0, 2], "targetRotation"],
    [core.SphericalJoint, "motorVelocity", [0, 0, Number.NaN], "motorVelocity"],
    [core.SphericalJoint, "lowerTwistAngle", Number.NaN, "lowerTwistAngle/upperTwistAngle"],
    [core.SphericalJoint, "upperTwistAngle", Number.NaN, "lowerTwistAngle/upperTwistAngle"],
    ...["linearHertz", "angularHertz", "linearDampingRatio", "angularDampingRatio"].map(
        (field): [Component, string, Value, string] => [core.WeldJoint, field, -1, field],
    ),
    [core.WheelJoint, "lowerSuspensionLimit", 1e3, "lowerSuspensionLimit/upperSuspensionLimit"],
    [core.WheelJoint, "upperSteeringLimit", -1e3, "lowerSteeringLimit/upperSteeringLimit"],
];

type Column = { set(eid: number, ...values: number[]): void; get(eid: number): number };
const column = (world: World, component: Component, field: string) =>
    (world.storage(component) as unknown as Record<string, Column>)[field];
const write = (world: World, component: Component, field: string, eid: number, value: Value) =>
    column(world, component, field).set(eid, ...(typeof value === "number" ? [value] : value));

const valuesOf = (world: World, component: Component, eid: number) =>
    world.get(eid, component) as unknown as Values;

/** The definition columns of each joint kind, by name: everything a step does not derive or accumulate. */
const JOINT_COLUMNS = Object.fromEntries(
    KINDS.map((kind) => {
        const prefix = `${JOINTS[kind][1]}_`;
        const derived =
            /IMPULSE|FRAME_|DELTA|_MASS$|SOFTNESS|LINEAR_SPRING$|ANGULAR_SPRING$|AXIS|JACOBIAN|FIXED|ANCHOR|STRIDE|ENABLE/;
        return [
            kind,
            Object.entries(columns).filter(
                ([name]) => name.startsWith(prefix) && !derived.test(name),
            ) as [string, number][],
        ];
    }),
) as Record<Kind, [string, number][]>;
const JOINT_FLAGS = Object.fromEntries(
    KINDS.map((kind) => [
        kind,
        Object.entries(columns).filter(([name]) =>
            name.startsWith(`${JOINTS[kind][1]}_ENABLE_`),
        ) as [string, number][],
    ]),
) as Record<Kind, [string, number][]>;

const identity = { p: { x: 0, y: 0, z: 0 }, q: { v: { x: 0, y: 0, z: 0 }, s: 1 } };
const rounded = (value: number) => Number(value.toPrecision(5));

/** What the solver holds of each authored entity, naming bodies by entity. */
function solver(world: World, entities: readonly number[]) {
    const state = physicsState(world)!;
    const bodies = new Map<number, number>();
    const held: Record<string, unknown> = {};
    for (const eid of entities) {
        const body = physicsBodyIndex(world, eid);
        if (body < 0) continue;
        bodies.set(body, eid);
        const mass = getMassData(state, body);
        held[`body ${eid}`] = {
            type: bodyGetType(state, body),
            mass: rounded(mass.mass),
            ...Object.fromEntries(
                Object.entries(BodyProperty)
                    .filter(([name]) => name !== "isAwake")
                    .map(([name, property]) => [name, bodyGetProperty(state, body, property)]),
            ),
        };
    }
    for (const [body, bodyEid] of bodies)
        for (
            let id = bodyField(state, body, BodyField.headShapeId);
            id !== -1;
            id = shapeField(state, id, ShapeField.nextShapeId)
        ) {
            const eid = world.resolve(state.shapeEntities.shapes[id] as never);
            const type = getShapeType(state, id);
            const bounds = computeShapeAABB(state, id, identity);
            held[`shape ${eid}`] = {
                body: bodyEid,
                type,
                sensor: isSensorShape(state, id),
                density: shapeScalar(state, id, ShapeField.density),
                explosionScale: shapeScalar(state, id, ShapeField.explosionScale),
                flags: Object.entries(ShapeFlags)
                    .filter(([name, flag]) => name !== "enlargedAABB" && shapeFlag(state, id, flag))
                    .map(([name]) => name),
                filter: getShapeFilter(state, id),
                materials: getShapeMaterials(state, id),
                bounds: [bounds.lowerBound, bounds.upperBound],
                scale: type === ShapeKind.Mesh ? getShapeGeometryScale(state, id) : undefined,
            };
        }
    for (const id of jointIds(state)) {
        const eid = world.resolve(state.jointUserData[id] as never);
        const kind = KINDS.find(
            (name) => JointType[name] === jointField(state, id, JointField.type),
        )!;
        held[`${kind} ${eid}`] = {
            a: bodies.get(jointField(state, id, JointField.bodyIdA)),
            b: bodies.get(jointField(state, id, JointField.bodyIdB)),
            collideConnected: jointField(state, id, JointField.collideConnected),
            drawScale: jointDrawScale(state, id),
            frames: Array.from({ length: 14 }, (_, i) =>
                readJointFloat(state, id, columns.J_LOCAL_FRAME_A + i),
            ),
            tuning: [
                columns.J_CONSTRAINT_HERTZ,
                columns.J_CONSTRAINT_DAMPING,
                columns.J_FORCE_THRESHOLD,
                columns.J_TORQUE_THRESHOLD,
            ].map((offset) => readJointFloat(state, id, offset)),
            fields: Object.fromEntries(
                JOINT_COLUMNS[kind].map(([name, offset]) => [
                    name,
                    readJointFloat(state, id, offset),
                ]),
            ),
            enabled: JOINT_FLAGS[kind]
                .filter(([, mask]) =>
                    readJointFlag(
                        state,
                        id,
                        (columns as unknown as Record<string, number>)[`${JOINTS[kind][1]}_ENABLE`],
                        mask,
                    ),
                )
                .map(([name]) => name),
        };
    }
    const { bodyCount, shapeCount, jointCount } = worldCounters(state);
    return { held, counts: { bodyCount, shapeCount, jointCount } };
}

function registerGeometry(world: World) {
    const quad = {
        name: "quad",
        vertices: new Float32Array([0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0.5, 1]),
        indices: new Uint32Array([0, 2, 1, 1, 2, 3]),
        materialIndices: new Uint8Array([0, 1]),
    };
    const material = (friction: number) => ({
        friction,
        restitution: 0,
        rollingResistance: 0,
        tangentVelocity: [0, 0, 0] as [number, number, number],
        userMaterialId: 5n,
        customColor: 0,
    });
    const field = (height: number) => ({
        name: "field",
        heights: new Float32Array([0, height, height, 0]),
        scale: [1, 1, 1] as [number, number, number],
        countX: 2,
        countZ: 2,
        globalMinimumHeight: 0,
        globalMaximumHeight: 2,
    });
    const ball = (radius: number) => ({
        name: "ball",
        spheres: [{ center: [0, 1, 0] as [number, number, number], radius }],
    });
    world.resource(core.Hulls).add({
        name: "wedge",
        points: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]),
    });
    for (const size of [1, 2]) {
        world.resource(core.PhysicsMeshes).add({
            ...quad,
            vertices: quad.vertices.map((lane) => lane * size),
        });
        world.resource(core.HeightFields).add(field(size));
        world.resource(core.Compounds).add(ball(size));
        world.resource(core.ShapeMaterials).add({
            name: "pair",
            materials: [material(0.1 * size), material(0.2 * size)],
        });
    }
}

type Draw = (n: number) => number;
function random(seed: number): Draw {
    let state = seed;
    // mulberry32
    return (n) => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), state | 1);
        t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) % n;
    };
}
const pick = <T>(draw: Draw, list: readonly T[]): T => list[draw(list.length)]!;

/** Weighted so that eids are reused and references outlive what they name. */
const ORDER = [
    ...["create", "create", "body", "body", "body", "shape", "shape", "shape", "joint", "joint"],
    ...["edit", "edit", "edit", "edit", "edit", "edit", "edit", "edit", "retarget", "retarget"],
    ...["remove", "readd", "destroy", "recycle", "move", "scale", "place", "type", "sleep"],
    ...["sleep", "sleep", "geometry", "frame", "tick", "tick", "tick", "tick"],
];

/** Changes one World at random. Two authors with one draw over equal Worlds change them alike. */
function author(world: World, draw: Draw, spacing = 100) {
    // Box3D holds height fields and compounds on static bodies alone, so a World has those or moving bodies.
    const still = draw(2) === 0;
    const domain = (field: string) =>
        field === "type" && still
            ? [BodyType.Static]
            : field === "kind" && !still
              ? [ShapeKind.Sphere, ShapeKind.Capsule, ShapeKind.Hull, ShapeKind.Mesh]
              : domainOf(field);
    const live = () => [...world.entities()].sort((a, b) => a - b);
    const holding = (component: Component) => live().filter((eid) => world.has(eid, component));
    const values = (component: Component) => {
        const out: Values = {};
        for (const field of Object.keys(component)) {
            if (field === "a" || field === "b" || field === "body") continue;
            if (field === "geometry" || field === "materialSet") continue;
            if (FIXED.has(`${nameOf(component)}.${field}`)) continue;
            if (field !== "type" && draw(4)) continue;
            out[field] = pick(draw, domain(field));
        }
        return out;
    };
    /** Bodies a shape elsewhere may attach to: one whose own placement is not inherited. */
    const hosts = (except: number) =>
        live().filter(
            (eid) =>
                eid !== except &&
                (!world.has(eid, Shape) || column(world, Shape, "body").get(eid) === 0),
        );
    const hosted = (eid: number) =>
        holding(Shape).some((shape) => column(world, Shape, "body").get(shape) === eid);
    const host = (eid: number) =>
        draw(3) === 0 || hosted(eid) ? 0 : (pick(draw, hosts(eid)) ?? 0);
    const geometry = (kind: number) => {
        const meshed = kind === ShapeKind.Mesh || kind === ShapeKind.HeightField;
        return {
            geometry: kind === ShapeKind.Sphere || kind === ShapeKind.Capsule ? 0 : draw(2),
            materialSet: meshed ? draw(3) - 1 : -1,
        };
    };
    const addShape = (eid: number) => {
        const sparse = values(Shape);
        const kind = (sparse.kind as number) ?? ShapeKind.Hull;
        world.add(eid, Shape, { ...sparse, body: host(eid), ...geometry(kind) } as never);
    };
    const addJoint = (eid: number, kind: Kind) => {
        const all = live();
        const component = JOINTS[kind][0] as Component;
        world.add(eid, component, {
            ...values(component),
            a: pick(draw, all),
            b: pick(draw, all),
        } as never);
    };
    const add = (eid: number, component: Component) => {
        if (component === Body) world.add(eid, Body, values(Body) as never);
        else if (component === Shape) addShape(eid);
        else addJoint(eid, KINDS.find((kind) => JOINTS[kind][0] === component)!);
    };
    const create = () => {
        const eid = world.create();
        world.add(eid, Transform, { translation: [eid * spacing, 0, 0] });
        return eid;
    };
    const held = (eid: number) => COMPONENTS.filter((component) => world.has(eid, component));

    return (op: string): string => {
        if (op === "frame") world.step(0);
        else if (op === "tick") world.tick();
        if (op === "frame" || op === "tick") return op;
        const eid = pick(draw, live());
        if (op === "create" || eid === undefined) return `create ${create()}`;
        const log = `${op} ${eid}`;
        if (op === "body") {
            if (!world.has(eid, Body)) add(eid, Body);
        } else if (op === "shape") {
            if (!world.has(eid, Shape)) add(eid, Shape);
        } else if (op === "joint") {
            const kind = pick(draw, KINDS);
            if (!world.has(eid, JOINTS[kind][0] as Component)) addJoint(eid, kind);
            return `${log} ${kind}`;
        } else if (op === "edit") {
            const component = pick(draw, held(eid));
            if (!component) return log;
            const name = nameOf(component);
            const field = pick(draw, Object.keys(component));
            if (SPAWN_ONLY.has(`${name}.${field}`) || FIXED.has(`${name}.${field}`)) return log;
            if (["a", "b", "body", "geometry", "materialSet", "kind"].includes(field)) return log;
            write(world, component, field, eid, pick(draw, domain(field)));
            return `${log} ${name}.${field}`;
        } else if (op === "geometry") {
            const shape = pick(draw, holding(Shape));
            if (!shape) return log;
            const kind = draw(2)
                ? column(world, Shape, "kind").get(shape)
                : (pick(draw, domain("kind")) as number);
            write(world, Shape, "kind", shape, kind);
            for (const [field, value] of Object.entries(geometry(kind)))
                write(world, Shape, field, shape, value);
            return `geometry ${shape} ${kind}`;
        } else if (op === "retarget") {
            const component = pick(
                draw,
                COMPONENTS.slice(1).filter((candidate) => holding(candidate).length > 0),
            );
            if (!component) return log;
            const target = pick(draw, holding(component));
            const field = component === Shape ? "body" : pick(draw, ["a", "b"]);
            const next = component === Shape ? host(target) : eid;
            write(world, component, field, target, next);
            return `retarget ${target} ${nameOf(component)}.${field} to ${next}`;
        } else if (op === "remove" || op === "readd") {
            const component = pick(draw, held(eid));
            if (!component) return log;
            world.remove(eid, component);
            if (op === "readd") add(eid, component);
            return `${log} ${nameOf(component)}`;
        } else if (op === "destroy") world.destroy(eid);
        else if (op === "recycle") {
            const kinds = held(eid);
            world.destroy(eid);
            const next = create();
            for (const component of kinds) if (draw(2)) add(next, component);
        } else if (op === "move") {
            write(world, Transform, "translation", eid, [eid * spacing, draw(4), draw(4)]);
            write(world, Transform, "rotation", eid, pick(draw, TURNS));
        } else if (op === "scale") {
            const by = pick(draw, [1, 2, 2, -1, 0.5]);
            const uneven = draw(4) === 0 ? 3 : 1;
            write(world, Transform, "scale", eid, [by, by * uneven, Math.abs(by)]);
        } else if (op === "place")
            setTransform(world, eid, [eid * spacing, 1 + draw(4), 0], pick(draw, TURNS));
        else if (op === "type") setBodyType(world, eid, pick(draw, domain("type")) as number);
        else if (op === "sleep") {
            const bodies = holding(Body);
            if (bodies.length) setAwake(world, pick(draw, bodies), draw(4) === 0);
        }
        return log;
    };
}

let app: App;
let twin: App;
/** The World before any entity, so that a seed alone names its eids. */
let empty: ReturnType<World["snapshot"]>;
let warnings: string[] = [];
/** Refusals warn at every step of an order, so the orders read them rather than declare each. */
beforeEach(() => {
    spyOn(console, "warn").mockImplementation((message) => {
        warnings.push(String(message));
    });
});
afterEach(() => {
    mock.restore();
});
beforeAll(async () => {
    const plugins = [StandardPhysicsPlugin];
    app = await createApp({ defaults: false, plugins });
    twin = await createApp({ defaults: false, plugins });
    for (const { world } of [app, twin]) {
        world.resource(PhysicsWorldDefinition).enableAutomaticStep = false;
        registerGeometry(world);
    }
    empty = app.world.snapshot();
});
afterAll(async () => {
    await app.dispose();
    await twin.dispose();
});

function clear(world: World) {
    for (const eid of [...world.entities()]) world.destroy(eid);
    world.tick();
}

/** The twin's solver after spawning, from nothing, what `world` now authors, under `world`'s eids. */
function fresh(world: World, entities: readonly number[]) {
    const other = twin.world;
    clear(other);
    const eids = new Map(entities.map((eid) => [eid, other.create()]));
    for (const eid of entities)
        for (const component of [Transform, ...COMPONENTS]) {
            if (!world.has(eid, component)) continue;
            const values = valuesOf(world, component, eid);
            let dangling = false;
            for (const field of ["a", "b", "body"]) {
                if (!(field in values)) continue;
                const raw = world.fieldStorage(component, field).column[eid];
                if (field === "body" && raw !== 0 && values[field] === 0) dangling = true;
                values[field] = eids.get(values[field] as number) ?? 0;
            }
            if (!dangling) other.add(eids.get(eid)!, component as never, values as never);
        }
    other.tick();
    const names = new Map([...eids].map(([eid, copy]) => [copy, eid]));
    const { held, counts } = solver(other, [...eids.values()]);
    const renamed = Object.fromEntries(
        Object.entries(held).map(([key, record]) => {
            const [what, eid] = key.split(" ");
            const named = { ...(record as Record<string, unknown>) };
            for (const field of ["a", "b", "body"])
                if (field in named) named[field] = names.get(named[field] as number);
            return [`${what} ${names.get(Number(eid))}`, named];
        }),
    );
    return { held: renamed, counts };
}

/** Restores `empty` with freed eids for the next entities to take, which straddle words and columns. */
function restart(world: World, draw: Draw) {
    world.restore(empty);
    const freed = Array.from({ length: pick(draw, [0, 0, 40, 300]) }, () => world.create());
    while (freed.length) world.destroy(freed.splice(draw(freed.length), 1)[0]!);
}

/** What each entity publishes: a shape attached elsewhere is placed and asleep exactly as its body. */
function published(world: World, eid: number) {
    return { global: world.get(eid, GlobalTransform), sleeping: world.has(eid, Sleeping) };
}

function sorted(record: Record<string, unknown>) {
    return Object.fromEntries(Object.entries(record).sort(([a], [b]) => (a < b ? -1 : 1)));
}

/** How often the orders reached what they are for. */
const ran = new Map<string, number>();
const count = (what: string, by = 1) => ran.set(what, (ran.get(what) ?? 0) + by);

test.each(parts)(
    "any order of authoring leaves the solver as if spawned from the final values, and restores (%i)",
    (part) => {
        for (const seed of seeds(part, SEEDS)) {
            const world = app.world;
            const draw = random(seed);
            restart(world, draw);
            const apply = author(world, draw);
            const log = [
                "create",
                "create",
                "create",
                "body",
                "body",
                "body",
                "shape",
                "joint",
            ].map(apply);
            const check = (what: string, got: unknown, want: unknown) => {
                if (Bun.deepEquals(got, want)) return;
                console.log(`seed: ${seed} ${what} after ${log.join(", ")}`);
                expect(got).toEqual(want);
            };
            const settle = () => {
                const entities = [...world.entities()].sort((a, b) => a - b);
                const got = solver(world, entities);
                const want = fresh(world, entities);
                check("the solver holds what was authored", sorted(got.held), sorted(want.held));
                check("and nothing else", got.counts, want.counts);
                const overlaps: string[] = [];
                const far = 1e6;
                overlapAABB(
                    world,
                    {
                        lowerBound: { x: -far, y: -far, z: -far },
                        upperBound: { x: far, y: far, z: far },
                    },
                    (shape, body) => overlaps.push(`shape ${shape} on ${body}`) > 0,
                );
                const attached = Object.entries(got.held)
                    .filter(([key]) => key.startsWith("shape"))
                    .map(([key, record]) => [key, (record as { body: number }).body] as const)
                    .filter(([, body]) => world.storage(Body).isEnabled.get(body) !== 0)
                    .map(([key, body]) => `${key} on ${body}`);
                check(
                    "queries name each shape of an enabled body",
                    overlaps.sort(),
                    attached.sort(),
                );
                for (const key of Object.keys(got.held)) count(key.split(" ")[0]!);
                for (const shape of Object.values(got.held) as { sensor?: boolean; type: number }[])
                    if (shape.sensor !== undefined) count(`shape kind ${shape.type}`);
                for (const eid of entities) {
                    const shape = got.held[`shape ${eid}`] as { body: number } | undefined;
                    if (shape && shape.body !== eid) {
                        count(world.has(eid, Body) ? "attached body" : "attached shape");
                        if (world.has(shape.body, Sleeping)) count("attached to a sleeping body");
                        check(
                            `shape ${eid} publishes its body ${shape.body}`,
                            published(world, eid),
                            published(world, shape.body),
                        );
                        continue;
                    }
                    const { translation, rotation, scale } = world.get(eid, Transform)!;
                    const { global, sleeping } = published(world, eid);
                    check(
                        `${eid} is placed as authored`,
                        [global!.translation, global!.rotation, global!.scale],
                        [translation, rotation, scale],
                    );
                    const body = world.get(eid, Body);
                    const asleep =
                        isAwake(world, eid) === false &&
                        body?.type !== BodyType.Static &&
                        body?.isEnabled !== 0;
                    if (asleep) count("sleeping body");
                    check(`${eid} holds Sleeping while its body sleeps`, sleeping, asleep);
                }
            };

            type Image = {
                snapshot: ReturnType<World["snapshot"]>;
                hash: bigint;
                held: ReturnType<typeof solver>;
                asleep: number[];
            };
            const images: Image[] = [];
            const members = (component: Component) =>
                [...world.query([component])].sort((a, b) => a - b);
            const asleep = () => members(Sleeping);
            for (let step = 0; step < STEPS; step++) {
                const roll = draw(24);
                if (roll === 0) {
                    log.push("snapshot");
                    images.push({
                        snapshot: world.snapshot(),
                        hash: hashPhysics(world),
                        held: solver(world, world.entities()),
                        asleep: asleep(),
                    });
                    continue;
                }
                const image = images.length ? pick(draw, images) : undefined;
                if (roll === 1 && image) {
                    log.push(`restore ${images.indexOf(image)}`);
                    count("restore");
                    world.restore(image.snapshot);
                    check("a restore returns the solver", hashPhysics(world), image.hash);
                    check(
                        "a restore returns each definition",
                        solver(world, world.entities()),
                        image.held,
                    );
                    check("a restore returns Sleeping", asleep(), image.asleep);
                    continue;
                }
                if (roll < 5) {
                    const refusals = REFUSED.filter(([component]) => members(component).length);
                    if (!refusals.length) continue;
                    const [component, field, value, named] = pick(draw, refusals);
                    const eid = pick(draw, members(component));
                    world.tick();
                    const entities = [...world.entities()];
                    const before = solver(world, entities);
                    const key = `${nameOf(component).replace("Joint", "").toLowerCase()} ${eid}`;
                    const live = Object.keys(before.held).some(
                        (name) => name.toLowerCase() === key,
                    );
                    const good = valuesOf(world, component, eid)[field];
                    warnings = [];
                    write(world, component, field, eid, value);
                    world.tick();
                    log.push(`refuse ${eid} ${nameOf(component)}.${field}`);
                    check("a refused edit changes nothing", solver(world, entities), before);
                    if (live) {
                        count("refused edit");
                        const said = warnings.filter((message) =>
                            message.includes(` ${eid} ignored invalid ${named};`),
                        ).length;
                        // A joint's correction clears its latch; a body field warns once in its body's life.
                        if (component !== Body) check("a refused edit is named once", said, 1);
                        else check("a refused edit repeats no warning", said <= 1, true);
                    }
                    write(world, component, field, eid, good);
                    world.tick();
                    check("its correction restores nothing else", solver(world, entities), before);
                    continue;
                }
                const op = pick(draw, ORDER);
                log.push(apply(op));
                if (op === "tick") settle();
            }
            world.tick();
            settle();
        }
    },
);

test.each(parts)(
    "a restored World replays the same changes to the same solver, placement and events (%i)",
    (part) => {
        const { world } = app;
        const definition = world.resource(PhysicsWorldDefinition);
        // A wheel joint whose steering and spin axes align solves to NaN, on which the next step traps.
        const sound = () =>
            [...world.query([Body])].every((eid) =>
                world.get(eid, Transform)!.translation.every(Number.isFinite),
            );
        for (const seed of seeds(part, REPLAYS)) {
            restart(world, random(seed));
            definition.enableAutomaticStep = true;
            // A pile on a floor, for the orders to disturb.
            const setup = author(world, random(seed), 0.5);
            for (let i = 0; i < 5; i++) {
                const eid = world.create();
                world.add(eid, Transform, { translation: [i * 0.5, i, 0] });
                world.add(eid, Body, { type: i ? BodyType.Dynamic : BodyType.Static });
                world.add(eid, Shape, {
                    scale: i ? [1, 1, 1] : [20, 1, 20],
                    enableContactEvents: 1,
                });
            }
            for (let step = 0; step < 30 && sound(); step++)
                setup(pick(random(seed * 100 + step), ORDER));
            if (!sound()) continue;
            const image = world.snapshot();
            const play = () => {
                const draw = random(seed + 1e6);
                const apply = author(world, draw, 0.5);
                const log: string[] = [];
                const seen: unknown[] = [];
                for (let step = 0; step < 30 && sound(); step++) {
                    const op = pick(draw, ORDER);
                    log.push(apply(op));
                    if (op !== "tick") continue;
                    const { contactBegin, contactEnd, sensorBegin } = world.resource(PhysicsEvents);
                    count("contact", worldCounters(physicsState(world)!).contactCount);
                    seen.push({
                        step,
                        hash: hashPhysics(world),
                        placed: world.entities().map((eid) => [eid, published(world, eid)]),
                        events: [contactBegin, contactEnd, sensorBegin].map(({ records, count }) =>
                            structuredClone(records.slice(0, count)),
                        ),
                    });
                }
                return { log, seen };
            };
            const first = play();
            for (let again = 0; again < 2; again++) {
                world.restore(image);
                const next = play();
                if (!Bun.deepEquals(next, first))
                    console.log(`seed: ${seed} ${first.log.join(", ")}`);
                expect(next).toEqual(first);
            }
        }
        definition.enableAutomaticStep = false;
    },
);

/** Two bodies and an entity holding `component` between or on them, in an empty World. */
function lone(world: World, component: Component, values: Values = {}) {
    world.restore(empty);
    const [a, b] = [world.create(), world.create()];
    world.add(a, Body, { type: BodyType.Dynamic });
    world.add(b, Transform, { translation: [100, 0, 0] });
    world.add(b, Body);
    const eid = component === Body ? a : world.create();
    const fields =
        component === Body
            ? values
            : component === Shape
              ? { body: a, ...values }
              : { a, b, ...values };
    if (component === Body) world.remove(a, Body);
    world.add(eid, component, fields as never);
    world.tick();
    return { eid, entities: [...world.entities()] };
}

/** Every component, and a Shape of each kind, whose geometry its fields shape. */
const SUBJECTS = COMPONENTS.flatMap((component): [string, Component, Values][] =>
    component === Shape
        ? Object.entries(ShapeKind).map(([kind, value]) => [
              `${kind} Shape`,
              Shape,
              { kind: value },
          ])
        : [[nameOf(component), component, {}]],
);

test.each(SUBJECTS)(
    "each %s field edited alone reaches the solver as it would at spawn",
    (_, component, values) => {
        const { world } = app;
        const missed: string[] = [];
        for (const field of Object.keys(component)) {
            if (["a", "b", "body", "kind", "geometry", "materialSet"].includes(field)) continue;
            if (SPAWN_ONLY.has(`${nameOf(component)}.${field}`) || field === "updateBodyMass")
                continue;
            for (const value of domainOf(field)) {
                const { eid, entities } = lone(world, component, values);
                // Box3D holds a height field or a compound on a static body alone.
                if (values.kind === ShapeKind.HeightField || values.kind === ShapeKind.Compound) {
                    setBodyType(world, entities[0]!, BodyType.Static);
                    world.tick();
                }
                write(world, component, field, eid, value);
                world.tick();
                const { held } = solver(world, entities);
                expect(Object.keys(held)).toHaveLength(component === Body ? 2 : 3);
                if (!Bun.deepEquals(sorted(held), sorted(fresh(world, entities).held)))
                    missed.push(`${field} = ${value}`);
            }
        }
        expect(missed).toEqual([]);
    },
);

test.each(SUBJECTS)(
    "rewriting every %s field with its own value calls no setter",
    (_, component, values) => {
        const { world } = app;
        const { eid, entities } = lone(world, component, values);
        if (component === Shape) {
            setBodyType(world, entities[0]!, BodyType.Static);
            world.tick();
        }
        const k = kernel(world) as unknown as Record<string, (...args: unknown[]) => unknown>;
        const setters = Object.keys(k).filter(
            (name) =>
                typeof k[name] === "function" &&
                /Set(?!Active)|Enable|Disable|WakeBodies/.test(name),
        );
        const spies = setters.map((name) => spyOn(k, name as never));
        for (const field of Object.keys(component)) {
            const value = valuesOf(world, component, eid)[field]!;
            write(world, component, field, eid, value);
        }
        world.tick();
        const called = setters.filter((_, i) => spies[i]!.mock.calls.length > 0);
        for (const spy of spies) spy.mockRestore();
        expect(called).toEqual([]);
    },
);

test("a joint's vector set to the value its other vector holds reaches the solver", () => {
    const { world } = app;
    const { eid, entities } = lone(world, core.MotorJoint, { linearVelocity: [1, 2, 3] });
    write(world, core.MotorJoint, "linearVelocity", eid, [1, 2, 3]);
    write(world, core.MotorJoint, "angularVelocity", eid, [1, 2, 3]);
    world.tick();
    expect(sorted(solver(world, entities).held)).toEqual(sorted(fresh(world, entities).held));
});

test("a body reusing an eid has its own first refusal named", () => {
    const { world } = app;
    for (let life = 0; life < 2; life++) {
        const { eid } = life ? { eid: world.create() } : lone(world, Body);
        if (life) world.add(eid, Body);
        world.tick();
        warnings = [];
        write(world, Body, "linearDamping", eid, -1);
        world.tick();
        expect(warnings).toEqual([
            `[physics] Body ${eid} ignored invalid linearDamping; the solver value is unchanged`,
        ]);
        world.destroy(eid);
    }
});

/** Refused edits Box3D's create functions accept, clamping them or never reading them so. */
const ACCEPTED_AT_SPAWN =
    /constraint|Prismatic.*(hertz|dampingRatio|maxMotorForce|targetTranslation|motorSpeed)|Revolute.*(hertz|dampingRatio|motor|Motor|Angle)|Spherical.*(hertz|dampingRatio|max|motor|Twist|coneAngle 1.6)|Wheel.*Steering/;

test("each value Box3D asserts against is refused by name at spawn and as an edit", () => {
    const { world } = app;
    const missed: string[] = [];
    for (const [component, field, value, named] of REFUSED) {
        const label = `${nameOf(component)}.${field} ${value}`;
        const { eid, entities } = lone(world, component);
        const before = solver(world, entities);
        warnings = [];
        write(world, component, field, eid, value);
        world.tick();
        const edit = `${nameOf(component)} ${eid} ignored invalid ${named}; the solver value is unchanged`;
        if (!Bun.deepEquals(solver(world, entities), before)) missed.push(`${label} changed it`);
        if (!Bun.deepEquals(warnings, [`[physics] ${edit}`])) missed.push(`${label}: ${warnings}`);
        if (component === Body || /constraint/.test(field)) continue;
        warnings = [];
        const accepted = ACCEPTED_AT_SPAWN.test(`${nameOf(component)}.${field} ${value}`);
        const next = lone(world, component, { [field]: value });
        const { jointCount } = solver(world, next.entities).counts;
        const skipped = `[physics] ${nameOf(component)} ${next.eid} has invalid ${named} — skipped`;
        if (jointCount !== Number(accepted)) missed.push(`${label} at spawn: ${jointCount}`);
        if (!accepted && !Bun.deepEquals(warnings, [skipped])) missed.push(`${label}: ${warnings}`);
    }
    expect(missed).toEqual([]);
});

test("the orders reach each state they are for", () => {
    const kinds = [
        ...KINDS,
        ...Object.values(ShapeKind).map((kind) => `shape kind ${kind}`),
        ...["attached body", "attached shape", "attached to a sleeping body", "sleeping body"],
        ...["restore", "refused edit", "contact"],
    ];
    expect(kinds.filter((kind) => (ran.get(kind) ?? 0) < 5)).toEqual([]);
});
