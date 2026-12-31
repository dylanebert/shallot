/// <reference types="@webgpu/types" />

import {
    Body,
    BodyType,
    PhysicsPlugin,
    Shape as ShapeComponent,
    Sleeping,
} from "../../core/physics";
import {
    claimTransformPose,
    GlobalTransform,
    releaseTransformPose,
    resetInterpolation,
    Transform,
    TransformRuntime,
} from "../../core/transform";
import {
    type EntityRef,
    type Plugin,
    type System,
    sampleDiagnosticTime,
    Time,
    type TypedArray,
    type World,
} from "../../engine";
import type { ComponentStorage } from "../../engine/ecs";
import { reportStartup } from "../../engine/runtime";
import { clamp } from "../../engine/utils";
import type { AABB, Pos, Quat, Vec3, WorldState, WorldTransform } from "./api";
import { init, type PhysicsSnapshot, shutdown } from "./api";
import {
    restore as restoreWorld,
    snapshotBindings,
    snapshot as snapshotWorld,
} from "./api/snapshot";
import { bodyBinding, jointBindings, shapeBinding } from "./authoring";
import { BodyDependencies } from "./body-dependencies";
import { syncBodyFields } from "./body-sync";
import type { ShapeProxy } from "./collision/distance";
import { DEFAULT_MASK_BITS, SetType } from "./common/constants";
import type { EntityId } from "./common/ids";
import { ContactDataBuffer, type PhysicsContactData } from "./contact";
import { PhysicsCreationOrder, recordPhysicsMembership } from "./creation-order";
import { jointIsValid, getJointLinearSeparation as jointLinearSeparation } from "./solver/joint";
import {
    pogoJointCurrentLength,
    pogoJointCurrentSpeed,
    pogoJointImpulse,
} from "./solver/pogoJoint";

const f32 = Math.fround;

import type { PlaneResult } from "./collision/mover";
import { defaultWorldDef, type QueryFilter, type WorldDef } from "./common/types";
import { EidColumn } from "./eid-column";
import {
    clearPhysicsEvents,
    type PhysicsContactEvent,
    type PhysicsEventRecords,
    PhysicsEvents,
    type PhysicsHitEvent,
    type PhysicsJointEvent,
    type PhysicsSensorEvent,
} from "./events";
import {
    captureFieldCandidate,
    captureFieldCandidates,
    clearFieldCandidates,
    createFieldCandidates,
    dropFieldCandidate,
    type FieldCandidates,
    markFieldCandidate,
    requeueFieldCandidate,
    sortFieldCandidates,
} from "./field-candidates";
import {
    captureGeometryBuilds,
    type GeometryBuilds,
    restoreGeometryBuilds,
} from "./geometry-builds";
import {
    type ConstraintCache,
    type ConstraintIds,
    captureConstraints,
    createConstraintCache,
    markBodyJointCandidates,
    removeAuthoredJoint,
    resetConstraints,
    restoreConstraints,
    syncJoints,
} from "./joints";
import { readSimInvInertiaWorld, readSimInvMass, readSimTransform } from "./kernel/bodycolumns";
import { BodyField, bodyField } from "./kernel/bodyrecords";
import { EventKind, eventCount } from "./kernel/eventbuffers";
import { readJointEventUserData } from "./kernel/jointcolumns";
import {
    artifact,
    KernelAllocationError,
    kernel,
    kernelState,
    type QueryCallback,
    rethrowQueryError,
    setQueryCallback,
    threads,
    writeQueryReturn,
} from "./kernel/kernel";
import { queryColumns } from "./kernel/querycolumns";
import { readShapeAabb } from "./kernel/shapecolumns";
import { ShapeField, shapeField } from "./kernel/shaperecords";
import {
    setBodyCount,
    solverSetCount,
    solverSetIndex,
    wakeSolverSet,
} from "./kernel/solversetcolumns";
import { marshalBody } from "./marshal";
import { marshalShape, shapeBodyScale } from "./marshal-shape";
import {
    captureShapeRecreationState,
    clearShapeRecreationStates,
    createShapeRecreationStates,
    forgetShapeRecreationState,
    restoreShapeRecreationState,
    type ShapeRecreationStates,
    shapeBodyScaleChanged,
    shapeNeedsRecreation,
    shapeRecreationState,
    syncShapeFields,
} from "./shape-sync";
import type { Capsule } from "./shapes/geometry";
import { destroyShape, shapeIsValid } from "./shapes/shape";
import { step as stepWorld } from "./solver/step";
import {
    bodyApplyAngularImpulse,
    bodyApplyForce,
    bodyApplyForceToCenter,
    bodyApplyLinearImpulse,
    bodyApplyLinearImpulseToCenter,
    bodyApplyTorque,
    bodyGetAngularVelocity,
    bodyGetLinearVelocity,
    getMassData as bodyGetMassData,
    bodyGetTransform,
    bodyGetType,
    bodyIsAwake,
    bodyIsValid,
    bodySetAngularVelocity,
    bodySetAwake,
    bodySetLinearVelocity,
    setMassData as bodySetMassData,
    bodySetTargetTransform,
    bodySetTransform,
    bodySetType,
    destroyBody,
} from "./world/body";
import { type PhysicsWorldCounters, WorldCountersBuffer } from "./world/counters";
import { type DebugDraw, worldDraw } from "./world/draw";
import { hashWorldState } from "./world/hash";
import { PROFILE_FIELDS, readStepProfile } from "./world/profile";
import {
    bindShapeEntity,
    clearShapeEntities,
    liveShapeEntity,
    liveShapeGeneration,
    pruneShapeEntities,
    retireShapeEntity,
    type ShapeEntity,
    shapeEntityAt,
} from "./world/shape-entities";
import {
    createWorld,
    destroyWorld,
    getWorld,
    worldEnableRestitutionPropagation,
    worldGetIsotropicInertiaTolerance,
    worldSetContactRecycleDistance,
    worldSetContactTuning,
    worldSetGravity,
    worldSetHitEventThreshold,
    worldSetIsotropicInertiaTolerance,
    worldSetMaximumLinearSpeed,
    worldSetRestitutionIterations,
    worldSetRestitutionThreshold,
    worldStateIsValid,
} from "./world/world";
import {
    copyPhysicsWorldDefinition,
    PhysicsWorldDefinition,
    type PhysicsWorldDefinitionConfig,
} from "./world-definition";

const fixedDeltaTime = Time.FIXED_DT;

export interface PhysicsCounters {
    bodiesVisited: number;
    /** Shapes the last fixed sync visited, each creation or field reconciliation counting once. */
    shapesVisited: number;
    /** Hull builds since the World was built. */
    hullsBuilt: number;
    bytesUploaded: number;
}

interface PhysicsRuntime {
    initialized: boolean;
    bodyCandidates: FieldCandidates;
    poseCandidates: FieldCandidates;
    shapeCandidates: FieldCandidates;
    creationCandidates: FieldCandidates;
    warnedBodyFields: Set<number>;
    shapes: Map<number, EntityId>;
    /** Each attached shape's body eid. */
    shapeBodies: EidColumn;
    attachedShapes: Map<number, number>;
    sleepingAttachments: Map<number, Set<number>>;
    shapeDependencies: BodyDependencies;
    contactData: ContactDataBuffer;
    sensorData: PhysicsSensorData;
    worldCounters: WorldCountersBuffer;
    contactContext: QueryContext;
    queryContexts: QueryContext[];
    queryDepth: number;
    queryCastCallback: QueryCallback;
    queryOverlapCallback: QueryCallback;
    queryMoverFilterCallback: QueryCallback;
    queryBodyPlaneCallback: QueryCallback;
    queryPlaneCallback: QueryCallback;
    bodyPlanes: { records: PhysicsBodyPlaneHit[]; count: number };
    bodyTOI: PhysicsBodyTOI;
    moverCast: { fraction: number };
    inverseMass: { inverseMass: number };
    bodyTransform: WorldTransform;
    planes: { records: PhysicsBodyPlaneHit[]; count: number };
    planeCapacity: number;
    /** Each attached shape's EntityRef at its first attachment. */
    shapeStamps: EidColumn;
    shapeRecreationState: ShapeRecreationStates;
    shapeRemovalMass: Map<number, boolean>;
    warnedShapes: Set<number>;
    physicsWorld: WorldState | null;
    bodies: Map<number, BoundBodyId>;
    constraints: ConstraintCache;
    /** Whether this tick's body sync ordered the joint queues, and may have appended to them since. */
    jointsQueued: boolean;
    stale: StaleScan;
    counters: Omit<PhysicsCounters, "hullsBuilt">;
    // eids whose Body membership, or a Body's Transform, changed since the last sync, as 32-bit words
    changed: Uint32Array;
    anyChanged: boolean;
    // only warm sets this to make the next sync walk every Body
    full: boolean;
    /** The change tick of the last Transform.scale capture. */
    scaleRun: number;
    observing: boolean;
    // each hit record's material-id words (A low, A high, B low, B high), so fillHitRecords rebuilds a
    // record's bigint only when its words change
    hitMaterialWords: Uint32Array;
}

export interface PhysicsQueryHit {
    shape: number;
    body: number;
    point: Pos;
    normal: Vec3;
    fraction: number;
    userMaterialId: bigint;
    triangleIndex: number;
    childIndex: number;
}

export type PhysicsCastCallback = (hit: PhysicsQueryHit) => number;
export type PhysicsOverlapCallback = (shape: number, body: number) => boolean;

interface QueryContext {
    world: World | null;
    shapeEid: number;
    bodyEid: number;
    originX: number;
    originY: number;
    originZ: number;
    callback: PhysicsCastCallback | null;
    overlap: PhysicsOverlapCallback | null;
    output: PhysicsQueryHit | null;
    hit: PhysicsQueryHit;
}

type BoundBodyId = EntityId & { stamp: EntityRef };

const physicsRuntimeKey = { create: newRuntime };

function newRuntime(): PhysicsRuntime {
    const runtime: PhysicsRuntime = {
        initialized: false,
        bodyCandidates: createFieldCandidates(),
        poseCandidates: createFieldCandidates(),
        shapeCandidates: createFieldCandidates(),
        creationCandidates: createFieldCandidates(),
        warnedBodyFields: new Set(),
        shapes: new Map(),
        shapeBodies: new EidColumn(),
        attachedShapes: new Map(),
        sleepingAttachments: new Map(),
        shapeDependencies: new BodyDependencies(),
        contactData: new ContactDataBuffer(),
        sensorData: { shapes: [], count: 0 },
        worldCounters: new WorldCountersBuffer(),
        contactContext: newQueryContext(),
        queryContexts: [newQueryContext()],
        queryDepth: 0,
        queryCastCallback: null!,
        queryOverlapCallback: null!,
        queryMoverFilterCallback: null!,
        queryBodyPlaneCallback: null!,
        queryPlaneCallback: null!,
        bodyPlanes: { records: [], count: 0 },
        moverCast: { fraction: 1 },
        inverseMass: { inverseMass: 0 },
        bodyTransform: { p: { x: 0, y: 0, z: 0 }, q: { v: { x: 0, y: 0, z: 0 }, s: 1 } },
        bodyTOI: {
            shape: 0,
            body: 0,
            point: { x: 0, y: 0, z: 0 },
            normal: { x: 0, y: 0, z: 0 },
            fraction: 1,
        },
        planes: { records: [], count: 0 },
        planeCapacity: 0,
        shapeStamps: new EidColumn(),
        shapeRecreationState: createShapeRecreationStates(),
        shapeRemovalMass: new Map(),
        warnedShapes: new Set(),
        physicsWorld: null,
        bodies: new Map(),
        constraints: createConstraintCache(),
        jointsQueued: false,
        stale: { world: null, eids: [], count: 0 },
        counters: { bodiesVisited: 0, shapesVisited: 0, bytesUploaded: 0 },
        changed: new Uint32Array(64),
        anyChanged: false,
        full: true,
        scaleRun: 0,
        observing: false,
        hitMaterialWords: new Uint32Array(64),
    };
    runtime.queryCastCallback = castQueryCallback.bind(runtime);
    runtime.queryOverlapCallback = overlapQueryCallback.bind(runtime);
    runtime.queryMoverFilterCallback = moverFilterQueryCallback.bind(runtime);
    runtime.queryBodyPlaneCallback = bodyPlaneQueryCallback.bind(runtime);
    runtime.queryPlaneCallback = planeQueryCallback.bind(runtime);
    return runtime;
}

function fillQueryHit(
    hit: PhysicsQueryHit,
    state: WorldState,
    shapeId: number,
    shapeEid: number,
    bodyEid: number,
    values: Float32Array,
    offset: number,
    originX: number,
    originY: number,
    originZ: number,
): void {
    hit.shape = shapeEid;
    hit.body = bodyEid;
    hit.point.x = originX + values[offset + 2];
    hit.point.y = originY + values[offset + 3];
    hit.point.z = originZ + values[offset + 4];
    hit.normal.x = values[offset + 5];
    hit.normal.y = values[offset + 6];
    hit.normal.z = values[offset + 7];
    hit.fraction = values[offset + 1];
    hit.triangleIndex = values[offset + 9];
    hit.childIndex = values[offset + 10];
    hit.userMaterialId = state.shapeStore.userMaterialIdAt(shapeId, values[offset + 11]);
}

function castQueryCallback(
    this: PhysicsRuntime,
    _kind: number,
    shapeId: number,
    data: number,
): number {
    const context = this.queryContexts[this.queryDepth - 1];
    const state = this.physicsWorld!;
    if (!queryShapeEntities(context.world!, this, shapeId, context)) {
        writeQueryReturn(state.ecsState, -1);
        return 1;
    }
    const hit = context.hit;
    const values = state.shapeStore.materialF;
    fillQueryHit(
        hit,
        state,
        shapeId,
        context.shapeEid,
        context.bodyEid,
        values,
        data >>> 2,
        context.originX,
        context.originY,
        context.originZ,
    );
    if (context.output) copyQueryHit(context.output, hit);
    writeQueryReturn(state.ecsState, context.output ? hit.fraction : context.callback!(hit));
    return 1;
}

function overlapQueryCallback(this: PhysicsRuntime, _kind: number, shapeId: number): number {
    const context = this.queryContexts[this.queryDepth - 1];
    if (!queryShapeEntities(context.world!, this, shapeId, context)) return 1;
    return Number(context.overlap!(context.shapeEid, context.bodyEid));
}

function moverFilterQueryCallback(this: PhysicsRuntime, _kind: number, shapeId: number): number {
    const context = this.queryContexts[this.queryDepth - 1];
    if (!queryShapeEntities(context.world!, this, shapeId, context)) return 0;
    return Number(context.overlap?.(context.shapeEid, context.bodyEid) ?? true);
}

function queryShapeEntities(
    world: World,
    runtime: PhysicsRuntime,
    shapeId: number,
    context: QueryContext,
): boolean {
    const entities = runtime.physicsWorld!.shapeEntities;
    if (!liveShapeEntity(entities, shapeId, queryShapeEntity)) return false;
    const shapeEid = world.resolve(queryShapeEntity.shape);
    if (!shapeEid || !world.has(shapeEid, ShapeComponent)) return false;
    const bodyEid = world.resolve(queryShapeEntity.body);
    if (!bodyEid || !world.has(bodyEid, Body)) return false;
    const shape = runtime.shapes.get(shapeEid);
    if (
        !shape ||
        shape.index1 !== shapeId + 1 ||
        shape.generation !== liveShapeGeneration(entities, shapeId)
    )
        return false;
    context.shapeEid = shapeEid;
    context.bodyEid = bodyEid;
    return true;
}
const queryShapeEntity: ShapeEntity = { shape: 0 as EntityRef, body: 0 as EntityRef };

function newQueryContext(): QueryContext {
    return {
        world: null,
        shapeEid: 0,
        bodyEid: 0,
        originX: 0,
        originY: 0,
        originZ: 0,
        callback: null,
        output: null,
        overlap: null,
        hit: emptyQueryHit(),
    };
}

function copyQueryHit(out: PhysicsQueryHit, hit: PhysicsQueryHit): void {
    out.shape = hit.shape;
    out.body = hit.body;
    out.point.x = hit.point.x;
    out.point.y = hit.point.y;
    out.point.z = hit.point.z;
    out.normal.x = hit.normal.x;
    out.normal.y = hit.normal.y;
    out.normal.z = hit.normal.z;
    out.fraction = hit.fraction;
    out.userMaterialId = hit.userMaterialId;
    out.triangleIndex = hit.triangleIndex;
    out.childIndex = hit.childIndex;
}

/** A new hit record with every field zero, a miss, for `castRayClosest` and `castShapeClosest` to write into. */
export function emptyQueryHit(): PhysicsQueryHit {
    return {
        shape: 0,
        body: 0,
        point: { x: 0, y: 0, z: 0 },
        normal: { x: 0, y: 0, z: 0 },
        fraction: 0,
        userMaterialId: 0n,
        triangleIndex: 0,
        childIndex: 0,
    };
}

function clearQueryHit(out: PhysicsQueryHit): void {
    out.shape = 0;
    out.body = 0;
    out.point.x = 0;
    out.point.y = 0;
    out.point.z = 0;
    out.normal.x = 0;
    out.normal.y = 0;
    out.normal.z = 0;
    out.fraction = 0;
    out.userMaterialId = 0n;
    out.triangleIndex = 0;
    out.childIndex = 0;
}

function beginQuery(
    runtime: PhysicsRuntime,
    world: World,
    origin: Pos,
    callback: PhysicsCastCallback | null,
    overlap: PhysicsOverlapCallback | null,
    output: PhysicsQueryHit | null,
): QueryContext {
    const depth = runtime.queryDepth++;
    const context = (runtime.queryContexts[depth] ??= newQueryContext());
    context.world = world;
    context.originX = origin.x;
    context.originY = origin.y;
    context.originZ = origin.z;
    context.callback = callback;
    context.overlap = overlap;
    context.output = output;
    return context;
}

function endQuery(runtime: PhysicsRuntime): void {
    const context = runtime.queryContexts[--runtime.queryDepth];
    context.world = null;
    context.callback = null;
    context.overlap = null;
    context.output = null;
}

function rememberShapeEntity(
    world: World,
    runtime: PhysicsRuntime,
    shape: EntityId,
    shapeEid: number,
    bodyEid: number,
): void {
    bindShapeEntity(
        runtime.physicsWorld!.shapeEntities,
        shape.index1 - 1,
        shape.generation,
        world.ref(shapeEid),
        world.ref(bodyEid),
    );
}

function retireShape(runtime: PhysicsRuntime, shape: EntityId | undefined): void {
    const state = runtime.physicsWorld;
    if (shape && state) retireShapeEntity(state.shapeEntities, shape.index1 - 1, shape.generation);
}

function markChanged(runtime: PhysicsRuntime, eid: number): void {
    const word = eid >>> 5;
    if (word >= runtime.changed.length) {
        const grown = new Uint32Array(Math.max(word + 1, runtime.changed.length * 2));
        grown.set(runtime.changed);
        runtime.changed = grown;
    }
    runtime.changed[word] |= 1 << (eid & 31);
    runtime.anyChanged = true;
}

function runtimeFor(world: World): PhysicsRuntime {
    const runtime = world.resource(physicsRuntimeKey);
    if (!runtime.initialized)
        throw new Error("physics: StandardPhysicsPlugin is not initialized for this World");
    return runtime;
}

/** The solver body bound to eid's live entity; none for one added or destroyed since the last fixed sync. */
function boundBody(world: World, runtime: PhysicsRuntime, eid: number): BoundBodyId | undefined {
    const body = runtime.bodies.get(eid);
    return body && world.resolve(body.stamp) === eid ? body : undefined;
}

function writeGlobalTransform(
    world: World,
    eid: number,
    pos: readonly [number, number, number],
    quat: readonly [number, number, number, number],
    vel: readonly [number, number, number],
): void {
    world.storage(GlobalTransform).translation.set(eid, pos[0], pos[1], pos[2]);
    world.storage(GlobalTransform).rotation.set(eid, quat[0], quat[1], quat[2], quat[3]);
    world.storage(GlobalTransform).linearVelocity.set(eid, vel[0], vel[1], vel[2]);
}

const spawnTransform: WorldTransform = {
    p: { x: 0, y: 0, z: 0 },
    q: { v: { x: 0, y: 0, z: 0 }, s: 1 },
};
const spawnVelocity: Vec3 = { x: 0, y: 0, z: 0 };
function seedGlobalTransform(world: World, eid: number, state: WorldState, body: EntityId): void {
    const record = body.index1 - 1;
    const pose = bodyGetTransform(state, record, spawnTransform);
    bodyGetLinearVelocity(state, record, spawnVelocity);
    writeGlobalTransform(
        world,
        eid,
        [pose.p.x, pose.p.y, pose.p.z],
        [pose.q.v.x, pose.q.v.y, pose.q.v.z, pose.q.s],
        [spawnVelocity.x, spawnVelocity.y, spawnVelocity.z],
    );
}

function forget(world: World, runtime: PhysicsRuntime, eid: number): void {
    // A shape attached elsewhere keeps the placement and marker of the body it is attached to.
    if (!runtime.attachedShapes.has(eid)) {
        releaseTransformPose(world, eid);
        publishSleepMarker(world, eid, false);
    }
    const dependencies = runtime.shapeDependencies;
    for (
        let shapeEid = dependencies.first(eid);
        shapeEid !== 0;
        shapeEid = dependencies.following(shapeEid)
    )
        if (runtime.shapeBodies.get(shapeEid) === eid)
            retireShape(runtime, runtime.shapes.get(shapeEid));
    const body = runtime.bodies.get(eid);
    const state = runtime.physicsWorld;
    if (body && state && bodyIsValid(state, body)) destroyBody(state, body.index1 - 1);
    runtime.bodies.delete(eid);
    for (
        let shapeEid = dependencies.first(eid);
        shapeEid !== 0;
        shapeEid = dependencies.following(shapeEid)
    )
        if (runtime.shapeBodies.get(shapeEid) === eid) {
            releaseAttachedShape(world, runtime, shapeEid);
            runtime.shapes.delete(shapeEid);
            runtime.shapeBodies.delete(shapeEid);
            runtime.shapeStamps.delete(shapeEid);
            forgetShapeRecreationState(runtime.shapeRecreationState, shapeEid);
            runtime.shapeRemovalMass.delete(shapeEid);
            runtime.warnedShapes.delete(shapeEid);
        }
    markBodyDependents(runtime, eid);
    for (let fieldIndex = 0; fieldIndex < 32; fieldIndex++)
        runtime.warnedBodyFields.delete(eid * 32 + fieldIndex);
}

function clearBodies(world: World, runtime: PhysicsRuntime): void {
    for (const eid of runtime.bodies.keys()) releaseTransformPose(world, eid);
    runtime.bodies.clear();
    for (const eid of runtime.attachedShapes.keys()) releaseAttachedShape(world, runtime, eid);
    runtime.shapes.clear();
    runtime.shapeBodies.clear();
    if (runtime.physicsWorld) clearShapeEntities(runtime.physicsWorld.shapeEntities);
    runtime.shapeStamps.clear();
    clearShapeRecreationStates(runtime.shapeRecreationState);
    runtime.shapeRemovalMass.clear();
    clearFieldCandidates(runtime.poseCandidates);
    runtime.warnedShapes.clear();
    clearFieldCandidates(runtime.shapeCandidates);
    // The next captures latch every mark still set, as for a new World.
    runtime.poseCandidates.lastRun = 0;
    runtime.shapeCandidates.lastRun = 0;
    runtime.scaleRun = 0;
    runtime.shapeDependencies.clear();
    runtime.counters = { bodiesVisited: 0, shapesVisited: 0, bytesUploaded: 0 };
    runtime.warnedBodyFields.clear();
    runtime.full = true;
    resetConstraints(runtime.constraints);
}

/** Internal access to a world's Box3D state for the ECS bridge and solver-only tests. */

function stateIsValid(state: WorldState): boolean {
    return worldStateIsValid(state);
}

export function physicsState(world: World): WorldState | null {
    const state = runtimeFor(world).physicsWorld;
    return state && stateIsValid(state) ? state : null;
}

export function physicsBodyIndex(world: World, eid: number): number {
    const runtime = runtimeFor(world);
    const body = runtime.bodies.get(eid);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld || !stateIsValid(physicsWorld) || !world.has(eid, Body) || !body) {
        return -1;
    }
    const stamp = body.stamp;
    const generation = Math.floor(stamp / 2 ** 32);
    return stamp >>> 0 === eid &&
        world.matchesEntityGeneration(eid, generation) &&
        bodyIsValid(physicsWorld, body)
        ? body.index1 - 1
        : -1;
}

const queryZeroOrigin: Pos = { x: 0, y: 0, z: 0 };

function publishBodyCast(
    world: World,
    runtime: PhysicsRuntime,
    origin: Pos,
    out: PhysicsQueryHit,
): boolean {
    const state = runtime.physicsWorld!;
    const q = queryColumns(state);
    const shape = q.resultU[0];
    clearQueryHit(out);
    if (shape === 0xffffffff) return false;
    const context = beginQuery(runtime, world, origin, null, null, null);
    try {
        if (!queryShapeEntities(world, runtime, shape, context)) return false;
        fillQueryHit(
            out,
            state,
            shape,
            context.shapeEid,
            context.bodyEid,
            q.resultF,
            4,
            origin.x,
            origin.y,
            origin.z,
        );
        out.childIndex = 0;
        return true;
    } finally {
        endQuery(runtime);
    }
}

function bodyPlaneQueryCallback(
    this: PhysicsRuntime,
    _kind: number,
    shape: number,
    data: number,
): number {
    const context = this.queryContexts[this.queryDepth - 1];
    if (!queryShapeEntities(context.world!, this, shape, context)) return 1;
    appendPlane(this, this.bodyPlanes, context, data);
    return 1;
}

function planeQueryCallback(
    this: PhysicsRuntime,
    _kind: number,
    shape: number,
    data: number,
    count: number,
): number {
    const context = this.queryContexts[this.queryDepth - 1];
    if (!queryShapeEntities(context.world!, this, shape, context)) return 1;
    for (let i = 0; i < count && this.planes.count < this.planeCapacity; i++) {
        appendPlane(this, this.planes, context, data + i * 40);
    }
    return this.planes.count < this.planeCapacity ? 1 : 0;
}

function appendPlane(
    runtime: PhysicsRuntime,
    planes: { records: PhysicsBodyPlaneHit[]; count: number },
    context: QueryContext,
    data: number,
): void {
    const index = planes.count++;
    const hit = (planes.records[index] ??= {
        shape: 0,
        body: 0,
        plane: {
            plane: { normal: { x: 0, y: 0, z: 0 }, offset: 0 },
            point: { x: 0, y: 0, z: 0 },
            triangleIndex: 0,
            childIndex: 0,
            materialIndex: 0,
        },
    });
    const f = runtime.physicsWorld!.shapeStore.materialF;
    const n = data >>> 2;
    hit.shape = context.shapeEid;
    hit.body = context.bodyEid;
    const p = hit.plane;
    p.plane.normal.x = f[n];
    p.plane.normal.y = f[n + 1];
    p.plane.normal.z = f[n + 2];
    p.plane.offset = f[n + 3];
    p.point.x = f[n + 4];
    p.point.y = f[n + 5];
    p.point.z = f[n + 6];
    const u = runtime.physicsWorld!.shapeStore.materialU;
    p.triangleIndex = u[n + 7] | 0;
    p.childIndex = u[n + 8] | 0;
    p.materialIndex = u[n + 9] | 0;
}

/**
 * Cast against one body's last-fixed-sync shapes at placement, overriding its simulated pose.
 * placement.p and origin are world-space meters; placement.q rotates body-local axes into world axes.
 * translation is a world-space displacement in meters, bounded by dimensionless maxFraction.
 * Writes the closest hit into caller-owned out: point in world-space meters, normal a world-space
 * unit vector, fraction dimensionless along translation. A miss or unbound body clears out.
 * Body casts do not report a child index; out.childIndex is zero.
 */
export function castBodyRay(
    world: World,
    body: number,
    origin: Pos,
    translation: Vec3,
    placement: WorldTransform,
    out: PhysicsQueryHit,
    filter?: QueryFilter,
    maxFraction = 1,
): boolean {
    const runtime = runtimeFor(world);
    const id = boundBody(world, runtime, body);
    if (!id || !runtime.physicsWorld) {
        clearQueryHit(out);
        return false;
    }
    const state = runtime.physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.placement(placement, origin);
    q.translation(translation);
    q.input[12] = maxFraction;
    k.bodyQuery(state.worldId, 0, bodyField(state, id.index1 - 1, BodyField.headShapeId), 0);
    return publishBodyCast(world, runtime, origin, out);
}

/**
 * Sweep a convex proxy against one body's last-fixed-sync shapes at placement, overriding its pose.
 * placement.p and origin are world-space meters; placement.q rotates body-local axes into world axes.
 * proxy.points are world-axis offsets from origin in meters; proxy.radius is meters.
 * translation is a world-space displacement in meters, bounded by dimensionless maxFraction;
 * canEncroach permits initial touching to advance.
 * Writes the closest hit into caller-owned out: point in world-space meters, normal a world-space
 * unit vector, fraction dimensionless along translation. A miss or unbound body clears out.
 * Body casts do not report a child index; out.childIndex is zero.
 */
export function castBodyShape(
    world: World,
    body: number,
    origin: Pos,
    proxy: ShapeProxy,
    translation: Vec3,
    placement: WorldTransform,
    out: PhysicsQueryHit,
    filter?: QueryFilter,
    maxFraction = 1,
    canEncroach = false,
): boolean {
    const runtime = runtimeFor(world);
    const id = boundBody(world, runtime, body);
    if (!id || !runtime.physicsWorld) {
        clearQueryHit(out);
        return false;
    }
    const state = runtime.physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.placement(placement, origin);
    q.proxy(proxy);
    q.translation(translation);
    q.input[12] = maxFraction;
    q.input[13] = Number(canEncroach);
    k.bodyQuery(state.worldId, 1, bodyField(state, id.index1 - 1, BodyField.headShapeId), 0);
    return publishBodyCast(world, runtime, origin, out);
}

/**
 * Test a convex proxy against a body's last-fixed-sync shapes at placement, overriding its pose.
 * placement.p and origin are world-space meters; placement.q rotates body-local axes into world axes.
 * proxy.points are world-axis offsets from origin in meters; proxy.radius is meters.
 * Returns whether any shape overlaps; an unbound body returns false.
 */
export function overlapBodyShape(
    world: World,
    body: number,
    origin: Pos,
    proxy: ShapeProxy,
    placement: WorldTransform,
    filter?: QueryFilter,
): boolean {
    const runtime = runtimeFor(world);
    const id = boundBody(world, runtime, body);
    if (!id || !runtime.physicsWorld) return false;
    const state = runtime.physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.placement(placement, origin);
    q.proxy(proxy);
    k.bodyQuery(state.worldId, 2, bodyField(state, id.index1 - 1, BodyField.headShapeId), 0);
    return q.resultU[0] !== 0xffffffff;
}

/** A capsule contact plane with its live Shape and Body entities. */
export type PhysicsPlaneHit = { shape: number; body: number; plane: PlaneResult };

export type PhysicsBodyPlaneHit = PhysicsPlaneHit;

/** Only records[0..count) are current; the World owns the high-water storage. */
export interface PhysicsPlanes {
    readonly records: readonly PhysicsPlaneHit[];
    readonly count: number;
}

export type PhysicsBodyPlanes = PhysicsPlanes;

/** Earliest body-mover contact; a miss has shape/body zero, fraction one and zero point/normal. */
export interface PhysicsBodyTOI {
    shape: number;
    body: number;
    point: Pos;
    normal: Vec3;
    fraction: number;
}

/**
 * Sweep a body's last-fixed-sync sphere, capsule and hull shapes from start to end against a
 * translating capsule. origin, start.p and end.p are world-space meters; mover centers are
 * world-axis offsets from origin, and translation is in meters over the same interval.
 * Filters shapes and excludes initial overlaps. Returns the earliest hit with a world-space point
 * and unit normal pointing from body to mover. A miss or unbound body has shape/body zero and
 * fraction one.
 * The World owns this allocation-free result, valid until its next timeOfImpactBodyMover call.
 * Copy to retain.
 */
export function timeOfImpactBodyMover(
    world: World,
    body: number,
    origin: Pos,
    mover: Capsule,
    translation: Vec3,
    start: WorldTransform,
    end: WorldTransform,
    filter?: QueryFilter,
): PhysicsBodyTOI {
    const runtime = runtimeFor(world);
    const out = runtime.bodyTOI;
    out.shape = out.body = 0;
    out.point.x = out.point.y = out.point.z = 0;
    out.normal.x = out.normal.y = out.normal.z = 0;
    out.fraction = 1;
    const id = boundBody(world, runtime, body);
    if (!id || !runtime.physicsWorld) return out;
    const state = runtime.physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.placement(start, origin);
    q.placement(end, origin, 20);
    q.mover(mover.center1, mover.center2, mover.radius);
    q.translation(translation);
    k.bodyTimeOfImpactMover(state.worldId, id.index1 - 1);
    const shape = q.resultU[0];
    if (shape === 0xffffffff) return out;
    const context = beginQuery(runtime, world, origin, null, null, null);
    try {
        if (!queryShapeEntities(world, runtime, shape, context)) return out;
        out.shape = context.shapeEid;
        out.body = context.bodyEid;
        out.fraction = q.resultF[5];
        out.point.x = origin.x + q.resultF[6];
        out.point.y = origin.y + q.resultF[7];
        out.point.z = origin.z + q.resultF[8];
        out.normal.x = q.resultF[9];
        out.normal.y = q.resultF[10];
        out.normal.z = q.resultF[11];
        return out;
    } finally {
        endQuery(runtime);
    }
}

/**
 * Return up to capacity capsule contact planes against a body's last-fixed-sync shapes at placement,
 * overriding its pose. placement.p and origin are world-space meters; placement.q rotates body-local
 * axes into world axes. mover centers are world-axis offsets from origin in meters; radius is meters.
 * Returned plane points are world-axis offsets from origin in meters; normals are world-space unit
 * vectors. Plane offset is signed penetration in meters: a world-space mover displacement delta
 * satisfies the contact when normal·delta >= offset (negative offset means separation).
 * The World owns the result and its records, valid until its next collideBodyMover call. Copy to retain.
 * Only records[0..count) are current. Storage grows only for a new high-water plane count.
 * An unbound body returns the borrowed result with count zero.
 */
export function collideBodyMover(
    world: World,
    body: number,
    origin: Pos,
    mover: Capsule,
    placement: WorldTransform,
    capacity = 4,
    filter?: QueryFilter,
): PhysicsBodyPlanes {
    const runtime = runtimeFor(world);
    const id = boundBody(world, runtime, body);
    runtime.bodyPlanes.count = 0;
    if (!id || !runtime.physicsWorld) return runtime.bodyPlanes;
    const state = runtime.physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.placement(placement, origin);
    q.mover(mover.center1, mover.center2, mover.radius);
    beginQuery(runtime, world, origin, null, null, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryBodyPlaneCallback);
    try {
        k.bodyQuery(
            state.worldId,
            4,
            bodyField(state, id.index1 - 1, BodyField.headShapeId),
            Math.max(0, capacity),
        );
        rethrowQueryError(state.ecsState);
        return runtime.bodyPlanes;
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/**
 * Return up to capacity capsule contact planes against last-fixed-sync shapes in traversal order.
 * origin is world-space meters; mover centers and returned plane points are world-axis offsets
 * from origin in meters. Normals are world-space unit vectors; plane offsets are signed meters:
 * a displacement delta satisfies a contact when normal·delta >= offset.
 * The World owns the result and records, valid until its next collideMover call. Copy to retain.
 * Storage grows only for a new high-water plane count; only records[0..count) are current.
 */
export function collideMover(
    world: World,
    origin: Pos,
    mover: Capsule,
    capacity = 32,
    filter?: QueryFilter,
): PhysicsPlanes {
    const runtime = runtimeFor(world);
    runtime.planes.count = 0;
    runtime.planeCapacity = Math.max(0, Math.trunc(capacity));
    const state = runtime.physicsWorld;
    if (!state || runtime.planeCapacity === 0) return runtime.planes;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.mover(mover.center1, mover.center2, mover.radius);
    beginQuery(runtime, world, origin, null, null, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryPlaneCallback);
    try {
        k.worldQuery(state.worldId, 5, 1);
        rethrowQueryError(state.ecsState);
        return runtime.planes;
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/**
 * Sweep a capsule through last-fixed-sync shapes, returning the fraction it can advance (one on
 * a miss). origin is world-space meters; capsule centers are world-axis offsets from origin and
 * translation is in meters. Initial touching can advance; initial overlaps do not block the cast.
 * accept filters live Shape and Body entities before testing geometry. Its return does not stop
 * traversal. The returned record belongs to this World and is valid until its next castMover
 * call; copy its fraction to retain it. Warmed calls allocate nothing.
 */
export function castMover(
    world: World,
    origin: Pos,
    mover: Capsule,
    translation: Vec3,
    filter?: QueryFilter,
    accept?: PhysicsOverlapCallback,
): { fraction: number } {
    const runtime = runtimeFor(world);
    const out = runtime.moverCast;
    out.fraction = 1;
    const state = runtime.physicsWorld;
    if (!state) return out;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.mover(mover.center1, mover.center2, mover.radius);
    q.translation(translation);
    beginQuery(runtime, world, origin, null, accept ?? null, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryMoverFilterCallback);
    try {
        k.worldQuery(state.worldId, 6, 1);
        rethrowQueryError(state.ecsState);
        out.fraction = q.resultF[3];
        return out;
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/**
 * Cast a ray through the ECS World's Box3D shapes, reporting each hit's Shape and Body entities.
 * Return the new maximum fraction, usually `hit.fraction` to stop at the closest hit, or `-1` to skip.
 * The callback's hit record and nested vectors are reused and valid only until it returns.
 */
export function castRay(
    world: World,
    origin: Pos,
    translation: Vec3,
    callback: PhysicsCastCallback,
    filter?: QueryFilter,
): void {
    const runtime = runtimeFor(world);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) return;
    const state = physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.translation(translation);
    beginQuery(runtime, world, origin, callback, null, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryCastCallback);
    try {
        k.worldQuery(state.worldId, 2, 1);
        rethrowQueryError(state.ecsState);
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/**
 * Cast a ray and write its closest hit into caller-owned storage. Returns false on a miss; the
 * output is cleared on a miss. Make `out` once with `emptyQueryHit` and reuse it.
 */
export function castRayClosest(
    world: World,
    origin: Pos,
    translation: Vec3,
    out: PhysicsQueryHit,
    filter?: QueryFilter,
): boolean {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (!state) {
        clearQueryHit(out);
        return false;
    }
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.translation(translation);
    clearQueryHit(out);
    beginQuery(runtime, world, origin, null, null, out);
    const previous = setQueryCallback(state.ecsState, runtime.queryCastCallback);
    try {
        k.worldQuery(state.worldId, 2, 1);
        rethrowQueryError(state.ecsState);
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
    return out.shape !== 0;
}

/**
 * Cast a convex proxy through the ECS World's Box3D shapes, reporting each hit's Shape and Body entities.
 * Return the new maximum fraction, usually `hit.fraction` to stop at the closest hit, or `-1` to skip.
 * The callback's hit record and nested vectors are reused and valid only until it returns.
 */
export function castShape(
    world: World,
    origin: Pos,
    proxy: ShapeProxy,
    translation: Vec3,
    callback: PhysicsCastCallback,
    filter?: QueryFilter,
): void {
    const runtime = runtimeFor(world);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) return;
    const state = physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.proxy(proxy);
    q.translation(translation);
    beginQuery(runtime, world, origin, callback, null, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryCastCallback);
    try {
        k.worldQuery(state.worldId, 4, 1);
        rethrowQueryError(state.ecsState);
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/**
 * Cast a convex proxy and write its closest hit into caller-owned storage. Returns false on a miss;
 * the output is cleared on a miss. Make `out` once with `emptyQueryHit` and reuse it.
 */
export function castShapeClosest(
    world: World,
    origin: Pos,
    proxy: ShapeProxy,
    translation: Vec3,
    out: PhysicsQueryHit,
    filter?: QueryFilter,
): boolean {
    const runtime = runtimeFor(world);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) {
        clearQueryHit(out);
        return false;
    }
    const state = physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.proxy(proxy);
    q.translation(translation);
    clearQueryHit(out);
    beginQuery(runtime, world, origin, null, null, out);
    const previous = setQueryCallback(state.ecsState, runtime.queryCastCallback);
    try {
        k.worldQuery(state.worldId, 4, 1);
        rethrowQueryError(state.ecsState);
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
    return out.shape !== 0;
}

/**
 * Report every ECS Shape and Body whose fat AABB overlaps `bounds`. Returning false stops this body-type tree;
 * the remaining trees are still visited.
 */
export function overlapAABB(
    world: World,
    bounds: AABB,
    callback: PhysicsOverlapCallback,
    filter?: QueryFilter,
): void {
    const runtime = runtimeFor(world);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) return;
    const state = physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(queryZeroOrigin, filter);
    q.bounds(bounds);
    beginQuery(runtime, world, queryZeroOrigin, null, callback, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryOverlapCallback);
    try {
        k.worldQuery(state.worldId, 0, 1);
        rethrowQueryError(state.ecsState);
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/**
 * Report every ECS Shape and Body overlapping a convex proxy. Returning false stops this body-type tree;
 * the remaining trees are still visited.
 */
export function overlapShape(
    world: World,
    origin: Pos,
    proxy: ShapeProxy,
    callback: PhysicsOverlapCallback,
    filter?: QueryFilter,
): void {
    const runtime = runtimeFor(world);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) return;
    const state = physicsWorld;
    const q = queryColumns(state);
    const k = q.prepare(origin, filter);
    q.proxy(proxy);
    beginQuery(runtime, world, origin, null, callback, null);
    const previous = setQueryCallback(state.ecsState, runtime.queryOverlapCallback);
    try {
        k.worldQuery(state.worldId, 1, 1);
        rethrowQueryError(state.ecsState);
    } finally {
        setQueryCallback(state.ecsState, previous);
        endQuery(runtime);
    }
}

/** Walk Box3D's debug geometry for the selected shape, joint, bounds and mass options. */
export function drawPhysics(
    world: World,
    draw: DebugDraw,
    maskBits: bigint = DEFAULT_MASK_BITS,
): void {
    const physicsWorld = runtimeFor(world).physicsWorld;
    if (physicsWorld) worldDraw(physicsWorld, draw, maskBits);
}

// Body methods copy these reusable views synchronously.
const statePos: Pos = { x: 0, y: 0, z: 0 };
const stateQuat: Quat = { v: { x: 0, y: 0, z: 0 }, s: 1 };
const stateTarget: WorldTransform = { p: statePos, q: stateQuat };
const stateVector: Vec3 = { x: 0, y: 0, z: 0 };
const stateVelocity: Vec3 = { x: 0, y: 0, z: 0 };
const stateVelocityTuple: [number, number, number] = [0, 0, 0];

function stateTransform(
    position: readonly [number, number, number],
    rotation: readonly [number, number, number, number],
): WorldTransform {
    statePos.x = position[0];
    statePos.y = position[1];
    statePos.z = position[2];
    stateQuat.v.x = rotation[0];
    stateQuat.v.y = rotation[1];
    stateQuat.v.z = rotation[2];
    stateQuat.s = rotation[3];
    return stateTarget;
}
function publishBodyVelocity(world: World, eid: number, state: WorldState, body: EntityId): void {
    bodyGetLinearVelocity(state, body.index1 - 1, stateVelocity);
    world
        .storage(GlobalTransform)
        .linearVelocity.set(eid, stateVelocity.x, stateVelocity.y, stateVelocity.z);
}

function publishBodyVelocities(world: World, runtime: PhysicsRuntime, state: WorldState): void {
    for (const eid of runtime.bodies.keys()) {
        const body = boundBody(world, runtime, eid);
        if (body && bodyGetType(state, body.index1 - 1) !== BodyType.Static)
            publishBodyVelocity(world, eid, state, body);
    }
}

/**
 * Drives a kinematic or dynamic body toward a world pose over `timeStep` seconds. Derives
 * linear velocity in meters per second and angular velocity in radians per second; `wake` wakes an
 * asleep body when the target motion is significant. The pose and linear velocity publish immediately.
 * Static bodies, and bodies added since the last fixed sync, are ignored.
 */
export function setTargetTransform(
    world: World,
    eid: number,
    position: readonly [number, number, number],
    rotation: readonly [number, number, number, number],
    timeStep = fixedDeltaTime,
    wake = true,
): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    const record = body.index1 - 1;
    if (bodyGetType(state, record) === BodyType.Static) return;
    bodySetTargetTransform(state, record, stateTransform(position, rotation), timeStep, wake);
    // Sub-threshold target motion leaves a body asleep without adopting its pose; do not publish it.
    if (!bodyIsAwake(state, record)) return;
    bodyGetLinearVelocity(state, record, stateVelocity);
    stateVelocityTuple[0] = stateVelocity.x;
    stateVelocityTuple[1] = stateVelocity.y;
    stateVelocityTuple[2] = stateVelocity.z;
    writeGlobalTransform(world, eid, position, rotation, stateVelocityTuple);
}

/**
 * Teleports a body in meters, preserving both velocities and discarding placement interpolation;
 * the pose publishes immediately. A body added since the last fixed sync spawns at this pose.
 */
export function setTransform(
    world: World,
    eid: number,
    position: readonly [number, number, number],
    rotation: readonly [number, number, number, number],
): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (state && body) {
        const record = body.index1 - 1;
        bodySetTransform(state, record, stateTransform(position, rotation).p, stateQuat);
        bodyGetLinearVelocity(state, record, stateVelocity);
        stateVelocityTuple[0] = stateVelocity.x;
        stateVelocityTuple[1] = stateVelocity.y;
        stateVelocityTuple[2] = stateVelocity.z;
        writeGlobalTransform(world, eid, position, rotation, stateVelocityTuple);
    } else if (world.has(eid, Body)) {
        // Unbound: the body spawns at Transform's pose; publish it now, as a bound teleport does.
        const global = world.storage(GlobalTransform);
        global.translation.set(eid, position[0], position[1], position[2]);
        global.rotation.set(eid, rotation[0], rotation[1], rotation[2], rotation[3]);
    } else return;
    const pose = world.storage(Transform);
    pose.translation.set(eid, position[0], position[1], position[2]);
    pose.rotation.set(eid, rotation[0], rotation[1], rotation[2], rotation[3]);
    resetInterpolation(world, eid);
}

/** Immediately changes a bound body's type in call order and writes Body.type to match.
 * Linear velocity publishes immediately. The next fixed sync does not reapply the change. A body added since the last fixed sync
 * spawns with this Body.type. Rejects values outside BodyType. Ignored while the solver is
 * locked or for an entity without Body. */
export function setBodyType(world: World, eid: number, type: number): void {
    if (!world.has(eid, Body)) return;
    if (type !== BodyType.Static && type !== BodyType.Kinematic && type !== BodyType.Dynamic)
        throw new Error("physics: body type must be Static, Kinematic or Dynamic");
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (state?.locked) return;
    const body = boundBody(world, runtime, eid);
    if (state && body) {
        bodySetType(state, body.index1 - 1, type);
        publishBodyVelocity(world, eid, state, body);
    }
    world.storage(Body).type.set(eid, type);
}

/** Sets center-of-mass velocity in meters per second and publishes it immediately; nonzero values wake the body. Box3D ignores static bodies; a body added since the last fixed sync ignores it and spawns with `Body.linearVelocity`. */
export function setLinearVelocity(world: World, eid: number, velocity: Vec3): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    const record = body.index1 - 1;
    stateVector.x = velocity.x;
    stateVector.y = velocity.y;
    stateVector.z = velocity.z;
    bodySetLinearVelocity(state, record, stateVector);
    if (bodyGetType(state, record) !== BodyType.Static)
        publishBodyVelocity(world, eid, state, body);
}

/** Sets angular velocity in radians per second; nonzero values wake the body and locked axes are zeroed. Box3D ignores static bodies; a body added since the last fixed sync ignores it and spawns with `Body.angularVelocity`. */
export function setAngularVelocity(world: World, eid: number, velocity: Vec3): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = velocity.x;
    stateVector.y = velocity.y;
    stateVector.z = velocity.z;
    bodySetAngularVelocity(state, body.index1 - 1, stateVector);
}

/** Accumulates wind force and torque for the shape's body for the next step, using its projected area,
 * relative shape velocity and air density of 1.225 kg/m³. Wind is world-space velocity in meters per second; drag opposes relative velocity and lift acts perpendicular to it.
 * maxSpeed caps relative speed for stability (typically 10 m/s or less).
 * Only spheres, capsules and hulls on enabled dynamic bodies respond. Sleeping bodies respond only when wake is true.
 * Shapes added since the last fixed sync ignore it. */
export function applyWind(
    world: World,
    eid: number,
    wind: Vec3,
    drag: number,
    lift: number,
    maxSpeed: number,
    wake: boolean,
): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const shape = runtime.shapes.get(eid);
    if (!state || !shape || !world.has(eid, ShapeComponent)) return;
    const slot = shape.index1 - 1;
    if (
        liveShapeGeneration(state.shapeEntities, slot) !== shape.generation ||
        world.resolve(state.shapeEntities.shapes[slot] as EntityRef) !== eid
    )
        return;
    kernel(state.ecsState).shapeApplyWind(
        state.worldId,
        shape.index1 - 1,
        wind.x,
        wind.y,
        wind.z,
        drag,
        lift,
        maxSpeed,
        wake ? 1 : 0,
    );
}

/** Accumulates world force in newtons at a world point for the next step; an off-center point adds torque. `wake` defaults true. Box3D ignores static and kinematic bodies; a body added since the last fixed sync ignores it. */
export function applyForce(world: World, eid: number, force: Vec3, point: Pos, wake = true): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = force.x;
    stateVector.y = force.y;
    stateVector.z = force.z;
    statePos.x = point.x;
    statePos.y = point.y;
    statePos.z = point.z;
    bodyApplyForce(state, body.index1 - 1, stateVector, statePos, wake);
}

/** Accumulates world force in newtons at the center of mass for the next step; `wake` defaults true. Box3D ignores static and kinematic bodies; a body added since the last fixed sync ignores it. */
export function applyForceToCenter(world: World, eid: number, force: Vec3, wake = true): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = force.x;
    stateVector.y = force.y;
    stateVector.z = force.z;
    bodyApplyForceToCenter(state, body.index1 - 1, stateVector, wake);
}

/** Accumulates world torque in newton-meters for the next step; `wake` defaults true. Box3D ignores static and kinematic bodies; a body added since the last fixed sync ignores it. */
export function applyTorque(world: World, eid: number, torque: Vec3, wake = true): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = torque.x;
    stateVector.y = torque.y;
    stateVector.z = torque.z;
    bodyApplyTorque(state, body.index1 - 1, stateVector, wake);
}

/** Geometry-weighted radial impulse for dynamic spheres, capsules and hulls. Distances and position are in meters. */
export interface ExplosionDef {
    /** Filters shapes by their category bits. */
    maskBits: bigint;
    /** World-space center; coordinates must be finite in single precision. */
    position: Pos;
    /** Full-strength radius; must be finite in single precision and nonnegative. */
    radius: number;
    /** Distance beyond radius over which impulse falls to zero; must be finite in single precision and nonnegative. */
    falloff: number;
    /** Impulse per unit projected area; must be finite in single precision. Negative values implode. */
    impulsePerArea: number;
}

export function defaultExplosionDef(): ExplosionDef {
    return {
        maskBits: 0xffffffffffffffffn,
        position: { x: 0, y: 0, z: 0 },
        radius: 0,
        falloff: 0,
        impulsePerArea: 0,
    };
}

/** Applies an immediate radial impulse to dynamic spheres, capsules and hulls, waking affected bodies.
 * Linear velocities publish immediately. Bodies added since the last fixed sync are not considered.
 * Shape.explosionScale weights each shape's projected area.
 * Throws RangeError if position, radius, falloff or impulsePerArea is not finite in single precision,
 * or if radius or falloff is negative. */
export function explode(world: World, def: ExplosionDef): void {
    if (!Number.isFinite(f32(def.radius)) || def.radius < 0)
        throw new RangeError("physics: explosion radius must be finite and nonnegative");
    if (!Number.isFinite(f32(def.falloff)) || def.falloff < 0)
        throw new RangeError("physics: explosion falloff must be finite and nonnegative");
    if (
        !Number.isFinite(f32(def.position.x)) ||
        !Number.isFinite(f32(def.position.y)) ||
        !Number.isFinite(f32(def.position.z))
    )
        throw new RangeError("physics: explosion position must be finite");
    if (!Number.isFinite(f32(def.impulsePerArea)))
        throw new RangeError("physics: explosion impulsePerArea must be finite");
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (!state) return;
    kernel(state.ecsState).worldExplode(
        state.worldId,
        Number((def.maskBits >> 32n) & 0xffffffffn),
        Number(def.maskBits & 0xffffffffn),
        def.position.x,
        def.position.y,
        def.position.z,
        def.radius,
        def.falloff,
        def.impulsePerArea,
    );
    publishBodyVelocities(world, runtime, state);
}

/** Applies a one-shot world impulse in newton-seconds at a world point; linear velocity publishes immediately and off-center impulses also change angular velocity. `wake` defaults true. Box3D ignores static and kinematic bodies; a body added since the last fixed sync ignores it and spawns with `Body.linearVelocity` and `Body.angularVelocity`. */
export function applyLinearImpulse(
    world: World,
    eid: number,
    impulse: Vec3,
    point: Pos,
    wake = true,
): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = impulse.x;
    stateVector.y = impulse.y;
    stateVector.z = impulse.z;
    statePos.x = point.x;
    statePos.y = point.y;
    statePos.z = point.z;
    bodyApplyLinearImpulse(state, body.index1 - 1, stateVector, statePos, wake);
    if (bodyGetType(state, body.index1 - 1) !== BodyType.Static)
        publishBodyVelocity(world, eid, state, body);
}

/** Applies a one-shot center-of-mass impulse in newton-seconds and publishes linear velocity immediately; `wake` defaults true. Box3D ignores static and kinematic bodies; a body added since the last fixed sync ignores it and spawns with `Body.linearVelocity`. */
export function applyLinearImpulseToCenter(
    world: World,
    eid: number,
    impulse: Vec3,
    wake = true,
): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = impulse.x;
    stateVector.y = impulse.y;
    stateVector.z = impulse.z;
    bodyApplyLinearImpulseToCenter(state, body.index1 - 1, stateVector, wake);
    if (bodyGetType(state, body.index1 - 1) !== BodyType.Static)
        publishBodyVelocity(world, eid, state, body);
}

/** Applies a one-shot angular impulse in kilogram-meter-squared per second; `wake` defaults true. Box3D ignores static and kinematic bodies; a body added since the last fixed sync ignores it and spawns with `Body.angularVelocity`. */
export function applyAngularImpulse(world: World, eid: number, impulse: Vec3, wake = true): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return;
    stateVector.x = impulse.x;
    stateVector.y = impulse.y;
    stateVector.z = impulse.z;
    bodyApplyAngularImpulse(state, body.index1 - 1, stateVector, wake);
}

/** Converts a world point in meters to the body's unscaled local frame.
 * Returns null for a body the solver does not hold: one added or destroyed since the last fixed sync.
 * The returned record belongs to the caller. */
export function getLocalPoint(world: World, eid: number, point: Pos): Vec3 | null {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return null;
    const k = kernel(state.ecsState);
    const ptr = k.bodyLocalPoint(state.worldId, body.index1 - 1, point.x, point.y, point.z) >>> 0;
    const p = new Float32Array(k.memory.buffer, ptr, 3);
    return { x: p[0], y: p[1], z: p[2] };
}

function readPogoJoint(
    world: World,
    eid: number,
    read: (state: WorldState, joint: number) => number,
): number | null {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (!state) return null;
    for (const binding of jointBindings(world)) {
        if (binding.kind !== "Pogo" || !world.has(eid, binding.component)) continue;
        const id = runtime.constraints.liveJoints.get(binding.index)?.get(eid);
        if (id && jointIsValid(state, id) && state.jointUserData[id.index1 - 1] === world.ref(eid))
            return read(state, id.index1 - 1);
    }
    return null;
}

/** Current pogo internal impulse in N·s, to carry into a recreated PogoJoint's spawn impulse.
 * Returns null until the joint is held by the solver, or after its component is removed. */
export function getPogoJointImpulse(world: World, eid: number): number | null {
    return readPogoJoint(world, eid, pogoJointImpulse);
}

/** Current pogo internal spring speed in m/s, to carry into a recreated PogoJoint's spawn velocity.
 * Returns null until the joint is held by the solver, or after its component is removed. */
export function getPogoJointCurrentSpeed(world: World, eid: number): number | null {
    return readPogoJoint(world, eid, pogoJointCurrentSpeed);
}

/** Current distance in meters between pogo anchors along frame B's y axis.
 * Returns null until the joint is held by the solver, or after its component is removed. */
export function getPogoJointCurrentLength(world: World, eid: number): number | null {
    return readPogoJoint(world, eid, pogoJointCurrentLength);
}

/** Current joint linear constraint error in meters (Box3D's linear separation).
 * Returns null for a joint added or destroyed since the last fixed sync. */
export function getJointLinearSeparation(world: World, eid: number): number | null {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (!state) return null;
    for (const binding of jointBindings(world)) {
        if (!world.has(eid, binding.component)) continue;
        const id = runtime.constraints.liveJoints.get(binding.index)?.get(eid);
        if (id && jointIsValid(state, id) && state.jointUserData[id.index1 - 1] === world.ref(eid))
            return jointLinearSeparation(state, id.index1 - 1);
    }
    return null;
}

/** Current solver position in meters and rotation (b3Body_GetTransform), rather than
 * published GlobalTransform. Null for a body not held by the solver.
 * The borrowed record belongs to this World and is overwritten by its next getBodyTransform call;
 * copy both position and rotation to retain them. Calls allocate nothing. */
export function getBodyTransform(world: World, eid: number): WorldTransform | null {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    return runtime.physicsWorld && body
        ? bodyGetTransform(runtime.physicsWorld, body.index1 - 1, runtime.bodyTransform)
        : null;
}

/** Reads the solver's current angular velocity in rad/s (b3Body_GetAngularVelocity),
 * not Body.angularVelocity's spawn value. Returns null for a body the solver does not hold.
 * Fills and returns caller-owned out when supplied; otherwise returns a fresh vector. */
export function getAngularVelocity(world: World, eid: number, out?: Vec3): Vec3 | null {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    return runtime.physicsWorld && body
        ? bodyGetAngularVelocity(runtime.physicsWorld, body.index1 - 1, out ?? { x: 0, y: 0, z: 0 })
        : null;
}

/** Current solver inverse mass in 1/kg; null for an unbound body.
 * The returned record belongs to this World and is valid until its next getInverseMass call;
 * copy its inverseMass to retain it. Warmed calls allocate nothing. */
export function getInverseMass(world: World, eid: number): { inverseMass: number } | null {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    if (!runtime.physicsWorld || !body) return null;
    runtime.inverseMass.inverseMass = readSimInvMass(runtime.physicsWorld, -body.index1);
    return runtime.inverseMass;
}

/** Current world-space inverse rotational inertia in 1/(kg·m²); null for an unbound body.
 * Writes into caller-owned out when supplied; otherwise returns a fresh matrix. */
export function getWorldInverseRotationalInertia(
    world: World,
    eid: number,
    out = { cx: { x: 0, y: 0, z: 0 }, cy: { x: 0, y: 0, z: 0 }, cz: { x: 0, y: 0, z: 0 } },
) {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    return runtime.physicsWorld && body
        ? readSimInvInertiaWorld(runtime.physicsWorld, -body.index1, out)
        : null;
}

/** Current solver mass in kg, center in local meters and inertia in kg·m² about that center.
 * Returns null for a body the solver does not hold: one added or destroyed since the last fixed sync.
 * The returned record belongs to the caller. */
export function getMassData(world: World, eid: number) {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    return runtime.physicsWorld && body
        ? bodyGetMassData(runtime.physicsWorld, body.index1 - 1)
        : null;
}

/** Reads a touching contact from the most recently completed fixed physics step, including a
 * restored step. Call between physics steps, not from solver callbacks.
 * Returns null before first sync, after separation, for absent shapes or an absent
 * child. The returned A/B order is the solver's, independent of argument order; manifold normals
 * point from returned A toward B. `childIndex` is the compound child, or 0 for a non-compound pair.
 * The World owns the result and its nested records: the next successful read on this World
 * overwrites them. Copy explicitly to retain them. Records grow only at a new manifold/point
 * high-water mark; warmed reads allocate nothing while kernel memory stays the same size. */
export function getContactData(
    world: World,
    shapeA: number,
    shapeB: number,
    childIndex = 0,
): PhysicsContactData | null {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const a = runtime.shapes.get(shapeA);
    const b = runtime.shapes.get(shapeB);
    if (
        !state ||
        !a ||
        !b ||
        !world.has(shapeA, ShapeComponent) ||
        !world.has(shapeB, ShapeComponent)
    )
        return null;
    if (!Number.isInteger(childIndex) || childIndex < 0 || childIndex > 0x7fffffff) return null;
    const context = runtime.contactContext;
    if (!queryShapeEntities(world, runtime, a.index1 - 1, context) || context.shapeEid !== shapeA)
        return null;
    if (!queryShapeEntities(world, runtime, b.index1 - 1, context) || context.shapeEid !== shapeB)
        return null;
    const k = kernel(world);
    const pointer = k.contactQuery(state.worldId, a.index1 - 1, b.index1 - 1, childIndex) >>> 0;
    return pointer ? runtime.contactData.read(k, pointer, childIndex, state) : null;
}

/** Reads Box3D's b3Counters between steps, not from solver callbacks; returns null while locked
 * or before the simulation is initialized. Entity, graph and tree counts reflect the current
 * synchronized simulation; marked ECS authoring changes enter at the next fixed sync. Collision
 * statistics describe the most recent nonempty collide pass and task counts the most recent
 * executed step, or zero before that work first runs; diagnostics are not snapshot state.
 * Stack and arena measurements and the three TOI
 * iteration maxima are kernel lifetime high-water marks. Memory and task measurements describe this host, not native Box3D.
 * The World owns this record and both arrays: the next successful read overwrites them.
 * Copy explicitly to retain values. Warmed reads allocate nothing unless kernel memory grows. */
export function getWorldCounters(world: World): PhysicsWorldCounters | null {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (!state || state.locked) return null;
    return runtime.worldCounters.read(kernel(world), state.worldId);
}

export interface PhysicsSensorData {
    /** Borrowed visitor shape entities; only the first `count` entries are current. */
    shapes: number[];
    count: number;
}

/** Reads the sensor's current visitor shape entities in native order from the most recently
 * completed fixed physics step, including a restored step. Call between steps, not from solver
 * callbacks. Returns null for an unbound shape and zero visitors for a non-sensor.
 * The World owns the result and its shapes array: the next successful read on this World overwrites them.
 * Copy explicitly to retain it. Warmed reads allocate nothing below their visitor high-water mark. */
export function getSensorData(world: World, sensorShape: number): PhysicsSensorData | null {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const shape = runtime.shapes.get(sensorShape);
    if (!state || state.locked || !shape || !world.has(sensorShape, ShapeComponent)) return null;
    const context = runtime.contactContext;
    if (
        !queryShapeEntities(world, runtime, shape.index1 - 1, context) ||
        context.shapeEid !== sensorShape
    )
        return null;
    const index = shapeField(state, shape.index1 - 1, ShapeField.sensorIndex);
    const result = runtime.sensorData;
    let count = 0;
    if (index !== -1) {
        const k = kernel(world);
        for (let i = 0, n = k.sensorVisitorCount(state.worldId, index) >>> 0; i < n; i++) {
            const id = k.sensorVisitorWord(state.worldId, index, i, 0);
            const generation = k.sensorVisitorWord(state.worldId, index, i, 1);
            if (
                generation === liveShapeGeneration(state.shapeEntities, id) &&
                queryShapeEntities(world, runtime, id, context)
            )
                result.shapes[count++] = context.shapeEid;
        }
    }
    result.count = count;
    return result;
}

/** Immediately sets mass in kg, center in local meters and inertia in kg·m² about that center.
 * Adjusts and publishes linear velocity to preserve the origin's velocity when the center moves.
 * Ignored while the solver is locked or before the body's first fixed sync. Later shape mass
 * updates replace this override. Mass must be finite and nonnegative; center and inertia must
 * be finite and inertia must have a nonnegative determinant. */
export function setMassData(
    world: World,
    eid: number,
    data: NonNullable<ReturnType<typeof getMassData>>,
): void {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    if (!runtime.physicsWorld || !body || runtime.physicsWorld.locked) return;
    bodySetMassData(runtime.physicsWorld, body.index1 - 1, data);
    publishBodyVelocity(world, eid, runtime.physicsWorld, body);
}

/** Union of the body's current shape bounds in world meters, including Box3D's speculative margin.
 * A shape-less body returns its position.
 * Returns null for a body the solver does not hold: one added or destroyed since the last fixed sync.
 * The returned bounds belong to the caller. */
export function computeBodyAABB(world: World, eid: number) {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (!state || !body) return null;
    let shape = bodyField(state, body.index1 - 1, BodyField.headShapeId);
    const bounds = { lowerBound: { x: 0, y: 0, z: 0 }, upperBound: { x: 0, y: 0, z: 0 } };
    if (shape === -1) {
        const p = bodyGetTransform(state, body.index1 - 1, spawnTransform).p;
        Object.assign(bounds.lowerBound, p);
        Object.assign(bounds.upperBound, p);
        return bounds;
    }
    readShapeAabb(state, shape, bounds);
    const next = { lowerBound: { x: 0, y: 0, z: 0 }, upperBound: { x: 0, y: 0, z: 0 } };
    for (
        shape = shapeField(state, shape, ShapeField.nextShapeId);
        shape !== -1;
        shape = shapeField(state, shape, ShapeField.nextShapeId)
    ) {
        readShapeAabb(state, shape, next);
        for (const axis of ["x", "y", "z"] as const) {
            bounds.lowerBound[axis] = Math.min(bounds.lowerBound[axis], next.lowerBound[axis]);
            bounds.upperBound[axis] = Math.max(bounds.upperBound[axis], next.upperBound[axis]);
        }
    }
    return bounds;
}

/** Returns the solver's current awake state, or null for a body the solver does not hold: one added or destroyed since the last fixed sync. Use `Sleeping` for sleep state published at fixed synchronization. */
export function isAwake(world: World, eid: number): boolean | null {
    const runtime = runtimeFor(world);
    const body = boundBody(world, runtime, eid);
    return runtime.physicsWorld && body ? bodyIsAwake(runtime.physicsWorld, body.index1 - 1) : null;
}

/** Wakes a body and its island, or asks Box3D to put the whole island to sleep.
 * The island's linear velocities publish immediately. A body added since the last fixed sync ignores it and spawns with `Body.isAwake`. */
export function setAwake(world: World, eid: number, awake: boolean): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    const body = boundBody(world, runtime, eid);
    if (state && body) {
        bodySetAwake(state, body.index1 - 1, awake);
        if (!awake) publishBodyVelocities(world, runtime, state);
    }
}
export function physicsCounters(world: World): PhysicsCounters {
    return { ...runtimeFor(world).counters, hullsBuilt: kernelState(world).hullBuilds };
}

// The runtime's maps from entities to solver handles, as plain ids, so a restore rebinds them for its
// target World and the sync systems reconcile them against the live ECS on the next tick.
interface Bindings {
    creationOrder: number[];
    /** The authoring configuration paired with the captured solver settings. */
    worldDefinition: PhysicsWorldDefinitionConfig;
    /** eid, solver body index1, solver generation, EntityRef */
    bodies: number[];
    /** eid, solver shape index1, generation, body eid, EntityRef */
    shapes: number[];
    /** the last applied authored Shape definition, copied for reusable recovery images */
    shapeRecreationState: [number, Float64Array][];
    shapeRemovalMass: [number, boolean][];
    shapeDependencies: ReturnType<BodyDependencies["snapshot"]>;
    /** pending shape field candidates as [eid, field mask] pairs */
    shapeCandidates: [number, number][];
    constraints: ConstraintIds;
    /** pending sync words, copied so later marks cannot mutate the image */
    changed: Uint32Array | null;
    /** pending body field candidates as [eid, field mask] pairs */
    bodyCandidates: [number, number][];
    poseCandidates: [number, number][];
    full: boolean;
    /** geometry builds by registry id, re-paired with core's restored definitions */
    geometry: GeometryBuilds;
}

function warmWorld(runtime: PhysicsRuntime): WorldState {
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) throw new Error("physics: world is not warm");
    return physicsWorld;
}

function captureShapeRecreationStates(states: ShapeRecreationStates): [number, Float64Array][] {
    const captured: [number, Float64Array][] = [];
    for (let eid = 0; eid < states.captured.length; eid++) {
        const values = shapeRecreationState(states, eid);
        if (values) captured.push([eid, values]);
    }
    return captured;
}

function captureBodyCandidates(candidates: FieldCandidates): [number, number][] {
    const pending: [number, number][] = [];
    for (let i = 0; i < candidates.count; i++) {
        const eid = candidates.eids[i];
        if (eid !== 0) pending.push([eid, candidates.fieldMarks[eid]]);
    }
    return pending;
}

function captureBindings(world: World, runtime: PhysicsRuntime): Bindings {
    const bodies: number[] = [];
    for (const [eid, body] of runtime.bodies)
        bodies.push(eid, body.index1, body.generation, body.stamp);
    const shapes: number[] = [];
    for (const [eid, shape] of runtime.shapes)
        shapes.push(
            eid,
            shape.index1,
            shape.generation,
            runtime.shapeBodies.get(eid),
            runtime.shapeStamps.get(eid),
        );
    const order = world.resource(PhysicsCreationOrder);
    return {
        creationOrder: order.entries.slice(0, order.count),
        worldDefinition: copyPhysicsWorldDefinition(world.resource(PhysicsWorldDefinition)),
        bodies,
        shapes,
        shapeCandidates: captureBodyCandidates(runtime.shapeCandidates),
        shapeDependencies: runtime.shapeDependencies.snapshot(),
        shapeRemovalMass: Array.from(runtime.shapeRemovalMass),
        shapeRecreationState: captureShapeRecreationStates(runtime.shapeRecreationState),
        constraints: captureConstraints(runtime.constraints, warmWorld(runtime)),
        bodyCandidates: captureBodyCandidates(runtime.bodyCandidates),
        poseCandidates: captureBodyCandidates(runtime.poseCandidates),
        changed: runtime.anyChanged ? runtime.changed.slice() : null,
        full: runtime.full,
        geometry: captureGeometryBuilds(world),
    };
}

function restoreBindings(
    world: World,
    runtime: PhysicsRuntime,
    physicsWorld: WorldState,
    b: Bindings,
): void {
    Object.assign(
        world.resource(PhysicsWorldDefinition),
        copyPhysicsWorldDefinition(b.worldDefinition),
    );
    const order = world.resource(PhysicsCreationOrder);
    order.entries = b.creationOrder.slice();
    order.count = order.entries.length;
    const state = physicsWorld;
    // The restored ECS already holds the image's markers, and these eids may name other entities in it.
    for (const eid of runtime.attachedShapes.keys()) {
        releaseTransformPose(world, eid);
        resetInterpolation(world, eid);
    }
    runtime.attachedShapes.clear();
    runtime.sleepingAttachments.clear();
    for (const eid of runtime.bodies.keys()) releaseTransformPose(world, eid);
    runtime.bodies.clear();
    runtime.shapes.clear();
    runtime.shapeBodies.clear();
    if (runtime.physicsWorld) clearShapeEntities(runtime.physicsWorld.shapeEntities);
    runtime.shapeStamps.clear();
    clearShapeRecreationStates(runtime.shapeRecreationState);
    for (let i = 0; i < b.bodies.length; i += 4) {
        const eid = b.bodies[i];
        kernel(world).bodySetEntity(state.worldId, b.bodies[i + 1] - 1, eid);
        claimTransformPose(world, eid);
        runtime.bodies.set(eid, {
            index1: b.bodies[i + 1],
            world0: state.worldId,
            generation: b.bodies[i + 2],
            stamp: b.bodies[i + 3] as EntityRef,
        });
    }
    for (let i = 0; i < b.shapes.length; i += 5) {
        const eid = b.shapes[i];
        const shape: EntityId = {
            index1: b.shapes[i + 1],
            world0: state.worldId,
            generation: b.shapes[i + 2],
        };
        runtime.shapes.set(eid, shape);
        const body = b.shapes[i + 3];
        runtime.shapeBodies.set(eid, body);
        const stamp = b.shapes[i + 4] as EntityRef;
        // The image may hold a shape whose entity, or its body's, was destroyed or reused before the next sync.
        if (eid !== body && world.resolve(stamp) === eid)
            recordAttachedShape(world, runtime, eid, body);
        runtime.shapeStamps.set(eid, stamp);
        bindShapeEntity(
            state.shapeEntities,
            shape.index1 - 1,
            shape.generation,
            stamp,
            runtime.bodies.get(body)!.stamp,
        );
    }
    runtime.shapeRemovalMass.clear();
    for (const [eid, updateMass] of b.shapeRemovalMass)
        runtime.shapeRemovalMass.set(eid, updateMass);
    for (const [eid, values] of b.shapeRecreationState)
        restoreShapeRecreationState(runtime.shapeRecreationState, eid, values);
    runtime.shapeDependencies.restore(b.shapeDependencies);
    restoreConstraints(runtime.constraints, b.constraints, physicsWorld);
    restoreGeometryBuilds(world, b.geometry);
    clearFieldCandidates(runtime.bodyCandidates);
    for (const [eid, fieldMask] of b.bodyCandidates) {
        markFieldCandidate(runtime.bodyCandidates, eid);
        runtime.bodyCandidates.fieldMarks[eid] = fieldMask;
    }
    clearFieldCandidates(runtime.poseCandidates);
    for (const [eid, fieldMask] of b.poseCandidates) {
        markFieldCandidate(runtime.poseCandidates, eid);
        runtime.poseCandidates.fieldMarks[eid] = fieldMask;
    }
    clearFieldCandidates(runtime.shapeCandidates);
    for (const [eid, fieldMask] of b.shapeCandidates) {
        markFieldCandidate(runtime.shapeCandidates, eid);
        runtime.shapeCandidates.fieldMarks[eid] = fieldMask;
    }
    runtime.warnedBodyFields.clear();
    if (b.changed) {
        if (b.changed.length > runtime.changed.length) {
            const grown = new Uint32Array(Math.max(b.changed.length, runtime.changed.length * 2));
            grown.set(runtime.changed);
            runtime.changed = grown;
        }
        for (let w = 0; w < b.changed.length; w++) {
            const bits = b.changed[w];
            if (bits === 0) continue;
            runtime.changed[w] |= bits;
            runtime.anyChanged = true;
        }
    }
    runtime.full = b.full;
}

function solverWorldDefinition(def: PhysicsWorldDefinitionConfig): Partial<WorldDef> {
    return {
        gravity: def.gravity,
        restitutionThreshold: def.restitutionThreshold,
        restitutionIterations: def.restitutionIterations,
        enableRestitutionPropagation: def.enableRestitutionPropagation,
        hitEventThreshold: def.hitEventThreshold,
        contactHertz: def.contactHertz,
        contactDampingRatio: def.contactDampingRatio,
        contactSpeed: def.contactSpeed,
        maximumLinearSpeed: def.maximumLinearSpeed,
        isotropicInertiaTolerance: def.isotropicInertiaTolerance,
        enableSleep: def.enableSleep,
        enableContinuous: def.enableContinuous,
        capacity: def.capacity,
    };
}

function syncWorldDefinition(state: WorldState, definition: PhysicsWorldDefinitionConfig): void {
    const gravity = definition.gravity;
    if (
        state.gravity.x !== f32(gravity.x) ||
        state.gravity.y !== f32(gravity.y) ||
        state.gravity.z !== f32(gravity.z)
    )
        worldSetGravity(state, gravity);

    const restitutionThreshold = clamp(f32(definition.restitutionThreshold), 0, Infinity);
    if (state.restitutionThreshold !== restitutionThreshold)
        worldSetRestitutionThreshold(state, definition.restitutionThreshold);
    if (state.restitutionIterations !== clamp(definition.restitutionIterations | 0, 0, 63))
        worldSetRestitutionIterations(state, definition.restitutionIterations);
    if (state.enableRestitutionPropagation !== definition.enableRestitutionPropagation)
        worldEnableRestitutionPropagation(state, definition.enableRestitutionPropagation);
    const hitEventThreshold = clamp(f32(definition.hitEventThreshold), 0, Infinity);
    if (state.hitEventThreshold !== hitEventThreshold)
        worldSetHitEventThreshold(state, definition.hitEventThreshold);
    const contactHertz = clamp(f32(definition.contactHertz), 0, Infinity);
    const contactDampingRatio = clamp(f32(definition.contactDampingRatio), 0, Infinity);
    const contactSpeed = clamp(f32(definition.contactSpeed), 0, Infinity);
    if (
        state.contactHertz !== contactHertz ||
        state.contactDampingRatio !== contactDampingRatio ||
        state.contactSpeed !== contactSpeed
    )
        worldSetContactTuning(
            state,
            definition.contactHertz,
            definition.contactDampingRatio,
            definition.contactSpeed,
        );
    const recycleDistance = clamp(f32(definition.contactRecycleDistance), 0, Infinity);
    if (state.contactRecycleDistance !== recycleDistance)
        worldSetContactRecycleDistance(state, definition.contactRecycleDistance);
    const tolerance = f32(Math.max(0, Math.min(1, definition.isotropicInertiaTolerance)));
    if (worldGetIsotropicInertiaTolerance(state) !== tolerance)
        worldSetIsotropicInertiaTolerance(state, definition.isotropicInertiaTolerance);
    const maximumLinearSpeed = f32(definition.maximumLinearSpeed);
    if (state.maxLinearSpeed !== maximumLinearSpeed)
        worldSetMaximumLinearSpeed(state, definition.maximumLinearSpeed);
    if (state.enableSleep !== definition.enableSleep) {
        state.enableSleep = definition.enableSleep;
        if (!definition.enableSleep) {
            const count = solverSetCount(state);
            for (let set = SetType.FirstSleeping; set < count; set++)
                if (solverSetIndex(state, set) >= 0 && setBodyCount(state, set) > 0)
                    wakeSolverSet(state, set);
        }
    }
    if (state.enableContinuous !== definition.enableContinuous)
        state.enableContinuous = definition.enableContinuous;
    if (state.enableWarmStarting !== definition.enableWarmStarting)
        state.enableWarmStarting = definition.enableWarmStarting;
    if (state.enableSpeculative !== definition.enableSpeculative)
        state.enableSpeculative = definition.enableSpeculative;
    const k = kernel(state.ecsState);
    if (state.worldCustomFilterCallback !== definition.customFilterCallback) {
        state.worldCustomFilterCallback = definition.customFilterCallback;
        k.worldSetCustomFilterCallback(
            state.worldId,
            definition.customFilterCallback !== null || state.customFilterCallback !== null,
        );
    }
    if (state.worldPreSolveCallback !== definition.preSolveCallback) {
        state.worldPreSolveCallback = definition.preSolveCallback;
        k.worldSetPreSolveCallback(
            state.worldId,
            definition.preSolveCallback !== null || state.preSolveCallback !== null,
        );
    }
    if (state.worldFrictionCallback !== definition.frictionCallback)
        state.worldFrictionCallback = definition.frictionCallback;
    if (state.worldRestitutionCallback !== definition.restitutionCallback)
        state.worldRestitutionCallback = definition.restitutionCallback;
}

function capturePhysics(world: World): PhysicsSnapshot {
    const runtime = runtimeFor(world);
    collectFieldCandidates(world);
    return snapshotWorld(warmWorld(runtime), captureBindings(world, runtime));
}
function recoverPhysics(world: World, saved: PhysicsSnapshot): void {
    const runtime = runtimeFor(world);
    const physicsWorld = warmWorld(runtime);
    const bindings = snapshotBindings(saved) as Bindings | undefined;
    if (bindings === undefined) throw new Error("physics: recovery image has no bindings");
    restoreWorld(physicsWorld, saved);
    restoreBindings(world, runtime, physicsWorld, bindings);
    clearPhysicsEvents(world.resource(PhysicsEvents));
    // ECS poses were restored by World. Warning latches are presentation, counters and stale
    // scans are overwritten on each step; solver history and binding caches are the participant.
}
export function hashPhysics(world: World): bigint {
    return hashWorldState(warmWorld(runtimeFor(world)));
}

/** Copies the entities of the shape an event names at `lane` into `out`; false for a shape no entity carried. */
function eventShapeEntity(
    state: WorldState,
    k: ReturnType<typeof kernel>,
    kind: number,
    eventIndex: number,
    lane: number,
    out: ShapeEntity,
): boolean {
    const id = k.eventWord(state.worldId, kind, eventIndex, lane) - 1;
    const generation = k.eventWord(state.worldId, kind, eventIndex, lane + 1) >>> 16;
    return id >= 0 && shapeEntityAt(state.shapeEntities, id, generation, out);
}
const eventShapeA: ShapeEntity = { shape: 0 as EntityRef, body: 0 as EntityRef };
const eventShapeB: ShapeEntity = { shape: 0 as EntityRef, body: 0 as EntityRef };

function sensorRecordAt(
    list: PhysicsEventRecords<PhysicsSensorEvent>,
    index: number,
): PhysicsSensorEvent {
    return (list.records[index] ??= {
        sensorShape: 0 as EntityRef,
        sensorBody: 0 as EntityRef,
        visitorShape: 0 as EntityRef,
        visitorBody: 0 as EntityRef,
    });
}

function contactRecordAt(
    list: PhysicsEventRecords<PhysicsContactEvent>,
    index: number,
): PhysicsContactEvent {
    return (list.records[index] ??= {
        shapeA: 0 as EntityRef,
        bodyA: 0 as EntityRef,
        shapeB: 0 as EntityRef,
        bodyB: 0 as EntityRef,
        childIndex: 0,
        normalImpulse: 0,
    });
}

function hitRecordAt(
    runtime: PhysicsRuntime,
    list: PhysicsEventRecords<PhysicsHitEvent>,
    index: number,
): PhysicsHitEvent {
    const existing = list.records[index];
    if (existing) return existing;
    if (runtime.hitMaterialWords.length < (index + 1) * 4) {
        const grown = new Uint32Array(runtime.hitMaterialWords.length * 2);
        grown.set(runtime.hitMaterialWords);
        runtime.hitMaterialWords = grown;
    }
    runtime.hitMaterialWords.fill(0, index * 4, index * 4 + 4);
    return (list.records[index] = {
        shapeA: 0 as EntityRef,
        bodyA: 0 as EntityRef,
        shapeB: 0 as EntityRef,
        bodyB: 0 as EntityRef,
        point: { x: 0, y: 0, z: 0 },
        normal: { x: 0, y: 0, z: 0 },
        approachSpeed: 0,
        userMaterialIdA: 0n,
        userMaterialIdB: 0n,
    });
}

// the 64-bit id from its u32 words, reusing `current` while the record's memoized words match
function materialId(words: Uint32Array, at: number, low: number, high: number, current: bigint) {
    if (words[at] === low && words[at + 1] === high) return current;
    words[at] = low;
    words[at + 1] = high;
    return BigInt(low) | (BigInt(high) << 32n);
}

function jointRecordAt(
    list: PhysicsEventRecords<PhysicsJointEvent>,
    index: number,
): PhysicsJointEvent {
    return (list.records[index] ??= { joint: 0 as EntityRef });
}

function fillSensorRecords(
    state: WorldState,
    list: PhysicsEventRecords<PhysicsSensorEvent>,
    kind: number,
): void {
    const k = kernel(state.ecsState);
    const count = eventCount(state, kind);
    let written = 0;
    for (let i = 0; i < count; i++) {
        const sensor = eventShapeA;
        const visitor = eventShapeB;
        if (
            !eventShapeEntity(state, k, kind, i, 0, sensor) ||
            !eventShapeEntity(state, k, kind, i, 2, visitor)
        )
            continue;
        const record = sensorRecordAt(list, written++);
        record.sensorShape = sensor.shape;
        record.sensorBody = sensor.body;
        record.visitorShape = visitor.shape;
        record.visitorBody = visitor.body;
    }
    list.count = written;
}

function fillContactRecords(
    state: WorldState,
    list: PhysicsEventRecords<PhysicsContactEvent>,
    kind: number,
): void {
    const k = kernel(state.ecsState);
    const count = eventCount(state, kind);
    let written = 0;
    for (let i = 0; i < count; i++) {
        const a = eventShapeA;
        const b = eventShapeB;
        if (
            !eventShapeEntity(state, k, kind, i, 0, a) ||
            !eventShapeEntity(state, k, kind, i, 2, b)
        )
            continue;
        const record = contactRecordAt(list, written++);
        record.shapeA = a.shape;
        record.bodyA = a.body;
        record.shapeB = b.shape;
        record.bodyB = b.body;
        record.childIndex = k.eventChildIndex(state.worldId, kind, i);
        record.normalImpulse =
            kind === EventKind.ContactBegin ? k.eventFloat(state.worldId, kind, i, 7) : 0;
    }
    list.count = written;
}

function fillHitRecords(
    runtime: PhysicsRuntime,
    state: WorldState,
    list: PhysicsEventRecords<PhysicsHitEvent>,
): void {
    const k = kernel(state.ecsState);
    const kind = EventKind.ContactHit;
    const count = eventCount(state, kind);
    let written = 0;
    for (let i = 0; i < count; i++) {
        const a = eventShapeA;
        const b = eventShapeB;
        if (
            !eventShapeEntity(state, k, kind, i, 0, a) ||
            !eventShapeEntity(state, k, kind, i, 2, b)
        )
            continue;
        const at = written * 4;
        const record = hitRecordAt(runtime, list, written++);
        record.shapeA = a.shape;
        record.bodyA = a.body;
        record.shapeB = b.shape;
        record.bodyB = b.body;
        record.point.x = k.eventFloat(state.worldId, kind, i, 7);
        record.point.y = k.eventFloat(state.worldId, kind, i, 8);
        record.point.z = k.eventFloat(state.worldId, kind, i, 9);
        record.normal.x = k.eventFloat(state.worldId, kind, i, 10);
        record.normal.y = k.eventFloat(state.worldId, kind, i, 11);
        record.normal.z = k.eventFloat(state.worldId, kind, i, 12);
        record.approachSpeed = k.eventFloat(state.worldId, kind, i, 13);
        const words = runtime.hitMaterialWords;
        record.userMaterialIdA = materialId(
            words,
            at,
            k.eventWord(state.worldId, kind, i, 14) >>> 0,
            k.eventWord(state.worldId, kind, i, 15) >>> 0,
            record.userMaterialIdA,
        );
        record.userMaterialIdB = materialId(
            words,
            at + 2,
            k.eventWord(state.worldId, kind, i, 16) >>> 0,
            k.eventWord(state.worldId, kind, i, 17) >>> 0,
            record.userMaterialIdB,
        );
    }
    list.count = written;
}

function fillJointRecords(
    world: World,
    state: WorldState,
    list: PhysicsEventRecords<PhysicsJointEvent>,
): void {
    const count = eventCount(state, EventKind.Joint);
    if (count !== 0) readJointEventUserData(state);
    const bindings = jointBindings(world);
    let written = 0;
    for (let i = 0; i < count; i++) {
        const reference = state.jointEventUserData[i];
        if (typeof reference !== "number" || !Number.isSafeInteger(reference) || reference < 0)
            continue;
        const eid = world.resolve(reference as EntityRef);
        if (eid === 0 && reference < 2 ** 32) continue;
        let isJoint = eid === 0;
        for (let j = 0; eid !== 0 && j < bindings.length; j++)
            if (world.has(eid, bindings[j].component)) {
                isJoint = true;
                break;
            }
        if (isJoint) jointRecordAt(list, written++).joint = reference as EntityRef;
    }
    list.count = written;
}

function rebuildPhysicsEvents(world: World, runtime: PhysicsRuntime): void {
    const state = runtime.physicsWorld!;
    const events = world.resource(PhysicsEvents);
    fillSensorRecords(state, events.sensorBegin, EventKind.SensorBegin);
    fillSensorRecords(state, events.sensorEnd, EventKind.SensorEnd);
    fillContactRecords(state, events.contactBegin, EventKind.ContactBegin);
    fillContactRecords(state, events.contactEnd, EventKind.ContactEnd);
    fillHitRecords(runtime, state, events.contactHit);
    fillJointRecords(world, state, events.joints);
    pruneShapeEntities(state.shapeEntities);
}

/** @internal Applies a marked teleport before a pose producer consumes the body's pose. */
export function applyTransformPose(world: World, eid: number): void {
    const runtime = runtimeFor(world);
    const state = runtime.physicsWorld;
    if (!state) return;
    const pose = world.storage(Transform);
    applyPose(
        world,
        runtime,
        state,
        world.fieldStorage(Transform, "translation").dirty,
        world.fieldStorage(Transform, "rotation").dirty,
        pose.translation.column,
        pose.rotation.column,
        eid,
        state.bodyStore.memoryF,
    );
}

function applyPose(
    world: World,
    runtime: PhysicsRuntime,
    state: WorldState,
    positions: Uint32Array,
    rotations: Uint32Array,
    p: TypedArray,
    q: TypedArray,
    eid: number,
    memory: Float32Array,
): boolean {
    if (
        ((positions[eid >>> 5] | rotations[eid >>> 5]) & (1 << (eid & 31))) === 0 &&
        !runtime.poseCandidates.fieldMarks[eid]
    )
        return false;
    const body = runtime.bodies.get(eid);
    if (!body) return false;
    const current = readSimTransform(state, -body.index1, spawnTransform, memory);
    const offset = eid * 4;
    if (
        Object.is(p[offset], current.p.x) &&
        Object.is(p[offset + 1], current.p.y) &&
        Object.is(p[offset + 2], current.p.z) &&
        Object.is(q[offset], current.q.v.x) &&
        Object.is(q[offset + 1], current.q.v.y) &&
        Object.is(q[offset + 2], current.q.v.z) &&
        Object.is(q[offset + 3], current.q.s)
    )
        return false;
    statePos.x = p[offset];
    statePos.y = p[offset + 1];
    statePos.z = p[offset + 2];
    stateQuat.v.x = q[offset];
    stateQuat.v.y = q[offset + 1];
    stateQuat.v.z = q[offset + 2];
    stateQuat.s = q[offset + 3];
    bodySetTransform(state, body.index1 - 1, statePos, stateQuat);
    const global = world.storage(GlobalTransform);
    global.translation.set(eid, statePos.x, statePos.y, statePos.z);
    global.rotation.set(eid, stateQuat.v.x, stateQuat.v.y, stateQuat.v.z, stateQuat.s);
    return true;
}

function capturePoseCandidates(world: World, runtime: PhysicsRuntime): void {
    const translation = world.fieldStorage(Transform, "translation");
    const rotation = world.fieldStorage(Transform, "rotation");
    const positions = translation.dirty;
    const rotations = rotation.dirty;
    const positionTicks = translation.changeTicks;
    const rotationTicks = rotation.changeTicks;
    const candidates = runtime.poseCandidates;
    const since = candidates.lastRun;
    candidates.lastRun = world.incrementChangeTick();
    if (translation.changeTick <= since && rotation.changeTick <= since) return;
    const words = Math.max(positions.length, rotations.length);
    for (let word = 0; word < words; word++) {
        let bits =
            ((positionTicks[word] ?? 0) > since ? positions[word] : 0) |
            ((rotationTicks[word] ?? 0) > since ? rotations[word] : 0);
        while (bits !== 0) {
            const mask = bits & -bits;
            bits ^= mask;
            const eid = (word << 5) | (31 - Math.clz32(mask));
            if (runtime.bodies.has(eid)) markFieldCandidate(candidates, eid, 0);
        }
    }
}

function applyTransformPoses(world: World, runtime: PhysicsRuntime): void {
    capturePoseCandidates(world, runtime);
    const candidates = runtime.poseCandidates;
    sortFieldCandidates(candidates);
    const state = runtime.physicsWorld;
    if (state) {
        const positions = world.fieldStorage(Transform, "translation").dirty;
        const rotations = world.fieldStorage(Transform, "rotation").dirty;
        const pose = world.storage(Transform);
        const p = pose.translation.column;
        const q = pose.rotation.column;
        // A teleport can allocate, so it ends the held memory view.
        let memory = state.bodyStore.memoryF;
        for (let i = 0; i < candidates.count; i++)
            if (
                applyPose(
                    world,
                    runtime,
                    state,
                    positions,
                    rotations,
                    p,
                    q,
                    candidates.eids[i],
                    memory,
                )
            )
                memory = state.bodyStore.memoryF;
    }
    clearFieldCandidates(candidates);
}

/**
 * Synchronizes pending authoring, solves once for `timeStep` seconds with `subStepCount`
 * substeps, and publishes placement, velocity and this call's events (replacing prior events).
 * Callable only in the fixed group. Does not advance the world's tick clock.
 * Disable `PhysicsWorldDefinition.enableAutomaticStep` to own solve ordering. This does not
 * transfer the automatic step's ordering: SyncPhysicsWorldDefinitionSystem, SyncPhysicsSystem,
 * SyncPhysicsConstraintsSystem and CharacterPlugin's MoveCharactersSystem precede StepPhysicsSystem.
 * Put the calling fixed system `after: [StepPhysicsSystem]` to run after those producers.
 * Refuses a locked solver, a non-finite or negative timestep, or a non-positive integer substep count.
 */
export function stepPhysics(world: World, timeStep: number, subStepCount: number): void {
    if (world.currentSystemGroup !== "fixed")
        throw new Error("stepPhysics requires a system in the fixed group");
    if (!Number.isFinite(timeStep) || timeStep < 0)
        throw new Error("stepPhysics requires a finite non-negative timeStep");
    if (!Number.isSafeInteger(subStepCount) || subStepCount <= 0)
        throw new Error("stepPhysics requires a positive integer subStepCount");
    if (runtimeFor(world).physicsWorld?.locked)
        throw new Error("stepPhysics refuses a locked solver");
    SyncPhysicsWorldDefinitionSystem.update!(world);
    SyncPhysicsSystem.update!(world);
    SyncPhysicsConstraintsSystem.update!(world);
    solvePhysics(world, timeStep, subStepCount);
}

function solvePhysics(world: World, timeStep: number, subStepCount: number): void {
    const runtime = runtimeFor(world);
    const physicsWorld = runtime.physicsWorld;
    if (!physicsWorld) return;
    applyTransformPoses(world, runtime);
    stepWorld(physicsWorld, timeStep, subStepCount);
    rebuildPhysicsEvents(world, runtime);
    const record = world.recordSink;
    if (record) {
        readStepProfile(physicsWorld);
        const profile = physicsWorld.profile;
        const measurement = world.resource(phaseMeasurement);
        const caller = world.currentSystem!;
        const namesByCaller = world.resource(phaseNames);
        let names = namesByCaller.get(caller);
        if (!names) {
            names = phaseFields.map((field) => `${caller}/${field}`);
            namesByCaller.set(caller, names);
        }
        sampleDiagnosticTime(measurement);
        for (let i = 0; i < phaseFields.length; i++) {
            const ms = profile[phaseFields[i]];
            if (ms !== 0) {
                measurement[1] = ms;
                record(names[i], measurement);
            }
        }
    }
    runtime.counters.bytesUploaded = 0;
    const global = world.storage(GlobalTransform);
    const rows = physicsWorld.bodyStore.movedRows();
    global.translation.writeEncoded(rows.eids, rows.pos);
    global.rotation.writeEncoded(rows.eids, rows.quat);
    global.linearVelocity.writeEncoded(rows.eids, rows.vel);
    const pose = world.storage(Transform);
    const candidates = runtime.poseCandidates;
    // A solver callback can write a Transform the next capture must still read.
    const unread =
        world.fieldStorage(Transform, "translation").changeTick > candidates.lastRun ||
        world.fieldStorage(Transform, "rotation").changeTick > candidates.lastRun;
    pose.translation.writeEncoded(rows.eids, rows.pos);
    pose.rotation.writeEncoded(rows.eids, rows.quat);
    // These poses came from the solver, so the next capture need not compare them with it.
    if (!unread) candidates.lastRun = world.incrementChangeTick();
    publishSleeping(world, runtime);
    publishAttachedShapes(world);
}

function bodySleeping(world: World, runtime: PhysicsRuntime, eid: number): boolean {
    const body = boundBody(world, runtime, eid);
    const state = runtime.physicsWorld;
    if (!body || !state) return false;
    return bodyField(state, body.index1 - 1, BodyField.setIndex) >= SetType.FirstSleeping;
}

function publishBodySleeping(world: World, runtime: PhysicsRuntime, eid: number): void {
    const sleeping = bodySleeping(world, runtime, eid);
    // A shape attached elsewhere shows the body it is attached to, not its own.
    if (!runtime.attachedShapes.has(eid)) publishSleepMarker(world, eid, sleeping);
    const shapes = runtime.sleepingAttachments.get(eid);
    if (shapes) for (const shape of shapes) publishSleepMarker(world, shape, sleeping);
}

function publishSleeping(world: World, runtime: PhysicsRuntime): void {
    const state = runtime.physicsWorld;
    if (!state) return;
    const k = kernel(world);
    for (
        let eid = k.bodySleepChange(state.worldId);
        eid !== -1;
        eid = k.bodySleepChange(state.worldId)
    )
        publishBodySleeping(world, runtime, eid);
}

function publishSleepMarker(world: World, eid: number, sleeping: boolean): void {
    if (sleeping && !world.has(eid, Sleeping)) world.add(eid, Sleeping);
    else if (!sleeping && world.has(eid, Sleeping)) world.remove(eid, Sleeping);
}

function bindAttachedShape(world: World, runtime: PhysicsRuntime, eid: number, body: number): void {
    if (runtime.attachedShapes.get(eid) === body) return;
    releaseAttachedShape(world, runtime, eid);
    publishSleepMarker(world, eid, bodySleeping(world, runtime, body));
    if (!world.has(eid, GlobalTransform)) world.add(eid, GlobalTransform);
    recordAttachedShape(world, runtime, eid, body);
}

/** Records an attachment whose published components are already in place. */
function recordAttachedShape(
    world: World,
    runtime: PhysicsRuntime,
    eid: number,
    body: number,
): void {
    runtime.attachedShapes.set(eid, body);
    let shapes = runtime.sleepingAttachments.get(body);
    if (!shapes) runtime.sleepingAttachments.set(body, (shapes = new Set()));
    shapes.add(eid);
    claimTransformPose(world, eid, { scale: true });
    resetInterpolation(world, eid);
}

function releaseAttachedShape(world: World, runtime: PhysicsRuntime, eid: number): void {
    const body = runtime.attachedShapes.get(eid);
    if (body === undefined) return;
    runtime.attachedShapes.delete(eid);
    const shapes = runtime.sleepingAttachments.get(body)!;
    shapes.delete(eid);
    if (!shapes.size) runtime.sleepingAttachments.delete(body);
    if (world.exists(eid)) publishSleepMarker(world, eid, bodySleeping(world, runtime, eid));
    releaseTransformPose(world, eid);
    const own = boundBody(world, runtime, eid);
    if (own && runtime.physicsWorld) {
        claimTransformPose(world, eid);
        seedGlobalTransform(world, eid, runtime.physicsWorld, own);
    }
    resetInterpolation(world, eid);
}

// Keyed by attached shape eid at binding time; publication never scans all shapes.
function publishAttachedShapes(world: World): void {
    const runtime = runtimeFor(world);
    runtime.attachedShapes.forEach(publishAttachedShape, world);
}

function copyAttachedField(
    field: ComponentStorage<typeof GlobalTransform>["translation"],
    eid: number,
    body: number,
    column = field.column,
): void {
    const source = body * 4;
    field.set(eid, column[source], column[source + 1], column[source + 2], column[source + 3]);
}

function publishAttachedShape(this: World, body: number, eid: number): void {
    const global = this.storage(GlobalTransform);
    copyAttachedField(global.translation, eid, body);
    copyAttachedField(global.rotation, eid, body);
    // A body bound this tick may not have its own scale derived yet.
    copyAttachedField(global.scale, eid, body, this.storage(Transform).scale.column);
    copyAttachedField(global.linearVelocity, eid, body);
    const discontinuities = this.resource(TransformRuntime).discontinuities;
    if (discontinuities[body >>> 5] & (1 << (body & 31))) resetInterpolation(this, eid);
}

/** Ordering anchor for producers that move bodies before the automatic solve. */
export const StepPhysicsSystem: System = {
    name: "step",
    group: "fixed",
    update(world) {
        const definition = world.resource(PhysicsWorldDefinition);
        if (definition.enableAutomaticStep)
            solvePhysics(world, fixedDeltaTime, definition.subStepCount);
        else {
            applyTransformPoses(world, runtimeFor(world));
            publishSleeping(world, runtimeFor(world));
            publishAttachedShapes(world);
        }
    },
};

/** Uploads authored constraints on change, before this tick's physics step. */
export const SyncPhysicsConstraintsSystem: System = {
    name: "constraints",
    group: "fixed",
    before: [StepPhysicsSystem],
    update(world) {
        const runtime = runtimeFor(world);
        const physicsWorld = runtime.physicsWorld;
        if (!physicsWorld) return;
        const bindings = jointBindings(world);
        if (runtime.jointsQueued)
            captureFieldCandidates(world, runtime.constraints.candidates, bindings);
        else queueJoints(world, runtime);
        syncJoints(runtime.constraints, physicsWorld, runtime.bodies, world, bindings);
    },
};

/** Latches every field mark physics reads into its candidate queues before a clear point. */
function collectFieldCandidates(world: World): void {
    const runtime = runtimeFor(world);
    collectBodyCandidates(world, runtime);
    captureFieldCandidates(world, runtime.constraints.candidates, jointBindings(world));
}

function collectBodyCandidates(world: World, runtime: PhysicsRuntime): void {
    capturePoseCandidates(world, runtime);
    captureScaleCandidates(world, runtime);
    captureFieldCandidate(world, runtime.bodyCandidates, bodyBinding(world));
    captureFieldCandidate(world, runtime.shapeCandidates, shapeBinding(world));
}

function queueJoints(world: World, runtime: PhysicsRuntime): void {
    const { candidates } = runtime.constraints;
    captureFieldCandidates(world, candidates, jointBindings(world));
    for (let i = 0; i < candidates.length; i++) sortFieldCandidates(candidates[i]);
}

/** Captures fixed writes before CPU-only World.tick clears field marks on return. */
export const CollectFixedPhysicsFieldCandidatesSystem: System = {
    name: "fixed-physics-field-candidates",
    group: "fixed",
    boundary: "after",
    update: collectFieldCandidates,
};

/** Captures authored field marks before the frame's clearChanges point. */
export const CollectPhysicsFieldCandidatesSystem: System = {
    name: "physics-field-candidates",
    group: "simulation",
    boundary: "after",
    update: collectFieldCandidates,
};

/** Captures draw writes before CPU-only World.step clears frame marks on return. */
export const CollectDrawPhysicsFieldCandidatesSystem: System = {
    name: "draw-physics-field-candidates",
    group: "draw",
    boundary: "after",
    update: collectFieldCandidates,
};

// Retain query terms to avoid steady-sync allocations.
const BODY_TERMS = [Body];

// Only the first count eids are live; retain the array's high-water capacity between scans.
interface StaleScan {
    world: World | null;
    eids: number[];
    count: number;
}

// the sync's map walk, given its scan as `this`, so a steady sync mints no iterator.
function collectStale(this: StaleScan, _body: unknown, eid: number): void {
    if (!this.world!.has(eid, Body)) this.eids[this.count++] = eid;
}

// New memberships reach this in authoring order, before the field reconciliation.
function visitBody(
    world: World,
    runtime: PhysicsRuntime,
    physicsWorld: WorldState,
    eid: number,
): void {
    const stamp = world.ref(eid);
    const bound = runtime.bodies.get(eid);
    if (bound) {
        if (world.resolve(bound.stamp)) {
            claimTransformPose(world, eid);
            return;
        }
        forget(world, runtime, eid); // recycled to a new Body in one update
    }
    const tb = marshalBody(world, physicsWorld, eid);
    kernel(world).bodySetEntity(tb.world0, tb.index1 - 1, eid);
    runtime.bodies.set(eid, {
        index1: tb.index1,
        world0: tb.world0,
        generation: tb.generation,
        stamp,
    });
    claimTransformPose(world, eid);
    dropFieldCandidate(runtime.bodyCandidates, eid);
    seedGlobalTransform(world, eid, physicsWorld, tb);
    publishBodySleeping(world, runtime, eid);
    resetInterpolation(world, eid);
    markBodyDependents(runtime, eid);
}

function removeShape(
    world: World,
    runtime: PhysicsRuntime,
    eid: number,
    updateBodyMass = runtime.shapeRemovalMass.get(eid) ?? true,
    preservePlacement = false,
): void {
    if (!preservePlacement) releaseAttachedShape(world, runtime, eid);
    runtime.shapeRemovalMass.delete(eid);
    const shape = runtime.shapes.get(eid);
    const state = runtime.physicsWorld;
    retireShape(runtime, shape);
    if (shape && state && shapeIsValid(state, shape))
        destroyShape(state, shape.index1 - 1, updateBodyMass);
    runtime.shapes.delete(eid);
    runtime.shapeBodies.delete(eid);
    runtime.shapeStamps.delete(eid);
    forgetShapeRecreationState(runtime.shapeRecreationState, eid);
    runtime.warnedShapes.delete(eid);
}

function markBodyDependents(runtime: PhysicsRuntime, body: number): void {
    const dependencies = runtime.shapeDependencies;
    for (let eid = dependencies.first(body); eid !== 0; eid = dependencies.following(eid))
        requeueFieldCandidate(runtime.shapeCandidates, eid);
    markBodyJointCandidates(runtime.constraints, body);
}

function warnShape(runtime: PhysicsRuntime, eid: number, error: unknown): void {
    if (error instanceof KernelAllocationError) throw error;
    if (runtime.warnedShapes.has(eid)) return;
    runtime.warnedShapes.add(eid);
    console.warn(`[physics] Shape ${eid} was not attached: ${String(error)}`);
}

/** Queues each attached shape whose body's marked Transform.scale differs from its built scale. */
function captureScaleCandidates(world: World, runtime: PhysicsRuntime): void {
    const candidates = runtime.shapeCandidates;
    const scale = world.fieldStorage(Transform, "scale");
    const scaleDirty = scale.dirty;
    const ticks = scale.changeTicks;
    const since = runtime.scaleRun;
    runtime.scaleRun = world.incrementChangeTick();
    if (scale.changeTick <= since) return;
    const dependencies = runtime.shapeDependencies;
    for (let word = 0; word < scaleDirty.length; word++) {
        if (ticks[word] <= since) continue;
        let bits = scaleDirty[word];
        while (bits !== 0) {
            const low = bits & -bits;
            bits ^= low;
            const body = (word << 5) | (31 - Math.clz32(low));
            for (let eid = dependencies.first(body); eid !== 0; eid = dependencies.following(eid)) {
                if (
                    runtime.shapeBodies.get(eid) === body &&
                    shapeBodyScaleChanged(world, body, runtime.shapeRecreationState, eid)
                )
                    markFieldCandidate(candidates, eid);
            }
        }
    }
}

function syncShapes(world: World, runtime: PhysicsRuntime): void {
    const state = runtime.physicsWorld;
    if (!state) return;
    const candidates = runtime.shapeCandidates;
    const binding = shapeBinding(world);
    const count = candidates.count;
    let pending = 0;
    for (let i = 0; i < count; i++) {
        const eid = candidates.eids[i];
        if (eid === 0) continue;
        runtime.counters.shapesVisited++;
        const mask = candidates.fieldMarks[eid];
        if (!world.has(eid, ShapeComponent)) {
            runtime.shapeDependencies.set(eid, 0);
            removeShape(world, runtime, eid);
            candidates.positions[eid] = 0;
            candidates.fieldMarks[eid] = 0;
            continue;
        }
        if (runtime.shapeRemovalMass.has(eid)) removeShape(world, runtime, eid);
        const updateBodyMass = binding.storage.updateBodyMass.column[eid] !== 0;
        const previousStamp = runtime.shapeStamps.get(eid) as EntityRef;
        if (previousStamp !== 0 && !world.resolve(previousStamp)) removeShape(world, runtime, eid);

        const rawBody = (binding.storage.body.column as Float64Array)[eid] as EntityRef;
        const bodyEid = rawBody === 0 ? eid : world.resolve(rawBody);
        runtime.shapeDependencies.set(eid, bodyEid);
        const boundBody = runtime.attachedShapes.get(eid) ?? runtime.shapeBodies.get(eid);
        if (boundBody !== 0 && boundBody !== bodyEid)
            removeShape(world, runtime, eid, updateBodyMass);
        if (!bodyEid) {
            removeShape(world, runtime, eid, updateBodyMass);
            warnShape(runtime, eid, new Error("body reference is no longer valid"));
            candidates.positions[eid] = 0;
            candidates.fieldMarks[eid] = 0;
            continue;
        }
        if (!world.has(bodyEid, Body)) {
            candidates.eids[pending] = eid;
            candidates.positions[eid] = ++pending;
            continue;
        }
        const body = runtime.bodies.get(bodyEid);
        if (!body || !world.resolve(body.stamp)) {
            candidates.eids[pending] = eid;
            candidates.positions[eid] = ++pending;
            continue;
        }

        let shape = runtime.shapes.get(eid);
        if (shape && !shapeIsValid(state, shape)) {
            removeShape(world, runtime, eid, updateBodyMass);
            shape = undefined;
        }
        if (shape) {
            try {
                shapeBodyScale(world, eid);
            } catch (error) {
                removeShape(world, runtime, eid, updateBodyMass);
                warnShape(runtime, eid, error);
                candidates.eids[pending] = eid;
                candidates.positions[eid] = ++pending;
                continue;
            }
            const scaleChanged = shapeBodyScaleChanged(
                world,
                bodyEid,
                runtime.shapeRecreationState,
                eid,
            );
            try {
                if (
                    shapeNeedsRecreation(
                        world,
                        binding,
                        eid,
                        mask,
                        runtime.shapeRecreationState,
                        shape,
                        state,
                        scaleChanged,
                    )
                ) {
                    // Kernel geometry changes do not change the placement producer.
                    removeShape(world, runtime, eid, updateBodyMass, true);
                    shape = undefined;
                } else {
                    syncShapeFields(world, state, binding, eid, mask, shape, scaleChanged);
                }
            } catch (error) {
                warnShape(runtime, eid, error);
                candidates.eids[pending] = eid;
                candidates.positions[eid] = ++pending;
                continue;
            }
        }
        if (!shape) {
            try {
                shape = marshalShape(world, state, body, eid);
                runtime.shapes.set(eid, shape);
                runtime.shapeBodies.set(eid, bodyEid);
                if (eid !== bodyEid) bindAttachedShape(world, runtime, eid, bodyEid);
                runtime.shapeStamps.set(eid, runtime.shapeStamps.get(eid) || world.ref(eid));
                runtime.warnedShapes.delete(eid);
            } catch (error) {
                // A refused replacement leaves nothing attached to inherit from.
                releaseAttachedShape(world, runtime, eid);
                warnShape(runtime, eid, error);
                candidates.eids[pending] = eid;
                candidates.positions[eid] = ++pending;
                continue;
            }
        }
        rememberShapeEntity(world, runtime, shape, eid, bodyEid);
        captureShapeRecreationState(world, binding, eid, runtime.shapeRecreationState);
        candidates.positions[eid] = 0;
        candidates.fieldMarks[eid] = 0;
    }
    candidates.count = pending;
    candidates.tombstones = 0;
}

function realizeMemberships(world: World, runtime: PhysicsRuntime): void {
    const journal = world.resource(PhysicsCreationOrder);
    const state = runtime.physicsWorld!;
    const bindings = jointBindings(world);
    const scratch = runtime.creationCandidates;
    for (let at = 0; at < journal.count; at += 4) {
        const component = journal.components[journal.entries[at]];
        let jointKind = -1;
        if (component !== Body && component !== ShapeComponent) {
            for (let i = 0; i < bindings.length; i++) {
                if (bindings[i].component === component) {
                    jointKind = i;
                    break;
                }
            }
        }
        const eid = journal.entries[at + 1];
        const reference = journal.entries[at + 2] as EntityRef;
        const present = journal.entries[at + 3] !== 0;
        if (!present) {
            if (component === Body) {
                if (runtime.bodies.has(eid)) {
                    forget(world, runtime, eid);
                }
            } else if (component === ShapeComponent) {
                runtime.shapeDependencies.set(eid, 0);
                removeShape(world, runtime, eid);
            } else removeAuthoredJoint(runtime.constraints, state, jointKind, eid);
            continue;
        }
        if (world.resolve(reference) !== eid) continue;
        if (component === Body) {
            if (world.has(eid, Body)) visitBody(world, runtime, state, eid);
        } else if (component === ShapeComponent) {
            if (!world.has(eid, ShapeComponent)) continue;
            const candidates = runtime.shapeCandidates;
            markFieldCandidate(candidates, eid);
            runtime.shapeCandidates = scratch;
            markFieldCandidate(scratch, eid);
            syncShapes(world, runtime);
            // A pending shape stays queued to retry; an attached one was created from every current field.
            const pending = scratch.count !== 0;
            clearFieldCandidates(scratch);
            runtime.shapeCandidates = candidates;
            if (!pending) dropFieldCandidate(candidates, eid);
        } else {
            const index = jointKind;
            if (!world.has(eid, bindings[index].component)) continue;
            const candidates = runtime.constraints.candidates[index];
            markFieldCandidate(candidates, eid);
            runtime.constraints.candidates[index] = scratch;
            markFieldCandidate(scratch, eid);
            syncJoints(runtime.constraints, state, runtime.bodies, world, bindings, index);
            runtime.constraints.candidates[index] = candidates;
        }
    }
    journal.count = 0;
}

/** Synchronizes authored bodies and shapes before constraint synchronization and the automatic solve. */
export const SyncPhysicsSystem: System = {
    name: "physics-sync",
    group: "fixed",
    before: [SyncPhysicsConstraintsSystem, StepPhysicsSystem],
    update(world: World) {
        const runtime = runtimeFor(world);
        const physicsWorld = runtime.physicsWorld;
        if (!physicsWorld) return;
        runtime.counters.shapesVisited = 0;
        // Latch poses before creation, so a body created from its Transform is not compared at the step.
        collectBodyCandidates(world, runtime);
        sortFieldCandidates(runtime.bodyCandidates);
        sortFieldCandidates(runtime.shapeCandidates);
        // A changed body appends its joints in join order, behind the edits already made.
        runtime.jointsQueued =
            runtime.full || runtime.anyChanged || world.resource(PhysicsCreationOrder).count !== 0;
        if (runtime.jointsQueued) queueJoints(world, runtime);
        realizeMemberships(world, runtime);
        let ended = false;
        if (runtime.full) {
            runtime.full = false;
            runtime.changed.fill(0);
            runtime.anyChanged = false;
            let bound = 0;
            for (const eid of world.query(BODY_TERMS)) {
                visitBody(world, runtime, physicsWorld, eid);
                if (runtime.bodies.has(eid)) bound++;
            }
            // every bound body was visited live, so none is stale
            ended = bound !== runtime.bodies.size;
        } else {
            if (runtime.anyChanged) {
                runtime.anyChanged = false;
                const changed = runtime.changed;
                for (let w = 0; w < changed.length; w++) {
                    let bits = changed[w];
                    if (bits === 0) continue;
                    changed[w] = 0;
                    while (bits !== 0) {
                        const low = bits & -bits;
                        bits ^= low;
                        const eid = (w << 5) | (31 - Math.clz32(low));
                        if (world.has(eid, Body)) {
                            visitBody(world, runtime, physicsWorld, eid);
                        } else if (runtime.bodies.has(eid)) ended = true;
                    }
                }
            }
        }
        if (ended) {
            const stale = runtime.stale;
            stale.world = world;
            stale.count = 0;
            runtime.bodies.forEach(collectStale, stale);
            stale.world = null;
            for (let i = 0; i < stale.count; i++) {
                const eid = stale.eids[i];
                forget(world, runtime, eid);
            }
        }
        syncBodyFields(
            physicsWorld,
            runtime.bodyCandidates,
            bodyBinding(world),
            runtime.bodies,
            runtime.warnedBodyFields,
        );
        syncShapes(world, runtime);
        clearFieldCandidates(runtime.bodyCandidates);
        runtime.counters.bodiesVisited = runtime.bodies.size;
    },
};

/** Applies retained world-definition candidates before this tick's solver step. */
export const SyncPhysicsWorldDefinitionSystem: System = {
    name: "world-definition",
    group: "fixed",
    before: [SyncPhysicsSystem],
    update(world) {
        const physicsWorld = runtimeFor(world).physicsWorld;
        if (physicsWorld) syncWorldDefinition(physicsWorld, world.resource(PhysicsWorldDefinition));
    },
};

/**
 * Opt-in rigid-body simulation; not in the default plugins. Steps the Rust/WASM kernel without
 * a GPU device, synchronizing core physics authoring and publishing placement and events.
 */
export const StandardPhysicsPlugin: Plugin = {
    name: "StandardPhysics",
    recovery(world) {
        const order = world.resource(PhysicsCreationOrder);
        order.components = PhysicsPlugin.components!.filter((component) => component !== Sleeping);
        for (let kind = 0; kind < order.components.length; kind++) {
            world.onDispose(
                world.observeMembership(order.components[kind], (eid, present) =>
                    recordPhysicsMembership(world, kind, eid, present),
                ),
            );
        }
        return {
            snapshot: () => capturePhysics(world),
            restore: (image: PhysicsSnapshot) => recoverPhysics(world, image),
        };
    },
    dependencies: [PhysicsPlugin],
    systems: [
        SyncPhysicsSystem,
        SyncPhysicsWorldDefinitionSystem,
        SyncPhysicsConstraintsSystem,
        StepPhysicsSystem,
        CollectFixedPhysicsFieldCandidatesSystem,
        CollectPhysicsFieldCandidatesSystem,
        CollectDrawPhysicsFieldCandidatesSystem,
    ],

    initialize(world) {
        const runtime = world.resource(physicsRuntimeKey);
        world.resource(PhysicsWorldDefinition);
        world.resource(PhysicsEvents);
        runtime.initialized = true;
        if (!runtime.observing) {
            runtime.observing = true;
            world.onDispose(
                world.observeMembership(Body, (eid, present) => {
                    if (!present && !runtime.attachedShapes.has(eid))
                        releaseTransformPose(world, eid);
                    markChanged(runtime, eid);
                }),
            );
            world.onDispose(
                world.observeMembership(ShapeComponent, (eid, present) => {
                    // Before the next sync: a reused eid is placed by its own Transform at once.
                    if (!present && runtime.attachedShapes.has(eid))
                        releaseTransformPose(world, eid);
                    if (!present && runtime.shapes.has(eid))
                        runtime.shapeRemovalMass.set(
                            eid,
                            world.storage(ShapeComponent).updateBodyMass.get(eid) !== 0,
                        );
                    markFieldCandidate(runtime.shapeCandidates, eid);
                }),
            );
            const bindings = jointBindings(world);
            for (const binding of bindings) {
                world.onDispose(
                    world.observeMembership(binding.component, (eid) =>
                        markFieldCandidate(runtime.constraints.candidates[binding.index], eid),
                    ),
                );
            }
        }
    },

    async warm(world) {
        const runtime = runtimeFor(world);
        const definition = world.resource(PhysicsWorldDefinition);
        await init(world, {
            threads: definition.workerCount,
            maximumMemory: definition.maximumMemory,
        });
        if (runtime.physicsWorld) destroyWorld(runtime.physicsWorld);
        const id = createWorld(world, {
            ...defaultWorldDef(),
            ...solverWorldDefinition(definition),
        });
        runtime.physicsWorld = getWorld(id)!;
        syncWorldDefinition(runtime.physicsWorld, definition);
        clearBodies(world, runtime);
        clearPhysicsEvents(world.resource(PhysicsEvents));
        reportStartup({ kind: "physics", threads: threads(world), artifact: artifact(world) });
    },

    dispose(world) {
        const runtime = runtimeFor(world);
        clearBodies(world, runtime);
        clearPhysicsEvents(world.resource(PhysicsEvents));
        if (runtime.physicsWorld) destroyWorld(runtime.physicsWorld);
        runtime.physicsWorld = null;
        void shutdown(world);
    },
};

const phaseMeasurement = { create: () => new Float64Array(2) };
const phaseFields = PROFILE_FIELDS.filter((field) => field !== "step");
const phaseNames = { create: () => new Map<string, string[]>() };
