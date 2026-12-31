import { assertQueryWorld, kernel } from "../kernel/kernel";
import type { WorldState } from "../world/world";
import { worldStateIsValid } from "../world/world";

/**
 * Reusable snapshot of a wasm-backed physics world. Caller-owned geometry identities remain opaque
 * metadata; restore uses the captured kernel images and does not deep-clone or re-author their values.
 */
export interface PhysicsSnapshot {
    /** Copied logical state. userData values retain identity; their id associations are copied. */
    readonly state: unknown;
    /** the detached bytes of this World's persistent kernel regions */
    readonly bytes: Uint8Array;
}

/** What belongs to the live World rather than to its simulation: its identity, its views and its scratch. */
type LiveField =
    | "ecsState"
    | "worldId"
    | "generation"
    | "bodyStore"
    | "shapeStore"
    | "manifoldStore"
    | "queryColumns"
    | "geometryUploadScratch";
type LogicalState = Omit<WorldState, LiveField>;
type SnapshotState = {
    world: LogicalState;
    syncCount: number;
    /** plain data an owner records beside the solver; {@link restore} ignores it */
    bindings?: unknown;
};

/** Copies plain records, arrays, maps and typed arrays; every other value keeps its identity. */
function copy<T>(value: T): T {
    if (value === null || typeof value !== "object") return value;
    if (ArrayBuffer.isView(value))
        return new (value.constructor as new (source: unknown) => unknown)(value) as T;
    if (value instanceof Map)
        return new Map(Array.from(value, ([key, item]) => [key, copy(item)])) as T;
    if (Array.isArray(value)) return value.map(copy) as T;
    const out = { ...value } as Record<string, unknown>;
    for (const key in out) out[key] = copy(out[key]);
    return out as T;
}

/** An independent copy of a world's logical state, holding callers' own values by identity. */
function copyLogical(state: LogicalState): LogicalState {
    const {
        ecsState,
        worldId,
        generation,
        bodyStore,
        shapeStore,
        manifoldStore,
        queryColumns,
        geometryUploadScratch,
        userData,
        bodyUserData,
        shapeUserData,
        jointUserData,
        jointEventUserData,
        geometryIdentityValues,
        ...plain
    } = state as WorldState;
    return {
        ...copy(plain),
        userData,
        bodyUserData: bodyUserData.slice(),
        shapeUserData: shapeUserData.slice(),
        jointUserData: jointUserData.slice(),
        jointEventUserData: jointEventUserData.slice(),
        geometryIdentityValues: new Map(geometryIdentityValues),
    };
}

/** Capture logical state and kernel regions, retaining opaque userData values, with an owner's plain
 * `bindings`. Refuses a stepping world or a sibling snapshot during a callback on the same kernel. */
export function snapshot(state: WorldState, bindings?: unknown): PhysicsSnapshot {
    if (state.locked) throw new Error("physics: cannot snapshot a world while it is stepping");
    assertQueryWorld(state.ecsState, state.worldId);
    const k = kernel(state.ecsState);
    const length = k.worldSnapshot(state.worldId) >>> 0;
    const pointer = k.worldSnapshotBuffer(length) >>> 0;
    return {
        state: {
            world: copyLogical(state),
            syncCount: state.bodyStore.syncCount,
            bindings,
        } satisfies SnapshotState,
        bytes: new Uint8Array(k.memory.buffer, pointer, length).slice(),
    };
}

/** @returns the `bindings` a snapshot was captured with, if any. */
export function snapshotBindings(snapshot: PhysicsSnapshot): unknown {
    return (snapshot.state as SnapshotState | null)?.bindings;
}

/** Restore into a live compatible World, preserving its identity and every sibling's state.
 * Refuses a stepping world or a sibling restore during a callback on the same kernel. */
export function restore(state: WorldState, snapshot: PhysicsSnapshot): void {
    if (
        snapshot === null ||
        typeof snapshot !== "object" ||
        !(snapshot.bytes instanceof Uint8Array) ||
        snapshot.state === null ||
        typeof snapshot.state !== "object"
    )
        throw new Error("physics: invalid world snapshot");
    if (!worldStateIsValid(state))
        throw new Error("physics: cannot restore a snapshot because its target World is not live");
    if (state.locked) throw new Error("physics: cannot restore a world while it is stepping");
    assertQueryWorld(state.ecsState, state.worldId);
    const { world, syncCount } = snapshot.state as SnapshotState;
    Object.assign(state, copyLogical(world));
    state.bodyStore.syncCount = syncCount;
    const k = kernel(state.ecsState);
    const pointer = k.worldSnapshotBuffer(snapshot.bytes.byteLength) >>> 0;
    new Uint8Array(k.memory.buffer, pointer, snapshot.bytes.byteLength).set(snapshot.bytes);
    k.worldRestore(state.worldId);
    k.worldSetCustomFilterCallback(
        state.worldId,
        state.customFilterCallback !== null || state.worldCustomFilterCallback !== null,
    );
    k.worldSetPreSolveCallback(
        state.worldId,
        state.preSolveCallback !== null || state.worldPreSolveCallback !== null,
    );
    state.manifoldStore.refreshViews();
}
