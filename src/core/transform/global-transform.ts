import type { Plugin } from "../../engine";
import {
    type ComponentStorage,
    component,
    type Resource,
    type System,
    vec3,
    vec4,
    type World,
} from "../../engine/ecs";
import { composeMat4 } from "../../engine/utils";

/** Derived fixed-tick world placement, never authored. Gameplay and physics read these
 * columns. Draw-time readers use readRenderGlobalTransform or composeRenderGlobalTransform
 * from core/rendering; GPU readers bind its globalTransformTable. */
export const GlobalTransform = component(
    "GlobalTransform",
    {
        translation: vec3,
        rotation: vec4,
        scale: vec3,
        linearVelocity: vec3,
    },
    {
        defaults: () => ({
            translation: [0, 0, 0],
            rotation: [0, 0, 0, 1],
            scale: [1, 1, 1],
            linearVelocity: [0, 0, 0],
        }),
    },
);
/** Authored world placement, derived into GlobalTransform by TransformPlugin. There is no hierarchy.
 * For a bound body, translation and rotation reach GlobalTransform through physics;
 * scale still derives from Transform and scales the body's shapes and rendered mesh alike.
 * A shape attached to another bound body instead inherits that body's entire placement. */
export const Transform = component(
    "Transform",
    { translation: vec3, rotation: vec4, scale: vec3 },
    {
        defaults: () => ({
            translation: [0, 0, 0],
            rotation: [0, 0, 0, 1],
            scale: [1, 1, 1],
        }),
        requires: [GlobalTransform],
    },
);
/** @internal Fixed placement accessors and discontinuity notifications, with no GPU state. */
export const TransformRuntime: Resource<{
    placement: ComponentStorage<typeof Transform>;
    global: ComponentStorage<typeof GlobalTransform>;
    discontinuities: Uint32Array;
    poseClaims: Uint32Array;
    scaleClaims: Set<number>;
    lastRun: number;
}> = {
    create(world) {
        return {
            placement: world.storage(Transform),
            global: world.storage(GlobalTransform),
            discontinuities: new Uint32Array(1),
            poseClaims: new Uint32Array(1),
            scaleClaims: new Set(),
            lastRun: 0,
        };
    },
};
/** @internal Assigns translation and rotation publication to a domain producer until
 * releaseTransformPose. With scale true, the producer also publishes scale; otherwise scale
 * continues to derive from Transform. A repeated claim retains any existing scale claim. */
export function claimTransformPose(
    world: World,
    eid: number,
    options: { scale?: boolean } = {},
): void {
    const runtime = world.resource(TransformRuntime);
    if (options.scale) runtime.scaleClaims.add(eid);
    const word = eid >>> 5;
    if (word >= runtime.poseClaims.length) {
        const next = new Uint32Array(Math.max(word + 1, runtime.poseClaims.length * 2));
        next.set(runtime.poseClaims);
        runtime.poseClaims = next;
    }
    runtime.poseClaims[word] |= 1 << (eid & 31);
}
/** @internal Returns pose publication to Transform derivation. */
export function releaseTransformPose(world: World, eid: number): void {
    const runtime = world.resource(TransformRuntime);
    runtime.scaleClaims.delete(eid);
    const claims = runtime.poseClaims;
    if (world.has(eid, Transform)) {
        runtime.placement.translation.markChanged(eid);
        runtime.placement.rotation.markChanged(eid);
        runtime.placement.scale.markChanged(eid);
    }
    const word = eid >>> 5;
    if (word < claims.length) claims[word] &= ~(1 << (eid & 31));
}
/** Marks a placement discontinuity, so a presentation reader discards interpolation across the change.
 * Requires TransformPlugin; an entity without derived placement has nothing to mark. */
export function resetInterpolation(world: World, eid: number): void {
    if (!world.has(eid, GlobalTransform)) return;
    const runtime = world.resource(TransformRuntime);
    const word = eid >>> 5;
    if (word >= runtime.discontinuities.length) {
        const next = new Uint32Array(Math.max(word + 1, runtime.discontinuities.length * 2));
        next.set(runtime.discontinuities);
        runtime.discontinuities = next;
    }
    runtime.discontinuities[word] |= 1 << (eid & 31);
}
/** @internal Derive marked Transform fields; claimed poses are left to their domain producer. */
export function deriveTransforms(world: World): void {
    const runtime = world.resource(TransformRuntime);
    const global = runtime.global,
        source = runtime.placement;
    const p = world.fieldStorage(Transform, "translation"),
        q = world.fieldStorage(Transform, "rotation"),
        s = world.fieldStorage(Transform, "scale"),
        gp = world.fieldStorage(GlobalTransform, "translation"),
        gq = world.fieldStorage(GlobalTransform, "rotation"),
        gs = world.fieldStorage(GlobalTransform, "scale");
    const since = runtime.lastRun;
    if (
        p.changeTick <= since &&
        q.changeTick <= since &&
        s.changeTick <= since &&
        gp.changeTick <= since &&
        gq.changeTick <= since &&
        gs.changeTick <= since
    )
        return;
    const spd = p.dirty,
        sqd = q.dirty,
        ssd = s.dirty;
    const pt = p.changeTicks,
        qt = q.changeTicks,
        st = s.changeTicks;
    const gpt = gp.changeTicks,
        gqt = gq.changeTicks,
        gst = gs.changeTicks;
    const pp = source.translation.column,
        pq = source.rotation.column,
        ps = source.scale.column;
    const op = global.translation.column,
        oq = global.rotation.column,
        os = global.scale.column;
    const words = Math.max(spd.length, sqd.length, ssd.length);
    for (let word = 0; word < words; word++) {
        if (
            !(
                pt[word] > since ||
                qt[word] > since ||
                st[word] > since ||
                gpt[word] > since ||
                gqt[word] > since ||
                gst[word] > since
            )
        )
            continue;
        const claims = word < runtime.poseClaims.length ? runtime.poseClaims[word] : 0;
        let bits = ((spd[word] | sqd[word]) & ~claims) | ssd[word];
        if (bits === 0) continue;
        while (bits !== 0) {
            const mask = bits & -bits;
            bits ^= mask;
            const eid = (word << 5) | (31 - Math.clz32(mask));
            if (!world.has(eid, Transform)) continue;
            // Attaching a registered Transform reserves this row in every GlobalTransform column,
            // so publishing this row cannot grow a column.
            const offset = eid * 4;
            const claimed = (claims & mask) !== 0;
            const scaleClaimed = runtime.scaleClaims.has(eid);
            let posChanged = false,
                quatChanged = false,
                scaleChanged = false;
            for (let lane = 0; lane < 4; lane++) {
                const j = offset + lane;
                if (!claimed && !Object.is(op[j], pp[j])) {
                    op[j] = pp[j];
                    posChanged = true;
                }
                if (!claimed && !Object.is(oq[j], pq[j])) {
                    oq[j] = pq[j];
                    quatChanged = true;
                }
                if (!scaleClaimed && !Object.is(os[j], ps[j])) {
                    os[j] = ps[j];
                    scaleChanged = true;
                }
            }
            if (posChanged) gp.markChanged(eid);
            if (quatChanged) gq.markChanged(eid);
            if (scaleChanged) gs.markChanged(eid);
        }
    }
    runtime.lastRun = world.incrementChangeTick();
}
/** Derives initial placement before every ordinary fixed system. */
export const GlobalTransformTickStartSystem: System = {
    group: "fixed",
    name: "global-transform-tick-start",
    boundary: "before",
    update: deriveTransforms,
};
/** Derives completed placement after every ordinary fixed system, including terminal writers. */
export const GlobalTransformTickEndSystem: System = {
    group: "fixed",
    name: "global-transform-tick-end",
    boundary: "after",
    update: deriveTransforms,
};
/** Derives simulation writes before every ordinary draw system. */
export const PrepareGlobalTransformSystem: System = {
    group: "draw",
    name: "prepare-global-transform",
    boundary: "before",
    update: deriveTransforms,
};
/** Owns authored and derived fixed-tick placement and discontinuities, never GPU allocations.
 * Physics and rendering install it as a dependency; placement-only compositions add it explicitly. */
export const TransformPlugin: Plugin = {
    name: "Transform",
    components: [GlobalTransform, Transform],
    systems: [
        GlobalTransformTickStartSystem,
        GlobalTransformTickEndSystem,
        PrepareGlobalTransformSystem,
    ],
    recovery(world) {
        const runtime = world.resource(TransformRuntime);
        return {
            snapshot: () => undefined,
            restore() {
                runtime.discontinuities.fill(0);
            },
        };
    },
};
/** Write a column-major matrix from fixed-tick placement into caller-owned `out` and return it.
 * Rendering reads composeRenderGlobalTransform instead: this excludes interpolation and visual correction. */
export function composeGlobalTransform(world: World, eid: number, out: Float32Array): Float32Array {
    const { translation: pos, rotation: rot, scale } = world.storage(GlobalTransform);
    const px = pos.x.get(eid),
        py = pos.y.get(eid),
        pz = pos.z.get(eid);
    const qx = rot.x.get(eid),
        qy = rot.y.get(eid),
        qz = rot.z.get(eid),
        qw = rot.w.get(eid);
    const sx = scale.x.get(eid),
        sy = scale.y.get(eid),
        sz = scale.z.get(eid);
    return composeMat4(px, py, pz, qx, qy, qz, qw, sx, sy, sz, out);
}
