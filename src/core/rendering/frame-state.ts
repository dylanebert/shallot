import type { System, World } from "../../engine";
import { encodeFrameCapture } from "./capture";
import type { PhaseRenderer } from "./phases";
import { encodeUpscaling } from "./upscaling";
import { INITIAL_VIEW_CAPACITY, type View, Views } from "./view";

export const VIEW_KEY_FLOATS = 30;

export const renderFrameKey = {
    create: () => ({
        camWorld: new Float32Array(16),
        exclusivePhase: {
            pass: null as GPURenderPassEncoder | null,
            record: null as NonNullable<PhaseRenderer["opaque"]> | null,
            phase: null as "prepass" | "opaque" | null,
        },
        depthOnlyEids: [] as number[],
        depthOnlyViews: [] as import("./view").View[],
        presentingEids: [] as number[],
        presentingViews: [] as import("./view").View[],
        // canvas and texture views sorted by target, Camera.order and eid
        targetEids: [] as number[],
        targetViews: [] as import("./view").View[],
        clipFromWorlds: [] as Float32Array[],
        worldFromClips: [] as Float32Array[],
        viewFromWorlds: [] as Float32Array[],
        clipFromViews: [] as Float32Array[],
        // the View each slot was last packed for: a new View starts with an unfilled viewFromWorld
        slotViews: [] as (import("./view").View | undefined)[],
        viewKeys: new Float64Array(INITIAL_VIEW_CAPACITY * VIEW_KEY_FLOATS).fill(Number.NaN),
        /** ViewUniforms buffers by View.uniformIndex. */
        viewUniforms: [] as GPUBuffer[],
        viewKeyNext: new Float64Array(VIEW_KEY_FLOATS),
    }),
};

export function initializeRenderFrameState(world: World): void {
    world.resource(renderFrameKey);
}

function clearTargets(view: View): void {
    view.framebuffer = null;
    view.framebufferFormat = undefined;
    view.present = null;
}

/** Completes per-frame view state after every draw system: blends each camera above the bottom of a
 * shared target over it, then copies captures. Engine submission follows the group. */
export const EndFrameSystem: System = {
    group: "draw",
    boundary: "after",
    update(world) {
        const views = world.resource(Views);
        const presenting = world.resource(renderFrameKey).presentingViews;
        encodeUpscaling(world, presenting);
        for (const view of views.values()) {
            if (view.frameCaptures?.length) {
                const source = presenting.find((candidate) => candidate.context === view.context);
                encodeFrameCapture(world, view, source);
            }
            if (view.texture && view.present) view.presented = true;
        }
        views.forEach(clearTargets);
    },
};
