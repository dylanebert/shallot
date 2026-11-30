import type { World } from "../../engine";
import { component, unpackColor } from "../../engine";
import { Camera } from "./camera";
import { RenderContext } from "./render";
import type { View } from "./view";

/** Reverse-Z depth format shared by view passes and matching renderer pipelines. */
export const DEPTH_FORMAT: GPUTextureFormat = "depth32float";
/** Main-pass sample count when Camera.antialias is enabled; the shared depth lane matches it. */
export const SAMPLE_COUNT = 4;

/** Explicitly request the camera's stored depth lane, published as `view.depth`. */
export const DepthPrepass = component("DepthPrepass", {});

/** Request world-space normals, encoded as normal * 0.5 + 0.5 in `view.normal`. */
export const NormalPrepass = component("NormalPrepass", {});
export const NORMAL_FORMAT: GPUTextureFormat = "rgb10a2unorm";
/** Plugins request normals per camera; a normal request also requests stored depth.
 * Preparation checks initial cameras before they necessarily have a bound view. */
export const NormalPrepassRequests = {
    create: () => [] as ((world: World, eid: number, view?: View) => boolean)[],
};

/** Request each pixel's material base color before lighting in `view.baseColor`, a `BASE_COLOR_FORMAT`
 * texture: rgb holds the linear base color of the surface that passed the prepass depth test there
 * last, stored sRGB-encoded and clamped to [0, 1] as the format does, and alpha holds 1; a pixel no draw
 * wrote holds (0, 0, 0, 0). Also requests stored depth.
 *
 * Standard writes it from every draw that writes prepass depth, opaque, masked and alpha-to-coverage,
 * skinned and morphed meshes included, by running the material fragment in the prepass. That
 * invocation has `ctx.prepass` true and `ctx.alphaMode` 0, and there `lit` returns zero and
 * `applyPbrLighting` emissive alone. It writes the base color argument of the last `lit` or
 * `applyPbrLighting` call the invocation executes, ignoring any color computed from lighting's result;
 * an invocation that executes neither writes its returned rgb, as an unlit material does. For
 * `StandardMaterial` that is its base color times vertex color and base color texture. A custom
 * fragment whose lighting inputs depend on `ctx.prepass`, `ctx.alphaMode` or a lighting result can
 * record a color its color pass does not light, so it computes them independently of those.
 * Blended materials and materials with `depthPass.prepass: false` write no prepass, so a pixel they
 * cover keeps what is behind them. Alpha-to-coverage materials discard below their alpha cutoff here
 * rather than covering samples by alpha as the color pass does.
 *
 * The target has depth's sample count and is never resolved. On an antialiased camera each of its
 * `SAMPLE_COUNT` samples holds the surface covering that sample, alpha included, or (0, 0, 0, 0), so
 * samples at an edge differ, and it takes `SAMPLE_COUNT` times the bytes. A shader `textureLoad` of a
 * sample returns linear rgb; the texture's raw bytes, as a copy of a single-sampled target reads them,
 * are sRGB-encoded. A consumer needing one coherent value per pixel, with `NormalPrepass` and
 * `EntityPrepass`, uses a camera with `Camera.antialias` 0.
 *
 * A camera without it creates no base color texture, attachment descriptor or pipeline, and skips
 * base color map lookups while no camera in the World holds a base color target. */
export const BaseColorPrepass = component("BaseColorPrepass", {});
export const BASE_COLOR_FORMAT: GPUTextureFormat = "rgba8unorm-srgb";

/** Request each pixel's drawn entity in `view.entities`, an `ENTITY_FORMAT` texture: a texel holds the eid
 * whose surface passed the prepass depth test there last, or 0xFFFFFFFF, the invalid id, where no entity
 * drew. An eid names its entity only in the frame it was drawn: a destroyed entity's eid is reused by a
 * later `world.create`, so a stored eid is not a persistent identity; resolve it to an `EntityRef` that frame.
 * The target is single-sampled, since WebGPU cannot multisample it: a camera with it and a nonzero
 * `Camera.antialias` is refused when its prepass records. Also requests stored depth.
 * Standard writes it from every draw that writes prepass depth, opaque, masked and alpha-to-coverage,
 * skinned and morphed meshes included; a producer-table row has no entity and writes 0xFFFFFFFF. Blended
 * materials and materials with `depthPass.prepass: false` write no prepass, so a pixel they cover keeps
 * what is behind them. A camera without it creates no entity texture, attachment descriptor or pipeline,
 * and skips entity-map lookups while no camera in the World holds an entity target. */
export const EntityPrepass = component("EntityPrepass", {});
export const ENTITY_FORMAT: GPUTextureFormat = "r32uint";
const NO_ENTITY = 0xffffffff;

/** A plugin's per-camera request for the shared stored depth lane. */
export type DepthPrepassRequest = (world: World, eid: number, view: View) => boolean;

/** Plugins register per-camera consumers here; Core records one shared lane when any request returns true. */
export const DepthPrepassRequests = { create: () => [] as DepthPrepassRequest[] };
interface Target {
    texture: GPUTexture;
    view: GPUTextureView;
    w: number;
    h: number;
    sampleCount: number;
}
/** Stored depth with the camera's prepass descriptor, built once per depth texture. */
interface DepthTarget extends Target {
    pass: GPURenderPassDescriptor;
    colorAttachments: GPURenderPassColorAttachment[];
    normalAttachment: ColorAttachment;
    /** Created on the first base color request against this depth target. */
    baseColorAttachment: ColorAttachment | null;
    /** Created on the first entity request against this depth target. */
    entityAttachment: ColorAttachment | null;
}
interface ColorTargets {
    color: GPUTexture | null;
    colorView: GPUTextureView | null;
    depth: GPUTexture;
    depthView: GPUTextureView;
    w: number;
    h: number;
    aa: boolean;
    label: string;
}
type ColorAttachment = Omit<GPURenderPassColorAttachment, "view" | "resolveTarget"> & {
    view: GPUTextureView;
    resolveTarget?: GPUTextureView;
};

function createTargets() {
    const clearValue = { r: 0, g: 0, b: 0, a: 1 };
    const msaaColor: ColorAttachment = {
        view: null!,
        resolveTarget: null!,
        loadOp: "clear",
        storeOp: "discard",
        clearValue,
    };
    const directColor: ColorAttachment = {
        view: null!,
        loadOp: "clear",
        storeOp: "store",
        clearValue,
    };
    const colorAttachments = [msaaColor];
    const colorDepth: GPURenderPassDepthStencilAttachment = {
        view: null!,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
        depthClearValue: 0,
    };
    const colorPass: GPURenderPassDescriptor = {
        label: "",
        colorAttachments,
        depthStencilAttachment: colorDepth,
    };
    return {
        depth: new Map<number, DepthTarget>(),
        normal: new Map<number, Target>(),
        baseColor: new Map<number, Target>(),
        entities: new Map<number, Target>(),
        colorTargets: new Map<number, ColorTargets>(),
        clearValue,
        clearPacked: -1,
        msaaColor,
        directColor,
        colorAttachments,
        colorDepth,
        colorPass,
    };
}
export const viewTargetsKey = { create: createTargets };
// Outside the u32 clearColor range: the cached clear is transparent black.
const TRANSPARENT = -2;

export function initializeViewTargets(world: World): void {
    world.resource(viewTargetsKey);
}

/** Retire one camera's prepass depth and main-pass targets; detachView calls it. Safe on unbound eids. */
export function releaseViewTargets(world: World, eid: number): void {
    const state = world.resource(viewTargetsKey);
    const depth = state.depth.get(eid);
    const color = state.colorTargets.get(eid);
    releasePrepassOutputs(world, eid);
    if (depth) world.retireGpuResource(depth.texture);
    if (color?.color) world.retireGpuResource(color.color);
    if (color) world.retireGpuResource(color.depth);
    state.depth.delete(eid);
    state.colorTargets.delete(eid);
}

/** Release every camera's cached view targets at plugin disposal. */
export function disposeViewTargets(world: World): void {
    const state = world.resource(viewTargetsKey);
    for (const c of state.depth.values()) c.texture.destroy();
    for (const c of state.colorTargets.values()) {
        c.color?.destroy();
        c.depth.destroy();
    }
    for (const c of state.normal.values()) c.texture.destroy();
    state.normal.clear();
    for (const c of state.baseColor.values()) c.texture.destroy();
    state.baseColor.clear();
    for (const c of state.entities.values()) c.texture.destroy();
    state.entities.clear();
    state.depth.clear();
    state.colorTargets.clear();
}

/** Stored depth matches the main pass's sample count; recreated on resize or AA toggle. */
function depthTarget(world: World, eid: number, w: number, h: number): DepthTarget {
    const state = world.resource(viewTargetsKey);
    const sampleCount = world.storage(Camera).antialias.get(eid) !== 0 ? SAMPLE_COUNT : 1;
    const cached = state.depth.get(eid);
    if (cached && cached.w === w && cached.h === h && cached.sampleCount === sampleCount)
        return cached;
    cached?.texture.destroy();
    const texture = world.gpu.device.createTexture({
        label: `standard-depth-${eid}`,
        size: { width: w, height: h },
        format: DEPTH_FORMAT,
        sampleCount,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const view = texture.createView();
    const colorAttachments: GPURenderPassColorAttachment[] = [];
    const target: DepthTarget = {
        texture,
        view,
        w,
        h,
        sampleCount,
        pass: {
            label: `standard-prepass/${eid}`,
            colorAttachments,
            depthStencilAttachment: {
                view,
                depthLoadOp: "clear",
                depthStoreOp: "store",
                depthClearValue: 0,
            },
        },
        colorAttachments,
        normalAttachment: {
            view: null!,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
        },
        baseColorAttachment: null,
        entityAttachment: null,
    };
    state.depth.set(eid, target);
    return target;
}

/** Retire the camera's prepass color targets; a camera recording no prepass this frame keeps only depth. */
export function releasePrepassOutputs(world: World, eid: number): void {
    const state = world.resource(viewTargetsKey);
    retireTarget(world, state.normal, eid);
    if (state.baseColor.size !== 0) retireTarget(world, state.baseColor, eid);
    if (state.entities.size !== 0) retireTarget(world, state.entities, eid);
}

function retireTarget(world: World, targets: Map<number, Target>, eid: number): void {
    const target = targets.get(eid);
    if (target) world.retireGpuResource(target.texture);
    targets.delete(eid);
}

// The cached output target if it still matches, else a new one, or null when not requested.
function outputTarget(
    world: World,
    targets: Map<number, Target>,
    eid: number,
    view: View,
    requested: boolean,
    sampleCount: number,
    label: string,
    format: GPUTextureFormat,
): Target | null {
    let target = targets.get(eid);
    if (
        target &&
        (!requested ||
            target.w !== view.width ||
            target.h !== view.height ||
            target.sampleCount !== sampleCount)
    ) {
        retireTarget(world, targets, eid);
        target = undefined;
    }
    if (!requested) return null;
    if (!target) {
        const texture = world.gpu.device.createTexture({
            label: `${label}-${eid}`,
            size: { width: view.width, height: view.height },
            format,
            sampleCount,
            usage:
                GPUTextureUsage.RENDER_ATTACHMENT |
                GPUTextureUsage.TEXTURE_BINDING |
                GPUTextureUsage.COPY_SRC,
        });
        target = {
            texture,
            view: texture.createView(),
            w: view.width,
            h: view.height,
            sampleCount,
        };
        targets.set(eid, target);
    }
    return target;
}

/** Borrow the camera's prepass descriptor until its next call; its attachments publish the requested
 * outputs in the order normal, base color, entity, each present one at the next location, and the
 * caller opens and records the pass. Entities require a single-sampled depth lane. */
export function prepassDescriptor(
    world: World,
    eid: number,
    view: View,
    normals = false,
    baseColor = false,
    entities = false,
): GPURenderPassDescriptor {
    const depth = depthTarget(world, eid, view.width, view.height);
    view.depth = depth.view;
    const state = world.resource(viewTargetsKey);
    const sampleCount = depth.sampleCount;
    const normal = outputTarget(
        world,
        state.normal,
        eid,
        view,
        normals,
        sampleCount,
        "standard-normal",
        NORMAL_FORMAT,
    );
    // A World that holds no base color or entity target skips its lookup.
    const color =
        baseColor || state.baseColor.size !== 0
            ? outputTarget(
                  world,
                  state.baseColor,
                  eid,
                  view,
                  baseColor,
                  sampleCount,
                  "standard-base-color",
                  BASE_COLOR_FORMAT,
              )
            : null;
    const entity =
        entities || state.entities.size !== 0
            ? outputTarget(
                  world,
                  state.entities,
                  eid,
                  view,
                  entities,
                  sampleCount,
                  "standard-entities",
                  ENTITY_FORMAT,
              )
            : null;
    view.normal = normal?.view ?? null;
    view.baseColor = color?.view ?? null;
    view.entities = entity?.view ?? null;
    let count = 0;
    if (normal) {
        depth.normalAttachment.view = normal.view;
        depth.colorAttachments[count++] = depth.normalAttachment;
    }
    if (color) {
        depth.baseColorAttachment ??= {
            view: color.view,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
        };
        depth.baseColorAttachment.view = color.view;
        depth.colorAttachments[count++] = depth.baseColorAttachment;
    }
    if (entity) {
        depth.entityAttachment ??= {
            view: entity.view,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: NO_ENTITY, g: 0, b: 0, a: 0 },
        };
        depth.entityAttachment.view = entity.view;
        depth.colorAttachments[count++] = depth.entityAttachment;
    }
    depth.colorAttachments.length = count;
    depth.pass.timestampWrites = world.gpu.span?.("standard:prepass");
    return depth.pass;
}

/** Main-pass MSAA color and depth, recreated on resize or AA toggle. */
export function colorTargets(
    world: World,
    eid: number,
    w: number,
    h: number,
    aa: boolean,
): ColorTargets {
    const state = world.resource(viewTargetsKey);
    const cached = state.colorTargets.get(eid);
    if (cached && cached.w === w && cached.h === h && cached.aa === aa) return cached;
    cached?.color?.destroy();
    cached?.depth.destroy();
    const color = aa
        ? world.gpu.device.createTexture({
              label: `standard-color-msaa-${eid}`,
              size: { width: w, height: h },
              format: world.resource(RenderContext).format,
              sampleCount: SAMPLE_COUNT,
              usage: GPUTextureUsage.RENDER_ATTACHMENT,
          })
        : null;
    const depth = world.gpu.device.createTexture({
        label: `standard-color-depth-${eid}`,
        size: { width: w, height: h },
        format: DEPTH_FORMAT,
        sampleCount: aa ? SAMPLE_COUNT : 1,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const entry = {
        color,
        colorView: color?.createView() ?? null,
        depth,
        depthView: depth.createView(),
        w,
        h,
        aa,
        label: `standard-color/${eid}`,
    };
    state.colorTargets.set(eid, entry);
    return entry;
}

/** Borrow the main-pass descriptor until the next call; core owns clear and resolve. The bottom camera
 * of a target clears to its clearColor; a camera above it clears to transparent black. */
export function colorPassDescriptor(
    world: World,
    eid: number,
    targets: ColorTargets,
    framebuffer: GPUTextureView,
    bottom: boolean,
): GPURenderPassDescriptor {
    const state = world.resource(viewTargetsKey);
    const packed = bottom ? world.storage(Camera).clearColor.get(eid) : TRANSPARENT;
    if (packed !== state.clearPacked) {
        if (bottom) {
            const clear = unpackColor(packed);
            state.clearValue.r = clear.r;
            state.clearValue.g = clear.g;
            state.clearValue.b = clear.b;
            state.clearValue.a = 1;
        } else {
            state.clearValue.r = 0;
            state.clearValue.g = 0;
            state.clearValue.b = 0;
            state.clearValue.a = 0;
        }
        state.clearPacked = packed;
    }
    if (targets.colorView) {
        state.msaaColor.view = targets.colorView;
        state.msaaColor.resolveTarget = framebuffer;
        state.colorAttachments[0] = state.msaaColor;
    } else {
        state.directColor.view = framebuffer;
        state.colorAttachments[0] = state.directColor;
    }
    state.colorDepth.view = targets.depthView;
    state.colorPass.label = targets.label;
    state.colorPass.timestampWrites = world.gpu.span?.("standard:color");
    return state.colorPass;
}
