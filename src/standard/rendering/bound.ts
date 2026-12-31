import { type TgpuRenderPipeline, warn } from "typegpu";
import type { MeshIndex } from "../../core/mesh";
import type { World } from "../../engine";
import { rethrowMaterialError } from "./material-type";
import type { MaterialGroupEntry } from "./pipelines";

// A shared leaf lets color and atlas passes bind draws without a runtime import cycle.

/** Run what resolves a material's pipeline without TypeGPU's binding-count warning: it counts bindings across
 * stages, not per stage (#3308), and material layouts enforce the floor themselves. Synchronous, so game pipelines
 * keep the warning. reset restores defaults, not prior state: TypeGPU has no public way to restore only this kind or
 * preserve a game's disable. */
export function resolving<T>(resolve: () => T): T {
    warn.disable("webgpu-limits-exceeded");
    try {
        return resolve();
    } finally {
        warn.reset();
    }
}

/** Create a material pipeline that warm did not prepare, at the draw that first needs it. */
export function createPipeline(world: World, name: string, pipe: TgpuRenderPipeline<any>): void {
    try {
        resolving(() => world.gpu.root.unwrap(pipe));
    } catch (error) {
        rethrowMaterialError(name, error);
    }
}

/**
 * Caches group 2 and index binding per entry/pipeline; the caller still binds groups 0 and 1.
 * Color binds the material layout only. Pass depthVariant for prepass/atlas pipelines so the
 * same group is bound against the distinct depth-layout object as well.
 */
export function boundPipeline(
    world: World,
    g: MaterialGroupEntry,
    pipe: TgpuRenderPipeline<any>,
    group: GPUBindGroup,
    depthVariant: boolean,
    index: MeshIndex,
): TgpuRenderPipeline<any> {
    let bound = g.bound.get(pipe);
    if (!bound) {
        createPipeline(world, g.owner.name, pipe);
        bound = pipe.with(g.layout, group);
        if (depthVariant) bound = bound.with(g.layout.depthVariant, group);
        bound = bound.withIndexBuffer(index);
        g.bound.set(pipe, bound);
    }
    return bound;
}
