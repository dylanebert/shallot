import type { WorldGpu } from "./gpu";

export const installedDawn = new WeakSet<GPU>();
export const qualifiedReplayContexts = new WeakSet<WorldGpu>();

/** @internal Whether acquisition qualified this context for render-bundle replay. */
export function isReplayQualified(context: WorldGpu): boolean {
    return qualifiedReplayContexts.has(context);
}

export function qualifiesReplay(gpu: GPU): boolean {
    const { __shallotCefGpu } = globalThis as typeof globalThis & {
        readonly __shallotCefGpu?: GPU;
    };
    return installedDawn.has(gpu) || gpu === __shallotCefGpu;
}
