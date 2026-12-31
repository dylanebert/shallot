import type { World } from "../../../engine";
import { type KernelState, kernel, kernelState, kernelViewKey, kernelViewsCurrent } from "./kernel";

/** Stores expose current views, not arrays retained across a kernel allocation or restore. */
export abstract class KernelViews {
    readonly ecsState: World | undefined;
    private readonly _views: Record<string, ArrayBufferView> = {};
    private _viewKey = -1;
    private _refreshing = false;
    private readonly _kernel: KernelState;

    constructor(ecsState: World | undefined) {
        this.ecsState = ecsState;
        this._kernel = kernelState(ecsState);
        // Resolve guarded calls once per owner, rather than inherited lookups across store kinds.
        this.ensureViews = this.ensureViews.bind(this);
        this.refreshViews = this.refreshViews.bind(this);
        this.deriveViews = this.deriveViews.bind(this);
    }

    /** Makes each typed-array field an accessor that derives the views first when they are stale. */
    protected guardViews(): void {
        for (const [name, value] of Object.entries(this)) {
            if (!ArrayBuffer.isView(value)) continue;
            this._views[name] = value;
            Object.defineProperty(this, name, {
                enumerable: true,
                configurable: true,
                get: function (this: KernelViews) {
                    this.ensureViews();
                    return this._views[name];
                },
                set: function (this: KernelViews, value: ArrayBufferView) {
                    this._views[name] = value;
                },
            });
        }
    }

    ensureViews(): void {
        if (
            this._viewKey === this._kernel.viewRevision &&
            kernelViewsCurrent(this.ecsState, this._kernel)
        )
            return;
        if (!this._refreshing && this._viewKey !== kernelViewKey(this.ecsState, this._kernel))
            this.refreshViews();
    }

    refreshViews(): void {
        if (this._refreshing) return;
        const k = kernel(this.ecsState);
        const selected = k.activeWorld() >>> 0;
        this._refreshing = true;
        try {
            this.deriveViews();
            this._viewKey = kernelViewKey(this.ecsState);
        } finally {
            // A view read inside a query callback must not switch the outer traversal's World.
            k.bodySetActiveWorld(selected);
            this._refreshing = false;
        }
    }

    protected abstract deriveViews(): void;
}
