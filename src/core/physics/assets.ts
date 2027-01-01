import { HandleAllocator } from "../../engine/utils";

/** World-local assets keyed by generation-checked handles, never by their display names.
 * Definitions are immutable after addition. Removal and clear invalidate handles; a stale handle
 * resolves to nothing until its index has been reused 2^11 times, after which a later add may
 * alias it. Handles fit nonnegative i32. */
export class PhysicsAssets<T> implements Iterable<T> {
    private readonly _handles = new HandleAllocator();
    private _items: (T | undefined)[] = [];
    private _order: number[] = [];

    private readonly _validate: ((value: T) => void) | undefined;

    constructor(validate?: (value: T) => void) {
        this._validate = validate;
    }

    add(value: T): number {
        this._validate?.(value);
        const handle = this._handles.allocate();
        this._items[this._handles.index(handle)!] = value;
        this._order.push(handle);
        return handle;
    }

    get(handle: number): T | undefined {
        const index = this._handles.index(handle);
        return index === undefined ? undefined : this._items[index];
    }

    has(handle: number): boolean {
        return this._handles.index(handle) !== undefined;
    }

    remove(handle: number): T | undefined {
        const index = this._handles.index(handle);
        if (index === undefined) return undefined;
        const value = this._items[index];
        this._handles.release(handle);
        this._items[index] = undefined;
        this._order.splice(this._order.indexOf(handle), 1);
        return value;
    }

    clear(): void {
        this._handles.clear();
        this._items.length = 0;
        this._order.length = 0;
    }

    get size(): number {
        return this._order.length;
    }

    /** Over a copy of the order, so removing an asset while visiting it skips none. */
    *entries(): IterableIterator<[number, T]> {
        for (const handle of this._order.slice())
            if (this.has(handle)) yield [handle, this.get(handle)!];
    }

    *values(): IterableIterator<T> {
        for (const [, value] of this.entries()) yield value;
    }

    [Symbol.iterator](): IterableIterator<T> {
        return this.values();
    }

    /** Values are retained by reference; recovery owners copy mutable data. */
    snapshot() {
        return {
            handles: this._handles.snapshot(),
            items: this._items.slice(),
            order: this._order.slice(),
        };
    }

    /** Restore live handles and generations in place, replacing the allocation timeline. */
    restore(state: ReturnType<PhysicsAssets<T>["snapshot"]>): void {
        this._handles.restore(state.handles);
        this._items = state.items.slice();
        this._order = state.order.slice();
    }
}
