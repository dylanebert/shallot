import {
    entity,
    type FieldType,
    type ScalarField,
    type TextType,
    type TypedArray,
    type Vector2Field,
    type Vector3Field,
    type Vector4Field,
} from "./component";
import type { EntityRef } from "./entity";
import { encodeText, readText, writeText } from "./utf8";
import type { World } from "./world";

export type FieldStorage<T extends FieldType> = T extends TextType
    ? import("./component").TextField
    : T["lanes"] extends 1
      ? ScalarField
      : T["lanes"] extends 2
        ? Vector2Field
        : T extends { readonly components: 3 }
          ? Vector3Field
          : Vector4Field;

type Column = {
    array: TypedArray;
    dirty: Uint32Array;
    /** Each mark word's latest change tick, read from `clock` at each mark. */
    ticks: Float64Array;
    /** The latest change tick of any mark. */
    latest: number;
    clock: ChangeClock;
};

/** @internal A World's change tick, shared by its field columns. */
export interface ChangeClock {
    tick: number;
}

function bits(array: TypedArray): Uint32Array | Uint16Array | Uint8Array {
    const { buffer, byteOffset, byteLength } = array;
    if (array.BYTES_PER_ELEMENT >= 4) return new Uint32Array(buffer, byteOffset, byteLength >>> 2);
    if (array.BYTES_PER_ELEMENT === 2) return new Uint16Array(buffer, byteOffset, byteLength >>> 1);
    return new Uint8Array(buffer, byteOffset, byteLength);
}

export class WorldField<T extends FieldType = FieldType> {
    readonly type: T;
    readonly #column: Column;
    readonly #writeRows = new WeakMap<TypedArray, Map<number, TypedArray[]>>();
    #liveBits: ReturnType<typeof bits>;
    #image?: TypedArray;
    #imageBits?: ReturnType<typeof bits>;

    private readonly _world?: World;

    constructor(schema: T, initialCapacity: number, world?: World) {
        if (schema === entity && !world) throw new Error("Entity fields require a World");
        this._world = world;
        this.type = schema;
        this.#column = {
            array: new schema.ctor(initialCapacity * schema.lanes),
            dirty: new Uint32Array((initialCapacity + 31) >>> 5),
            ticks: new Float64Array((initialCapacity + 31) >>> 5),
            latest: 0,
            clock: world?.changeClock ?? { tick: 1 },
        };
        this.#liveBits = bits(this.#column.array);
    }

    /** @internal Immutable column image; adjacent captures can share identical bytes even when
     * the caller wrote through a raw column without marking it. Compare bits (including -0 and NaN). */
    snapshot(capacity: number): TypedArray {
        const column = this.#column;
        const array = column.array;
        const length = Math.min(array.length, capacity * this.type.lanes);
        const image = this.#image;
        const previous = this.#imageBits;
        if (image?.length === length && previous) {
            const live = this.#liveBits;
            let i = 0;
            for (; i + 3 < previous.length; i += 4) {
                if (
                    ((previous[i] ^ live[i]) |
                        (previous[i + 1] ^ live[i + 1]) |
                        (previous[i + 2] ^ live[i + 2]) |
                        (previous[i + 3] ^ live[i + 3])) !==
                    0
                )
                    break;
            }
            while (i < previous.length && previous[i] === live[i]) i++;
            if (i === previous.length) {
                return image;
            }
        }
        const next = array.slice(0, length);
        this.#imageBits = bits(next);
        return (this.#image = next);
    }

    /** @internal Restore without shrinking retained accessors; publish each lane the image changes and each mark it held. Lanes at or past the live high-water mark are zero. */
    restore(
        state: TypedArray,
        marks: Uint32Array,
        markOffset: number,
        words: number,
        extent: number,
    ): void {
        this.ensure(state.length / this.type.lanes);
        const { array, dirty } = this.#column;
        const lanes = this.type.lanes;
        const live = this.#liveBits;
        const image = state === this.#image ? this.#imageBits! : bits(state);
        const stride = live.length / (array.length / lanes);
        const imageLength = image.length;
        let eid = 0,
            k = 0;
        if (stride === 4) {
            for (; k < imageLength; k += 4, eid++)
                if (
                    ((live[k] ^ image[k]) |
                        (live[k + 1] ^ image[k + 1]) |
                        (live[k + 2] ^ image[k + 2]) |
                        (live[k + 3] ^ image[k + 3])) !==
                    0
                )
                    dirty[eid >>> 5] |= 1 << (eid & 31);
        } else if (stride === 1) {
            for (; k < imageLength; k++, eid++)
                if (live[k] !== image[k]) dirty[eid >>> 5] |= 1 << (eid & 31);
        } else {
            for (; k < imageLength; k += stride, eid++) {
                let changed = 0;
                for (let j = 0; j < stride; j++) changed |= live[k + j] ^ image[k + j];
                if (changed !== 0) dirty[eid >>> 5] |= 1 << (eid & 31);
            }
        }
        live.set(image);
        const end = Math.min(extent * stride, live.length);
        for (; k < end; k += stride, eid++) {
            let changed = 0;
            for (let j = 0; j < stride; j++) changed |= live[k + j];
            if (changed !== 0) dirty[eid >>> 5] |= 1 << (eid & 31);
        }
        live.fill(0, imageLength, end);
        for (let word = 0; word < Math.min(words, dirty.length); word++)
            dirty[word] |= marks[markOffset + word];
        const column = this.#column;
        for (let word = 0; word < dirty.length; word++)
            if (dirty[word] !== 0) column.latest = column.ticks[word] = column.clock.tick;
    }

    ensure(capacity: number): void {
        const column = this.#column;
        const oldCapacity = column.array.length / this.type.lanes;
        if (capacity <= oldCapacity) return;
        let next = Math.max(16, oldCapacity);
        while (next < capacity) next *= 2;
        const array = new this.type.ctor(next * this.type.lanes);
        array.set(column.array);
        column.array = array;
        this.#liveBits = bits(array);
        const dirty = new Uint32Array((next + 31) >>> 5);
        dirty.set(column.dirty);
        column.dirty = dirty;
        const ticks = new Float64Array(dirty.length);
        ticks.set(column.ticks);
        column.ticks = ticks;
    }

    /** Publish an eid after writing its current raw column; retained arrays do not follow growth. */
    markChanged(eid: number): void {
        // Check capacity here: ensure serves every typed-array kind, so its length load is megamorphic and IC misses allocate.
        if (eid + 1 > this.#column.array.length / this.type.lanes) this.ensure(eid + 1);
        const column = this.#column;
        column.dirty[eid >>> 5] |= 1 << (eid & 31);
        column.latest = column.ticks[eid >>> 5] = column.clock.tick;
    }

    set(eid: number, x: number, y = 0, z = 0, w = 0): void {
        const lanes = this.type.lanes;
        const column = this.#column;
        const base = eid * lanes;
        if (base >= column.array.length) this.ensure(eid + 1);
        const array = column.array;
        if (this.type === entity) x = this._world!.ref(x);
        const encode = this.type.encode;
        if (encode) {
            array[base] = encode(x);
            if (lanes >= 2) array[base + 1] = encode(y);
            if (lanes === 4) {
                array[base + 2] = encode(z);
                array[base + 3] = encode(w);
            }
        } else {
            array[base] = x;
            if (lanes >= 2) array[base + 1] = y;
            if (lanes === 4) {
                array[base + 2] = z;
                array[base + 3] = w;
            }
        }
        column.dirty[eid >>> 5] |= 1 << (eid & 31);
        column.latest = column.ticks[eid >>> 5] = column.clock.tick;
    }

    /** Copy encoded typed rows and publish the same change marks as scalar setters. */
    writeEncoded(eids: Uint32Array, source: TypedArray, lane = -1): void {
        const lanes = lane < 0 ? this.type.lanes : 1;
        if (!(eids instanceof Uint32Array))
            throw new Error("WorldField.writeEncoded: eids must be Uint32Array");
        if (source.constructor !== this.#column.array.constructor) {
            throw new Error(
                `WorldField.writeEncoded: expected ${this.#column.array.constructor.name}, received ${source.constructor.name}`,
            );
        }
        if (source.length !== eids.length * lanes) {
            throw new Error(
                `WorldField.writeEncoded: source length ${source.length} does not match ${eids.length} rows with ${lanes} lanes`,
            );
        }
        let capacity = 0;
        for (let i = 0; i < eids.length; i++) capacity = Math.max(capacity, eids[i] + 1);
        // Check capacity here: ensure serves every typed-array kind, so its length load is megamorphic and IC misses allocate.
        if (capacity > this.#column.array.length / this.type.lanes) this.ensure(capacity);
        let byLanes = this.#writeRows.get(source);
        if (!byLanes) {
            byLanes = new Map();
            this.#writeRows.set(source, byLanes);
        }
        let rows = byLanes.get(lanes);
        if (!rows) {
            rows = [];
            for (let i = 0; i < eids.length; i++)
                rows.push(source.subarray(i * lanes, (i + 1) * lanes) as TypedArray);
            byLanes.set(lanes, rows);
        }
        const column = this.#column;
        const { array, dirty, ticks } = column;
        const tick = column.clock.tick;
        if (eids.length !== 0) {
            column.latest = tick;
        }
        for (let i = 0; i < eids.length; i++) {
            const eid = eids[i];
            array.set(rows[i], eid * this.type.lanes + Math.max(0, lane));
            dirty[eid >>> 5] |= 1 << (eid & 31);
            ticks[eid >>> 5] = tick;
        }
    }

    get(eid: number, lane = 0): number {
        const value = this.#column.array[eid * this.type.lanes + lane] ?? 0;
        const type = this.type;
        if (type === entity) return this._world!.resolve(value as EntityRef);
        return type.decode ? type.decode(value) : value;
    }

    read(eid: number, out: Float32Array): Float32Array {
        for (let lane = 0; lane < this.type.lanes; lane++) out[lane] = this.get(eid, lane);
        return out;
    }

    clear(eid: number): void {
        const column = this.#column;
        const { array, dirty } = column;
        const base = eid * this.type.lanes;
        if (base + this.type.lanes > array.length) return;
        for (let lane = 0; lane < this.type.lanes; lane++) array[base + lane] = 0;
        dirty[eid >>> 5] |= 1 << (eid & 31);
        column.latest = column.ticks[eid >>> 5] = column.clock.tick;
    }

    get column(): TypedArray {
        return this.#column.array;
    }

    get dirty(): Uint32Array {
        return this.#column.dirty;
    }

    /** @internal Each 32-eid word of {@link dirty}'s latest change tick: a word whose tick is newer
     * than a consumer's last {@link World.incrementChangeTick} holds a mark written since. */
    get changeTicks(): Float64Array {
        return this.#column.ticks;
    }

    /** @internal The latest of {@link changeTicks}: no word holds a newer mark. */
    get changeTick(): number {
        return this.#column.latest;
    }

    /** @internal Read a text row; an unallocated row is empty. */
    getText(eid: number): string {
        const { array } = this.#column;
        const offset = eid * this.type.lanes;
        if (offset >= array.length) return "";
        return readText(
            new DataView(array.buffer, array.byteOffset, array.byteLength),
            offset,
            this.type.byteCapacity!,
        );
    }

    bind(): FieldStorage<T> {
        const byteCapacity = this.type.byteCapacity;
        if (byteCapacity !== undefined) {
            return {
                type: this.type,
                get: (eid: number) => this.getText(eid),
                set: (eid: number, value: string) => {
                    const bytes = encodeText(value, byteCapacity);
                    const offset = eid * this.type.lanes;
                    this.markChanged(eid);
                    const { array } = this.#column;
                    array.fill(0, offset, offset + this.type.lanes);
                    writeText(
                        new DataView(array.buffer, array.byteOffset, array.byteLength),
                        offset,
                        bytes,
                    );
                },
            } as unknown as FieldStorage<T>;
        }
        const field = this;
        if (!this.type.encode && !this.type.decode && this.type !== entity)
            return this.bindIdentity();
        const lane = (offset: number): ScalarField => ({
            writeEncoded(eids, source) {
                field.writeEncoded(eids, source, offset);
            },
            set(eid, value) {
                field.setLane(eid, offset, value);
            },
            get(eid) {
                return field.get(eid, offset);
            },
            type: this.type,
            get column() {
                return field.column;
            },
            markChanged(eid) {
                field.markChanged(eid);
            },
        });
        const base = {
            type: this.type,
            markChanged: (eid: number) => this.markChanged(eid),
            writeEncoded: (eids: Uint32Array, source: TypedArray) =>
                this.writeEncoded(eids, source),
        };
        if (this.type.lanes === 1) {
            return {
                ...base,
                get column() {
                    return field.column;
                },

                set: (eid: number, value: number) => this.set(eid, value),
                get:
                    this.type === entity
                        ? (eid: number) =>
                              this._world!.resolve((this.#column.array[eid] ?? 0) as EntityRef)
                        : (eid: number) => this.get(eid),
            } as unknown as FieldStorage<T>;
        }
        if (this.type.lanes === 2) {
            return {
                ...base,
                get column() {
                    return field.column;
                },

                set: (eid: number, x: number, y: number) => this.set(eid, x, y),
                read: (eid: number, out: Float32Array) => this.read(eid, out),
                x: lane(0),
                y: lane(1),
            } as unknown as FieldStorage<T>;
        }
        return {
            ...base,
            get column() {
                return field.column;
            },
            set: (eid: number, x: number, y: number, z: number, w: number) =>
                this.set(eid, x, y, z, w),
            read: (eid: number, out: Float32Array) => this.read(eid, out),
            x: lane(0),
            y: lane(1),
            z: lane(2),
            w: lane(3),
        } as unknown as FieldStorage<T>;
    }

    // Plain fields are the hot path; avoid routing their writes through codec-aware setters.
    private bindIdentity(): FieldStorage<T> {
        const field = this;
        const column = this.#column;
        const lanes = this.type.lanes;
        const type = this.type;
        const lane = (offset: number): ScalarField => ({
            writeEncoded(eids, source) {
                field.writeEncoded(eids, source, offset);
            },
            set(eid, value) {
                const i = eid * lanes + offset;
                if (i >= column.array.length) field.ensure(eid + 1);
                column.array[i] = value;
                column.dirty[eid >>> 5] |= 1 << (eid & 31);
                column.latest = column.ticks[eid >>> 5] = column.clock.tick;
            },
            get(eid) {
                return column.array[eid * lanes + offset] ?? 0;
            },
            type,
            get column() {
                return column.array;
            },
            markChanged(eid) {
                field.markChanged(eid);
            },
        });
        const base = {
            markChanged: (eid: number) => field.markChanged(eid),
            writeEncoded: (eids: Uint32Array, source: TypedArray) =>
                field.writeEncoded(eids, source),
        };
        if (lanes === 1) {
            return Object.defineProperties(
                {
                    type,
                    markChanged: base.markChanged,
                    writeEncoded: base.writeEncoded,
                    set: (eid: number, value: number) => {
                        if (eid >= column.array.length) field.ensure(eid + 1);
                        column.array[eid] = value;
                        column.dirty[eid >>> 5] |= 1 << (eid & 31);
                        column.latest = column.ticks[eid >>> 5] = column.clock.tick;
                    },
                    get: (eid: number) => column.array[eid] ?? 0,
                },
                { column: { get: () => column.array, enumerable: true } },
            ) as unknown as FieldStorage<T>;
        }
        if (lanes === 2) {
            return Object.defineProperties(
                {
                    type,
                    markChanged: base.markChanged,
                    writeEncoded: base.writeEncoded,
                    set: (eid: number, x: number, y = 0) => {
                        const o = eid * 2;
                        if (o >= column.array.length) field.ensure(eid + 1);
                        const a = column.array;
                        a[o] = x;
                        a[o + 1] = y;
                        column.dirty[eid >>> 5] |= 1 << (eid & 31);
                        column.latest = column.ticks[eid >>> 5] = column.clock.tick;
                    },
                    read: (eid: number, out: Float32Array) => field.read(eid, out),
                    x: lane(0),
                    y: lane(1),
                },
                { column: { get: () => column.array, enumerable: true } },
            ) as unknown as FieldStorage<T>;
        }
        return Object.defineProperties(
            {
                type,
                markChanged: base.markChanged,
                writeEncoded: base.writeEncoded,
                set: (eid: number, x: number, y: number, z: number, w?: number) => {
                    const o = eid * 4;
                    if (o >= column.array.length) field.ensure(eid + 1);
                    const a = column.array;
                    a[o] = x;
                    a[o + 1] = y;
                    a[o + 2] = z;
                    a[o + 3] = w ?? 0;
                    const word = eid >>> 5;
                    column.dirty[word] |= 1 << eid;
                    column.latest = column.ticks[word] = column.clock.tick;
                },
                read: (eid: number, out: Float32Array) => field.read(eid, out),
                x: lane(0),
                y: lane(1),
                z: lane(2),
                w: lane(3),
            },
            { column: { get: () => column.array, enumerable: true } },
        ) as unknown as FieldStorage<T>;
    }

    private setLane(eid: number, lane: number, value: number): void {
        this.ensure(eid + 1);
        const encode = this.type.encode ?? identity;
        this.#column.array[eid * this.type.lanes + lane] = encode(value);
        const column = this.#column;
        column.dirty[eid >>> 5] |= 1 << (eid & 31);
        column.latest = column.ticks[eid >>> 5] = column.clock.tick;
    }
}

function identity(value: number): number {
    return value;
}

export type ComponentStorage<T> = {
    [K in keyof T]: T[K] extends FieldType ? FieldStorage<T[K]> : T[K];
};
