import type { TypedArray } from "./component";
import type { WorldField } from "./storage";

/** @internal Field storage owns its capture boundary and never shrinks live columns. */
export class FieldColumns {
    highWater = 0;
    readonly #fields: WorldField[] = [];

    clear(): void {
        this.#fields.length = 0;
    }

    register(field: WorldField): void {
        this.#fields.push(field);
    }

    snapshot(): { highWater: number; fields: TypedArray[]; marks: Uint32Array } {
        const words = (this.highWater + 31) >>> 5;
        const marks = new Uint32Array(this.#fields.length * words);
        const fields: TypedArray[] = [];
        for (let i = 0; i < this.#fields.length; i++) {
            const field = this.#fields[i];
            fields.push(field.snapshot(this.highWater));
            const dirty = field.dirty;
            const count = Math.min(words, dirty.length);
            for (let j = 0; j < count; j++) marks[i * words + j] = dirty[j];
        }
        return { highWater: this.highWater, fields, marks };
    }

    restore(state: ReturnType<FieldColumns["snapshot"]>): void {
        const extent = this.highWater;
        this.highWater = state.highWater;
        const words = (state.highWater + 31) >>> 5;
        for (let i = 0; i < this.#fields.length; i++)
            this.#fields[i].restore(state.fields[i], state.marks, i * words, words, extent);
    }
}
