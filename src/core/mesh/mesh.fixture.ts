import * as d from "typegpu/data";
import type { World } from "../../engine";
import { MeshPlugin } from "./index";

/** A buffer that keeps what is written to it. */
export class FakeBuffer {
    bytes = new ArrayBuffer(0);
    destroyed = false;
    readonly size: number;
    constructor(size: number) {
        this.size = size;
    }
    $usage() {
        return this;
    }
    $name() {
        return this;
    }
    write(data: ArrayBuffer) {
        if (data.byteLength > this.size) throw new Error("written past its end");
        this.bytes = data.slice(0);
    }
    destroy() {
        this.destroyed = true;
    }
}

/** Gives `world` a GPU root that hands out such buffers, and initializes MeshPlugin on it. */
export function fakeMeshes(world: World) {
    const buffers: FakeBuffer[] = [];
    Object.assign(world.gpu.root, {
        createBuffer(schema: d.AnyData) {
            const size = d.sizeOf(schema);
            // As WebGPU and TypeGPU refuse one.
            if (!(size > 0)) throw new Error("an empty buffer cannot be bound");
            const buffer = new FakeBuffer(size);
            buffers.push(buffer);
            return buffer;
        },
    });
    MeshPlugin.initialize!(world);
    return { world, buffers };
}
