import type { World } from "../ecs";
import { fakeDevice, fakeGpuWorld } from "./device.fixture";

export function countStaging(device: GPUDevice) {
    const original = device.createBuffer.bind(device);
    const counts = { created: 0, live: 0 };
    device.createBuffer = (descriptor) => {
        const buffer = original(descriptor);
        if ((descriptor.usage & GPUBufferUsage.MAP_READ) !== 0) {
            counts.created++;
            counts.live++;
            const destroy = buffer.destroy.bind(buffer);
            let destroyed = false;
            buffer.destroy = () => {
                if (!destroyed) {
                    destroyed = true;
                    counts.live--;
                }
                destroy();
            };
        }
        return buffer;
    };
    return {
        counts,
        restore: () => {
            device.createBuffer = original;
        },
    };
}

export interface ControlledSlot {
    buffer: GPUBuffer;
    /** Maps the buffer over `bytes`. */
    resolve(bytes: number[]): void;
    reject(error: Error): void;
    destroyed: boolean;
}

/** Runs `body` with a World whose staging maps when told to: for the pool's own state, not what a GPU copies. */
export async function controlledReadback(
    body: (
        world: World,
        slots: ControlledSlot[],
        fake: ReturnType<typeof fakeDevice>,
        copies: unknown[][],
    ) => Promise<void>,
) {
    const descriptors = ["GPUBufferUsage", "GPUTextureUsage", "GPUMapMode"].map(
        (name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const,
    );
    Object.defineProperty(globalThis, "GPUBufferUsage", {
        configurable: true,
        value: { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8 },
    });
    Object.defineProperty(globalThis, "GPUTextureUsage", {
        configurable: true,
        value: { COPY_SRC: 1 },
    });
    Object.defineProperty(globalThis, "GPUMapMode", { configurable: true, value: { READ: 1 } });
    const slots: ControlledSlot[] = [];
    const copies: unknown[][] = [];
    const fake = fakeDevice({
        limits: { maxBufferSize: 1 << 20 },
        createCommandEncoder: () => ({
            copyBufferToBuffer: (...args: unknown[]) => void copies.push(args),
            copyTextureToBuffer: (...args: unknown[]) => void copies.push(args),
            finish: () => ({}),
        }),
        queue: { submit() {} },
        createBuffer(descriptor: GPUBufferDescriptor) {
            let data = new ArrayBuffer(Number(descriptor.size));
            let mapping = Promise.withResolvers<void>();
            const buffer = {
                size: Number(descriptor.size),
                mapState: "unmapped",
                mapAsync() {
                    mapping = Promise.withResolvers<void>();
                    buffer.mapState = "pending";
                    return mapping.promise;
                },
                getMappedRange: () => data,
                unmap() {
                    // A device detaches what it mapped; a result that kept it would read this.
                    new Uint8Array(data).fill(0);
                    buffer.mapState = "unmapped";
                },
                destroy() {
                    slot.destroyed = true;
                    buffer.mapState = "unmapped";
                },
            };
            const slot: ControlledSlot = {
                buffer: buffer as unknown as GPUBuffer,
                resolve(bytes) {
                    data = Uint8Array.from(bytes).buffer;
                    buffer.mapState = "mapped";
                    mapping.resolve();
                },
                reject: (error) => mapping.reject(error),
                destroyed: false,
            };
            world.own(slot.buffer);
            slots.push(slot);
            return slot.buffer;
        },
    });
    const world = fakeGpuWorld(fake.device);
    try {
        await body(world, slots, fake, copies);
    } finally {
        world.dispose();
        for (const [name, descriptor] of descriptors) {
            if (descriptor) Object.defineProperty(globalThis, name, descriptor);
            else Reflect.deleteProperty(globalThis, name);
        }
    }
}
