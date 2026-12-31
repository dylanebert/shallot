import type { AABB } from "../common/records";
import type { BodyType } from "../common/types";
import { type Kernel, kernel } from "../kernel/kernel";
import type { WorldState } from "../world/world";

/** A proxy's key: its body type in the low two bits, its id above them. */
export const proxyKey = (id: number, type: BodyType): number => (id << 2) | type;

/** The kernel with `world`'s broad phase selected. */
export function broadKernel(world: WorldState): Kernel {
    const k = kernel(world.ecsState);
    k.bodySetActiveWorld(world.worldId);
    return k;
}
export function isMoved(world: WorldState, key: number): boolean {
    return broadKernel(world).broadIsMoved(key) !== 0;
}
/** Root, node count, free list and proxy count of the static, kinematic and dynamic trees. */
export function treeStates(world: WorldState): number[][] {
    const k = broadKernel(world);
    // Laying the trees out can grow memory, so the pointer is read before the buffer.
    const pointer = k.broadLayoutPtr() >>> 0;
    const layout = new Uint32Array(k.memory.buffer, pointer, 3).slice();
    return Array.from(layout, (tree, type) =>
        k.broadTreeCap(type) === 0
            ? [0, 0, -1, 0]
            : Array.from(new Int32Array(k.memory.buffer, tree, 4)),
    );
}
export function proxyCounts(world: WorldState): number[] {
    return treeStates(world).map((state) => state[3]!);
}
export function createProxy(
    world: WorldState,
    type: BodyType,
    { lowerBound: l, upperBound: u }: AABB,
    shape: number,
    force = false,
): number {
    const all = 0xffffffff;
    return broadKernel(world).broadCreateProxy(
        type,
        l.x,
        l.y,
        l.z,
        u.x,
        u.y,
        u.z,
        all,
        all,
        shape,
        Number(force),
    );
}
