import type { AABB } from "../common/records";
import { kernel } from "./kernel";

export type TreeStats = { nodeVisits: number; leafVisits: number };

/** Words of one baked compound tree node. */
export const TREE_NODE_WORDS = 8;
/** Words of one node, with its proxy lanes, in the kernel's standalone tree pool. */
const POOL_WORDS = 20;
const NODE_ALLOCATED = 1;
const NODE_LEAF = 4;
/** An unallocated node: empty bounds, no child. */
const EMPTY_NODE = [
    0x7f800000, 0x7f800000, 0x7f800000, 0xff800000, 0xff800000, 0xff800000, 0xbfffffff, 0,
];

/** Bakes a tree over `boxes`, whose leaves carry their indices, as Box3D's compound nodes: bounds, then a
 * leaf's tagged proxy and index, or an internal node's first child and height. */
export function buildTree(boxes: readonly AABB[], hi: number, lo: number): Uint32Array {
    const k = kernel(undefined);
    const tree = k.standaloneTreeCreate(Math.max(boxes.length, 16)) >>> 0;
    try {
        const words = k.standaloneTreeWords(tree) >>> 0;
        for (let i = 0; i < boxes.length; i++) {
            const { lowerBound: l, upperBound: u } = boxes[i];
            new Float32Array(k.memory.buffer, words, 6).set([l.x, l.y, l.z, u.x, u.y, u.z]);
            k.standaloneTreeCall(tree, 14, 0, hi, lo, 0, i, 0, 0);
        }
        k.standaloneTreeCall(tree, 3, 1, 0, 0, 0, 0, 0, 0);
        const count = new Uint32Array(k.memory.buffer, words, 10)[9];
        const pool = new Uint32Array(
            k.memory.buffer,
            k.standaloneTreePool(tree) >>> 0,
            count * POOL_WORDS,
        );
        const nodes = new Uint32Array(count * TREE_NODE_WORDS);
        for (let i = 0; i < count; i++) {
            const p = i * POOL_WORDS,
                n = i * TREE_NODE_WORDS,
                flags = pool[p + 11];
            if (!(flags & NODE_ALLOCATED)) {
                nodes.set(EMPTY_NODE, n);
                continue;
            }
            nodes.set(pool.subarray(p, p + 6), n);
            const leaf = flags & NODE_LEAF;
            nodes[n + 6] = leaf ? 0x80000000 | pool[p + 18] : pool[p + 8];
            nodes[n + 7] = leaf ? pool[p + 8] : flags >>> 16;
        }
        return nodes;
    } finally {
        k.standaloneTreeDestroy(tree);
    }
}
