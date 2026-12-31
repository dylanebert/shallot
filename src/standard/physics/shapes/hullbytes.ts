import type { Vec3 } from "../common/records";
import type { HullData } from "./hull";

const align8 = (n: number): number => (n + 7) & ~7;

export function hullByteCount(h: HullData): number {
    return (
        152 +
        align8(h.vertexCount) +
        align8(12 * h.vertexCount) +
        align8(4 * h.edgeCount) +
        align8(16 * h.faceCount) +
        align8(h.faceCount) +
        12 * align8(h.vertexCount) +
        12 * align8(h.faceCount) +
        align8(2 * h.edgeCount)
    );
}

function vector(f: Float32Array, o: number, p: Vec3): void {
    f[o] = p.x;
    f[o + 1] = p.y;
    f[o + 2] = p.z;
}

/** Writes the zero-padded b3HullData byte image, including its relative offsets. */
export function writeHullImage(
    h: HullData,
    bytes: Uint8Array,
    u: Uint32Array,
    f: Float32Array,
    hashes: BigUint64Array,
    base: number,
): void {
    const size = hullByteCount(h);
    bytes.fill(0, base, base + size);
    const r = base >>> 2;
    u[r] = 0xa87c25f3;
    u[r + 1] = 0x6b1e39d4;
    hashes[(base + 8) >>> 3] = h.hash;
    vector(f, r + 4, h.aabb.lowerBound);
    vector(f, r + 7, h.aabb.upperBound);
    f[r + 10] = h.surfaceArea;
    f[r + 11] = h.volume;
    f[r + 12] = h.innerRadius;
    vector(f, r + 13, h.center);
    vector(f, r + 16, h.centralInertia.cx);
    vector(f, r + 19, h.centralInertia.cy);
    vector(f, r + 22, h.centralInertia.cz);
    let off = 152;
    const vertices = base + off;
    u[r + 25] = h.vertexCount;
    u[r + 26] = off;
    off += align8(h.vertexCount);
    const points = (base + off) >>> 2;
    u[r + 27] = off;
    off += align8(12 * h.vertexCount);
    const edges = base + off;
    u[r + 28] = h.edgeCount;
    u[r + 29] = off;
    off += align8(4 * h.edgeCount);
    const planes = (base + off) >>> 2;
    u[r + 30] = h.faceCount;
    u[r + 31] = off;
    off += align8(16 * h.faceCount);
    const faces = base + off;
    u[r + 32] = off;
    off += align8(h.faceCount);
    const nv = align8(h.vertexCount);
    const nf = align8(h.faceCount);
    const soa = (base + off) >>> 2;
    u[r + 33] = off;
    u[r + 34] = off + 12 * nv;
    const cosineOffset = off + 12 * (nv + nf);
    u[r + 35] = cosineOffset;
    u[r + 36] = size;
    for (let i = 0; i < h.edgeCount / 2; ++i)
        f[((base + cosineOffset) >>> 2) + i] = h.edgeCosines[i];
    for (let p = 0; p < nv; ++p) {
        const pt = h.points[p < h.vertexCount ? p : 0];
        f[soa + p] = pt.x;
        f[soa + nv + p] = pt.y;
        f[soa + 2 * nv + p] = pt.z;
    }
    for (let n = 0; n < h.faceCount; ++n) {
        const normal = h.planes[n].normal;
        f[soa + 3 * nv + n] = normal.x;
        f[soa + 3 * nv + nf + n] = normal.y;
        f[soa + 3 * nv + 2 * nf + n] = normal.z;
        bytes[faces + n] = h.faces[n].edge;
        vector(f, planes + 4 * n, normal);
        f[planes + 4 * n + 3] = h.planes[n].offset;
    }
    for (let p = 0; p < h.vertexCount; ++p) {
        vector(f, points + 3 * p, h.points[p]);
        bytes[vertices + p] = h.vertices[p].edge;
    }
    for (let e = 0; e < h.edgeCount; ++e) {
        const ed = h.edges[e];
        const o = edges + 4 * e;
        bytes[o] = ed.next;
        bytes[o + 1] = ed.twin;
        bytes[o + 2] = ed.origin;
        bytes[o + 3] = ed.face;
    }
}

export function hullImage(h: HullData): Uint8Array {
    const buffer = new ArrayBuffer(hullByteCount(h));
    const bytes = new Uint8Array(buffer);
    writeHullImage(
        h,
        bytes,
        new Uint32Array(buffer),
        new Float32Array(buffer),
        new BigUint64Array(buffer),
        0,
    );
    return bytes;
}
