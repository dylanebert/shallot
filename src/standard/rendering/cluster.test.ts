import { expect, test } from "bun:test";
import {
    CLUSTER_COUNT,
    CLUSTER_X,
    CLUSTER_Y,
    CLUSTER_Z,
    type ClusterView,
    clusterAabb,
    clusterCell,
    clusterCoord,
    clusterIndex,
    lightClusters,
    sliceDepth,
} from "./cluster";

const views: ClusterView[] = [
    { perspective: true, halfW: 1.2, halfH: 0.7, near: 0.1, far: 500 },
    { perspective: true, halfW: 0.3, halfH: 0.5, near: 1, far: 8 },
    { perspective: false, halfW: 8, halfH: 4, near: 0, far: 100 },
    { perspective: false, halfW: 2, halfH: 3, near: -1000, far: 1000 },
];

test("clusters number tile by tile, each tile's depths together, and every index is used once", () => {
    const seen = new Set<number>();
    for (let y = 0; y < CLUSTER_Y; y++)
        for (let x = 0; x < CLUSTER_X; x++)
            for (let z = 0; z < CLUSTER_Z; z++) {
                const index = clusterIndex(x, y, z);
                expect(clusterCoord(index)).toEqual({ x, y, z });
                if (z) expect(index).toBe(clusterIndex(x, y, z - 1) + 1);
                seen.add(index);
            }
    expect(seen.size).toBe(CLUSTER_COUNT);
    expect(Math.max(...seen)).toBe(CLUSTER_COUNT - 1);
});

test("depth slices run from near to far, by equal ratios in perspective and equal steps without it", () => {
    for (const view of views) {
        const depths = Array.from({ length: CLUSTER_Z + 1 }, (_, z) => sliceDepth(view, z));
        expect(depths[0]).toBeCloseTo(view.near, 9);
        expect(depths[CLUSTER_Z]).toBeCloseTo(view.far, 9);
        const step = (z: number) =>
            view.perspective ? depths[z + 1]! / depths[z]! : depths[z + 1]! - depths[z]!;
        for (let z = 0; z < CLUSTER_Z; z++) expect(step(z)).toBeCloseTo(step(0), 9);
    }
});

test("a fragment looks up the cluster whose bounds hold it, and one outside the view the nearest", () => {
    for (const view of views)
        for (const fx of [0.01, 0.26, 0.5, 0.99])
            for (const fy of [0.02, 0.35, 0.98])
                for (const along of [0.01, 0.3, 0.77, 0.99]) {
                    const depth = view.near + (view.far - view.near) * along ** 2;
                    const { near, far, perspective } = view;
                    const at = (d: number, slot = 0) =>
                        clusterCell(fx, fy, d, near, far, perspective, slot);
                    const { x, y, z } = clusterCoord(at(depth));
                    const { min, max } = clusterAabb(view, x, y, z);
                    const spread = perspective ? depth : 1;
                    // Pixel rows run down and view space runs up.
                    const point = [
                        (fx * 2 - 1) * view.halfW * spread,
                        (1 - fy * 2) * view.halfH * spread,
                        -depth,
                    ];
                    for (const [axis, value] of point.entries()) {
                        const slack = 1e-5 * Math.max(1, Math.abs(value));
                        expect(value).toBeGreaterThanOrEqual(min[axis]! - slack);
                        expect(value).toBeLessThanOrEqual(max[axis]! + slack);
                    }
                    expect(at(depth, 3)).toBe(at(depth) + 3 * CLUSTER_COUNT);
                    expect(clusterCoord(at(far * 2))).toEqual({ x, y, z: CLUSTER_Z - 1 });
                    expect(clusterCoord(at(near + (far - near) * 1e-9))).toEqual({ x, y, z: 0 });
                }
    const [view] = views;
    expect(clusterCell(1, 0, 1, view!.near, view!.far, true, 0)).toBe(
        clusterCell(0.999, 0.001, 1, view!.near, view!.far, true, 0),
    );
});

test("a light lists in the clusters its sphere touches, the cluster it only reaches the edge of included", () => {
    const view = views[2]!;
    const { min, max } = clusterAabb(view, 3, 4, 5);
    const inside = min.map((lo, axis) => (lo + max[axis]!) / 2) as [number, number, number];
    expect(lightClusters(view, inside, 1e-3)).toEqual([clusterIndex(3, 4, 5)]);
    const beside: [number, number, number] = [max[0] + 0.5, inside[1], inside[2]];
    expect(lightClusters(view, beside, 0.5)).toContain(clusterIndex(3, 4, 5));
    expect(lightClusters(view, beside, 0.49)).not.toContain(clusterIndex(3, 4, 5));
});
