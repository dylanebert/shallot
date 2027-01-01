import { expect, test } from "bun:test";
import { drawingBounds } from "./draw-set";

test("the draw cube reaches 1000 m about the eye, and widens to include shadow casters on a wide view", () => {
    const near = drawingBounds([0, 43, 246], [0, -0.17, -0.98], 16 / 9);
    expect(near.lowerBound).toEqual({ x: -1000, y: -957, z: -754 });
    expect(near.upperBound).toEqual({ x: 1000, y: 1043, z: 1246 });
    const wide = drawingBounds([0, 0, 0], [0, 0, -1], 40);
    // The final Box3D shadow slice is bounded by a sphere swept 50 m toward the sun.
    const start = 0.5 * 10 * 8 ** 0.75 + 0.5 * (10 + 70 * 0.75);
    const height = 80 * Math.tan(Math.PI / 6);
    const radius = Math.hypot((80 - start) / 2, height, height * 40);
    expect(wide.lowerBound.x).toBe(-radius);
    expect(wide.upperBound.x).toBe(radius + 25 / Math.hypot(0.5, 0.8, 0.4));
    expect(wide.lowerBound.z).toBe(-(start + 80) / 2 - radius);
});
