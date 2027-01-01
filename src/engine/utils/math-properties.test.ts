import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import {
    clamp,
    composeMat4,
    decomposeMat4,
    invertMat4,
    lerp,
    lookAt,
    lookAtPacked,
    lookAtRotation,
    multiplyMat4,
    orthographic,
    perspective,
    qRotate,
    quatToEuler,
    slerp,
} from "./math";

type Vec3 = [number, number, number];
type Quat = [number, number, number, number];
const draw = randomFrom(7);
const signed = (scale = 1) => (draw(2 ** 30) / 2 ** 29 - 1) * scale;
const vector = (scale: number): Vec3 => [signed(scale), signed(scale), signed(scale)];
const rotation = (): Quat => {
    const q: Quat = [signed(), signed(), signed(), signed()];
    const length = Math.hypot(...q);
    return q.map((c) => c / length) as Quat;
};
const times = <T>(count: number, make: () => T) => Array.from({ length: count }, make);
function near(got: ArrayLike<number>, want: ArrayLike<number>, within = 1e-4): void {
    const off = Math.max(...Array.from(got, (value, i) => Math.abs(value - want[i]!)));
    if (got.length !== want.length || !(off <= within))
        expect(Array.from(got), `within ${within}`).toEqual(Array.from(want));
}
/** A point through a column-major matrix, divided by its w. */
function project(m: Float32Array, [x, y, z]: readonly number[]): number[] {
    const row = (i: number) => m[i]! * x! + m[i + 4]! * y! + m[i + 8]! * z! + m[i + 12]!;
    return [row(0) / row(3), row(1) / row(3), row(2) / row(3)];
}
const stale = (size = 16) => new Float32Array(size).fill(99);
const minus = (a: readonly number[], b: readonly number[]) => a.map((c, i) => c - b[i]!);
const dot = (a: readonly number[], b: readonly number[]) =>
    a.reduce((sum, c, i) => sum + c * b[i]!, 0);
const unit = (a: readonly number[]) => a.map((c) => c / Math.hypot(...a));
const IDENTITY = Array.from({ length: 16 }, (_, i) => (i % 5 === 0 ? 1 : 0));

test("clamp holds a value to its range and lerp runs through both ends", () => {
    expect([-1, 0, 2, 5, 9].map((value) => clamp(value, 0, 5))).toEqual([0, 0, 2, 5, 5]);
    expect([-1, 0, 0.25, 1, 2].map((t) => lerp(2, 6, t))).toEqual([-2, 2, 3, 6, 10]);
});

test("a composed matrix scales, rotates, then moves a point, and decomposes to what made it", () => {
    const quarter = Math.SQRT1_2;
    near(qRotate(0, 0, quarter, quarter, 1, 0, 0), [0, 1, 0]);
    near(qRotate(quarter, 0, 0, quarter, 0, 1, 0), [0, 0, 1]);
    near(qRotate(0, quarter, 0, quarter, 0, 0, 1), [1, 0, 0]);
    for (let i = 0; i < 500; i++) {
        const [move, q, point] = [vector(50), rotation(), vector(5)];
        const scale = vector(4).map((c) => Math.abs(c) + 0.1) as Vec3;
        // One mirrored axis is reported on x, whichever it was.
        if (i % 4 === 0) scale[0] *= -1;
        const matrix = composeMat4(...move, ...q, ...scale, stale());
        const scaled = point.map((c, axis) => c * scale[axis]!) as Vec3;
        const rotated = qRotate(...q, ...scaled);
        near(
            project(matrix, point),
            rotated.map((c, axis) => c + move[axis]!),
            1e-3,
        );
        const parts = decomposeMat4(matrix, stale(10));
        near(parts.subarray(0, 3), move);
        near(parts.subarray(7), scale);
        const sign = Math.sign(dot([...parts.subarray(3, 7)], q));
        near(
            parts.subarray(3, 7),
            q.map((c) => c * sign),
            1e-3,
        );
        near(decomposeMat4(matrix), parts, 0);
    }
    const flat = decomposeMat4(composeMat4(1, 2, 3, 0, 0, 0, 1, 0, 2, 3));
    expect([...flat]).toEqual([1, 2, 3, 0, 0, 0, 1, 0, 2, 3]);
});

test("a product applies its right side first, and an inverse undoes any matrix that can be undone", () => {
    for (let i = 0; i < 300; i++) {
        const affine = () => composeMat4(...vector(10), ...rotation(), 1, 2, 0.5);
        const [a, b, point] = [affine(), affine(), vector(5)];
        const product = multiplyMat4(a, b, stale());
        near(project(product, point), project(a, project(b, point)), 1e-3);
        const view = multiplyMat4(perspective(60, 1.5, 0.1), product);
        near(multiplyMat4(view, invertMat4(view, stale())), IDENTITY, 2e-3);
        near(multiplyMat4(a, invertMat4(a)), IDENTITY, 1e-4);
    }
    const rank = Float32Array.from({ length: 16 }, (_, i) => i + 1);
    for (const singular of [new Float32Array(16), rank])
        expect([...invertMat4(singular, stale())]).toEqual(Array(16).fill(0));
});

test("slerp turns at an even rate along the shorter way, through both ends", () => {
    const about = (angle: number): Quat => [0, Math.sin(angle / 2), 0, Math.cos(angle / 2)];
    for (const [from, to] of [
        [0, 2],
        [0.5, 0.51],
        [1, 1],
        [-1, 1.5],
    ] as const)
        for (const t of [0, 0.25, 0.5, 1]) {
            const want = about(from + (to - from) * t);
            near(slerp(...about(from), ...about(to), t), want, 1e-6);
            const negated = about(to).map((c) => -c) as Quat;
            near(slerp(...about(from), ...negated, t), want, 1e-6);
        }
    for (let i = 0; i < 9; i++) {
        const args = [0, 0, 0, 1, 0, 0, 0, 1, 0.5] as [...Quat, ...Quat, number];
        args[i] = Number.NaN;
        expect(() => slerp(...args)).toThrow("slerp received non-finite: from=[");
    }
});

test("a projection puts its near plane at depth 1, its far at 0 and its edges at 1, and refuses what has none", () => {
    const wide = perspective(90, 2, 0.5, stale());
    near(project(wide, [0, 0, -0.5]), [0, 0, 1]);
    near(project(wide, [20, -10, -10]), [1, -1, 0.05]);
    const box = orthographic(5, 2, 1, 11, stale());
    near(project(box, [10, -5, -1]), [1, -1, 1]);
    near(project(box, [0, 0, -11]), [0, 0, 0]);
    near(perspective(90, 2, 0.5), wide, 0);
    near(orthographic(5, 2, 1, 11), box, 0);
    for (const bad of [0, -1, Number.NaN, Infinity]) {
        expect(() => perspective(bad, 1, 1)).toThrow(`Invalid FOV: ${bad} (must be > 0)`);
        expect(() => perspective(60, bad, 1)).toThrow(`Invalid aspect ratio: ${bad} (must be > 0)`);
        expect(() => perspective(60, 1, bad)).toThrow(`Invalid near plane: ${bad} (must be > 0)`);
        expect(() => orthographic(bad, 1, 0, 1)).toThrow(
            `Invalid orthographic size: ${bad} (must be > 0)`,
        );
        expect(() => orthographic(1, bad, 0, 1)).toThrow(
            `Invalid aspect ratio: ${bad} (must be > 0)`,
        );
    }
    for (const [near, far] of [
        [1, 1],
        [Number.NaN, 1],
        [1, Infinity],
    ] as const)
        expect(() => orthographic(1, 1, near, far)).toThrow("Invalid depth planes");
});

test("looking at a target faces it with up above, from anywhere, and holds still where there is no direction", () => {
    for (const [eye, target, up] of [
        ...times(500, () => [vector(20), vector(20), vector(1)] as const),
        // Facing along up leaves the turn about it free.
        [[0, 5, 0], [0, 0, 0], undefined],
        [[0, -5, 0], [0, 0, 0], undefined],
        [
            [3, 0, 0],
            [0, 0, 0],
            [1, 0, 0],
        ],
        [
            [0, 0, 3],
            [0, 0, 0],
            [0, 0, 1],
        ],
        [
            [0, 0, 3],
            [0, 0, 0],
            [0, 0, 0],
        ],
    ] as [Vec3, Vec3, Vec3?][]) {
        const view = lookAt(...eye, ...target, ...(up ?? ([0, 1, 0] as Vec3)), stale());
        const distance = Math.hypot(...minus(eye, target));
        near(project(view, eye), [0, 0, 0], 1e-4);
        near(project(view, target), [0, 0, -distance], 1e-4);
        const q = lookAtRotation(...eye, ...target, ...(up ?? []));
        expect(Math.hypot(...q)).toBeCloseTo(1, 6);
        const forward = unit(minus(target, eye));
        near(qRotate(...q, 0, 0, -1), forward, 1e-3);
        const above = up ?? [0, 1, 0];
        if (Math.hypot(...above) === 0 || Math.abs(dot(forward, unit(above))) > 0.999) continue;
        const [right, top] = [qRotate(...q, 1, 0, 0), qRotate(...q, 0, 1, 0)];
        expect(Math.abs(dot(right, unit(above)))).toBeLessThan(1e-6);
        expect(dot(top, above)).toBeGreaterThan(0);
        near([view[0]!, view[4]!, view[8]!], right, 1e-5);
        near([view[1]!, view[5]!, view[9]!], top, 1e-5);
    }
    near(lookAt(1, 2, 3, 1, 2, 3), composeMat4(-1, -2, -3, 0, 0, 0, 1, 1, 1, 1), 0);
    near(lookAtRotation(1e9, 2, 3, 1e9, 2, 3), [0, 0, 0, 1], 1e-6);
});

test("looking and Euler angles refuse any value that is not finite, by function and by every value given", () => {
    for (let i = 0; i < 4; i++) {
        const q = [0, 0, 0, 1];
        q[i] = Number.NaN;
        expect(() => quatToEuler(...(q as Quat))).toThrow(
            `quatToEuler received non-finite: q=[${q.join(",")}]`,
        );
    }
    for (let i = 0; i < 9; i++) {
        const aim = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        aim[i] = Infinity;
        const [eye, target, up] = [0, 3, 6].map((at) => aim.slice(at, at + 3).join(","));
        const given = `received non-finite: eye=[${eye}], target=[${target}], up=[${up}]`;
        const args = aim as [...Vec3, ...Vec3, ...Vec3];
        expect(() => lookAt(...args)).toThrow(`lookAt ${given}`);
        expect(() => lookAtPacked(Float64Array.from(aim))).toThrow(`lookAt ${given}`);
        expect(() => lookAtRotation(...args)).toThrow(`lookAtRotation ${given}`);
    }
});
