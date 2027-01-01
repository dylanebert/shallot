import { expect, test } from "bun:test";
import { World } from "../../engine";
import { SEGMENT_FLOATS } from "./pipeline";
import { drawArrow, drawLine, drawWireBox, GizmoAsset, push, segmentState } from "./segments";

test("segments staged before growth keep their bytes and layers", () => {
    const world = new World();
    try {
        const state = segmentState(world);
        const count = 17_000;
        for (let i = 0; i < count; i++) push(state, i, 0, 0, 1, 0, 0, 1, i, 0, i);
        expect(state.capacity).toBeGreaterThan(count);
        for (const i of [0, 16_383, count - 1]) {
            expect(state.f32[i * SEGMENT_FLOATS]).toBe(i);
            expect(state.u32[i * SEGMENT_FLOATS + 7]).toBe(i);
            expect(state.layers[i]).toBe(i);
        }
    } finally {
        world.dispose();
    }
});

test("an asset appends each drawn segment with no authored width", () => {
    const asset = new GizmoAsset();
    drawLine(asset, [0, 0, 0], [1, 0, 0], 0xffffff);
    expect(asset.segments.count).toBe(1);
    expect(asset.segments.f32[3]).toBe(0);
    drawWireBox(asset, [0, 0, 0], [1, 1, 1], 0xffffff);
    expect(asset.segments.count).toBe(13);
    for (let i = 0; i < 13; i++) expect(asset.segments.f32[i * SEGMENT_FLOATS + 3]).toBe(0);
});

test("immediate line, box and arrow options stage depth bias on every primitive", () => {
    const world = new World();
    try {
        const options = { width: 3, depthBias: -0.25 };
        drawLine(world, [0, 0, 0], [1, 0, 0], 0xffffff, options);
        drawWireBox(world, [0, 0, 0], [1, 1, 1], 0xffffff, options);
        drawArrow(world, [0, 0, 0], [1, 0, 0], 0xffffff, options);
        const state = segmentState(world);
        expect(state.count).toBe(15);
        for (let i = 0; i < state.count; i++) {
            expect(state.f32[i * SEGMENT_FLOATS + 3]).toBe(3);
            expect(state.f32[i * SEGMENT_FLOATS + 12]).toBe(-0.25);
        }
        drawLine(world, [0, 0, 0], [1, 0, 0], 0xffffff);
        expect(state.f32[15 * SEGMENT_FLOATS + 12]).toBe(0);
    } finally {
        world.dispose();
    }
});

function assetWidthTypeControls(world: World, asset: GizmoAsset): void {
    drawLine(world, [0, 0, 0], [1, 0, 0], 0xffffff, { width: 3 });
    // @ts-expect-error Retained width belongs to Gizmo, not its asset.
    drawLine(asset, [0, 0, 0], [1, 0, 0], 0xffffff, 3);
    // @ts-expect-error Retained width belongs to Gizmo, not its asset.
    drawWireBox(asset, [0, 0, 0], [1, 1, 1], 0xffffff, 3);
    drawArrow(asset, [0, 0, 0], [1, 0, 0], 0xffffff, undefined, 0.3, [0, 1, 0]);
    // @ts-expect-error Retained arrows cannot author a width, even without a tipLength.
    drawArrow(asset, [0, 0, 0], [1, 0, 0], 0xffffff, 3);
    // @ts-expect-error Retained arrows skip width before tipLength and normal.
    drawArrow(asset, [0, 0, 0], [1, 0, 0], 0xffffff, 3, 0.3, [0, 1, 0]);
}
void assetWidthTypeControls;
