import { expect, test } from "bun:test";
import { EidColumn } from "./eid-column";
import {
    createShapeRecreationStates,
    restoreShapeRecreationState,
    shapeRecreationState,
} from "./shape-sync";

test("eid-indexed columns keep what they hold when a higher eid grows them", () => {
    const column = new EidColumn();
    column.set(3, 2 ** 40);
    column.set(500, 7);
    expect([3, 4, 500, 9999].map((eid) => column.get(eid))).toEqual([2 ** 40, 0, 7, 0]);
    column.delete(9999);
    column.delete(3);
    expect(column.get(3)).toBe(0);

    const states = createShapeRecreationStates();
    const row = Float64Array.from({ length: 16 }, (_, i) => i);
    restoreShapeRecreationState(states, 3, row);
    restoreShapeRecreationState(states, 500, row.toReversed());
    expect(shapeRecreationState(states, 3)).toEqual(row);
    expect(shapeRecreationState(states, 4)).toBeUndefined();
    expect(shapeRecreationState(states, 500)).toEqual(row.toReversed());
});
