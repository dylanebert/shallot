import { expect, spyOn, test } from "bun:test";
import { attachView } from "../../core/rendering";
import { World } from "../../engine";
import { comboViewSlots } from "./atlas";

test("an attached combo without a slot is skipped silently; a missing view warns", () => {
    const world = new World();
    const attached = world.create();
    const missing = world.create();
    attachView(world, attached);
    const warn = spyOn(console, "warn").mockImplementation(() => {});
    try {
        expect(comboViewSlots(world, [attached], [], [])).toBe(0);
        expect(warn).not.toHaveBeenCalled();
        expect(comboViewSlots(world, [attached, missing], [], [])).toBe(0);
        expect(warn).toHaveBeenCalledTimes(1);
        expect(warn.mock.calls[0]?.[0]).toContain("1 combo view(s) missing");
    } finally {
        warn.mockRestore();
    }
});
