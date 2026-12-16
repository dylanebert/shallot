import { expect, spyOn, test } from "bun:test";
import { World } from "../../engine";
import { Camera } from "./camera";
import { initialStackedViews } from "./substrate";
import { attachView, Views } from "./view";

test("warm-up treats an active camera as the only camera on its shared target", () => {
    const world = new World();
    world.registry.register(Camera);
    const lower = world.create();
    const upper = world.create();
    world.add(lower, Camera, { active: 0 });
    world.add(upper, Camera);
    // Target ordering uses the shared target id, not the GPU attachment.
    for (const eid of [lower, upper]) {
        attachView(world, eid);
        world.resource(Views).get(eid)!.target = 1;
    }
    const warn = spyOn(console, "warn").mockImplementation(() => {});
    try {
        const stacked = initialStackedViews(world);
        expect(warn).not.toHaveBeenCalled();
        expect(stacked).toHaveLength(0);
        expect(world.resource(Views).get(upper)?.sortedIndexForTarget).toBe(0);
    } finally {
        warn.mockRestore();
    }
});
