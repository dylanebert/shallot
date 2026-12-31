import { expect, test } from "bun:test";
import { World } from "../../engine";
import type { WorldGpu } from "../../engine/runtime";
import { Resolution } from "./camera";
import { RenderContext } from "./render";
import { attachCanvas, sizeView, Views } from "./view";

/** Two cameras on one canvas, each sized when asked as the canvas's lowest. */
function pair(
    run: (
        canvas: HTMLCanvasElement,
        size: (eid: number) => number[],
        world: World,
        eids: number[],
    ) => void,
) {
    const usage = Object.getOwnPropertyDescriptor(globalThis, "GPUTextureUsage");
    const gpu = Object.getOwnPropertyDescriptor(navigator, "gpu");
    Object.defineProperty(globalThis, "GPUTextureUsage", { configurable: true, value: {} });
    Object.defineProperty(navigator, "gpu", {
        configurable: true,
        value: { getPreferredCanvasFormat: () => "rgba8unorm" },
    });
    const world = new World();
    world.registry.register(Resolution);
    world.attachGpu({ device: {} } as WorldGpu);
    world.resource(RenderContext).format = "rgba16float";
    const canvas = {
        clientWidth: 320,
        clientHeight: 200,
        style: {},
        getContext: () => ({ configure() {}, unconfigure() {} }),
        getBoundingClientRect: () => ({ width: canvas.clientWidth, height: canvas.clientHeight }),
    };
    try {
        const eids = [world.create(), world.create()];
        for (const eid of eids) attachCanvas(world, eid, canvas as unknown as HTMLCanvasElement);
        const size = (eid: number) => {
            const view = world.resource(Views).get(eid)!;
            sizeView(world, eid, view);
            return [view.width, view.height];
        };
        run(canvas as unknown as HTMLCanvasElement, size, world, eids);
    } finally {
        world.dispose();
        if (usage) Object.defineProperty(globalThis, "GPUTextureUsage", usage);
        else Reflect.deleteProperty(globalThis, "GPUTextureUsage");
        if (gpu) Object.defineProperty(navigator, "gpu", gpu);
        else Reflect.deleteProperty(navigator, "gpu");
    }
}

test("a camera left out while its canvas was resized and put back is sized as the canvas is", () => {
    pair((canvas, size, _world, [awake, asleep]) => {
        Object.assign(canvas, { clientWidth: 640 });
        expect(size(awake!)).toEqual([640, 200]);
        Object.assign(canvas, { clientWidth: 320 });
        expect(size(asleep!)).toEqual([320, 200]);
    });
});

test("a canvas takes its lowest camera's size back from another that differed on one axis", () => {
    pair((canvas, size, world, [first, second]) => {
        world.add(first!, Resolution, { width: 8, height: 4 });
        for (const other of [
            { width: 6, height: 4 },
            { width: 8, height: 6 },
        ]) {
            world.add(second!, Resolution, other);
            size(second!);
            expect([canvas.width, canvas.height]).toEqual([other.width, other.height]);
            size(first!);
            expect([canvas.width, canvas.height]).toEqual([8, 4]);
        }
    });
});
