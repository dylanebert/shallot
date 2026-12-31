import { expect, test } from "bun:test";
import { useWebRenderingHost } from "../../../scripts/web-host.fixture";
import { World } from "../../engine";
import type { WorldGpu } from "../../engine/runtime";
import { CameraViewport, Resolution } from "./camera";
import { RenderContext } from "./render";
import { attachCanvas, detachView, sizeView, Views } from "./view";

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
    world.registry.register(CameraViewport);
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

test("two canvases resized to one size in one frame are both sized to it", () => {
    pair((canvas, size, world, [first, second]) => {
        const beside = Object.create(canvas) as HTMLCanvasElement;
        detachView(world, second!);
        const restore = useWebRenderingHost();
        const page = Object.getOwnPropertyDescriptor(globalThis, "document");
        Object.defineProperty(globalThis, "document", {
            configurable: true,
            value: { querySelectorAll: () => [canvas, beside] },
        });
        try {
            attachCanvas(world, second!, beside);
            Object.assign(canvas, { clientWidth: 640 });
            expect(size(first!)).toEqual([640, 200]);
            expect(size(second!)).toEqual([640, 200]);
        } finally {
            restore();
            if (page) Object.defineProperty(globalThis, "document", page);
            else Reflect.deleteProperty(globalThis, "document");
        }
    });
});

test("a rectangle of no width, or on a hidden canvas, covers and draws no pixels", () => {
    pair((canvas, size, world, [eid]) => {
        const rect = { x: 40, y: 20, width: 0, height: 0 };
        world.add(eid!, CameraViewport, rect);
        expect(size(eid!)).toEqual([0, 0]);
        expect(world.resource(Views).get(eid!)!.viewport).toEqual(rect);
        world.add(eid!, CameraViewport, { ...rect, width: 8, height: 8 });
        Object.assign(canvas, { clientWidth: 0, clientHeight: 0 });
        expect(size(eid!)).toEqual([0, 0]);
        expect(world.resource(Views).get(eid!)!.viewport).toEqual({
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        });
    });
});

test("a canvas takes its lowest camera's size back from another that differed on one axis", () => {
    pair((canvas, size, world, [first, second]) => {
        world.add(first!, Resolution, { width: 8, height: 4 });
        size(first!);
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
