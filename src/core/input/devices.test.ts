import { expect, test } from "bun:test";
import {
    blurCanvas,
    createApp,
    Devices,
    focusCanvas,
    InputPlugin,
    type PointerLock,
    pointerMove,
    pointerWheel,
    pressButton,
    pressKey,
    releaseButton,
    releaseKey,
    requirePointerLock,
    resizeViewport,
    type System,
    setInputEnabled,
    Time,
    touchPoint,
    Viewports,
    World,
} from "@dylanebert/shallot";
import { sizeView, type View } from "@dylanebert/shallot/rendering";
import { OverlayCanvases } from "../../dom/overlay-canvases";
import { declaredHost } from "./browser.fixture";
import {
    BrowserInputPlugin,
    createBrowserInputPlugin,
    type InputHost,
    releasePointerLock,
    requestPointerLock,
} from "./host.web";

function inputState(): World {
    const world = new World();
    for (const system of InputPlugin.systems ?? []) world.addSystem(system, InputPlugin.name);
    return world;
}

function browserInputState(): World {
    const world = inputState();
    for (const system of BrowserInputPlugin.systems ?? [])
        world.addSystem(system, BrowserInputPlugin.name);
    return world;
}

function browserInputStateWith(host: InputHost): World {
    const world = inputState();
    const plugin = createBrowserInputPlugin(host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    return world;
}

test("another world's overlay does not grant keyboard focus", () => {
    const fixture = declaredHost();
    const world = browserInputStateWith(fixture.host);
    const other = inputState();
    const control = {};
    const overlay = { contains: () => true } as unknown as HTMLElement;
    try {
        other.resource(OverlayCanvases).set(overlay, fixture.canvas);
        world.step(0);
        fixture.window.emit("pointerdown", { target: control });
        fixture.window.emit("keydown", { code: "KeyW" });
        expect(world.resource(Devices).focused).toBe(-1);
        expect(world.resource(Devices).keys.held.size).toBe(0);
        world.resource(OverlayCanvases).set(overlay, {} as HTMLElement);
        fixture.window.emit("pointerdown", { target: control });
        expect(world.resource(Devices).focused).toBe(-1);
    } finally {
        world.dispose();
        other.dispose();
    }
});

test("the page neither scrolls, zooms nor opens a menu over a bound canvas, until disposal", () => {
    const page = declaredHost();
    const world = browserInputStateWith(page.host);
    world.step(0);
    expect(page.canvas.style.touchAction).toBe("none");
    for (const type of ["wheel", "contextmenu"]) {
        let prevented = false;
        page.emitCanvas(type, { deltaY: 0, preventDefault: () => (prevented = true) });
        expect({ type, prevented }).toEqual({ type, prevented: true });
    }
    world.dispose();
    expect(page.canvas.style.touchAction).toBe("auto");
});

test("a press after a release the page never heard replaces the buttons held", () => {
    const page = declaredHost();
    const world = browserInputStateWith(page.host);
    world.step(0);
    const { pointer } = world.resource(Devices);
    for (const buttons of [1, 2])
        page.emitCanvas("pointerdown", {
            pointerId: 1,
            pointerType: "mouse",
            buttons,
            preventDefault() {},
        });
    expect([pointer.left, pointer.right]).toEqual([false, true]);
    world.dispose();
});

test("event records are reused after a draw, and another World's are its own", () => {
    const world = inputState();
    const other = inputState();
    const produce = () => {
        pressButton(world, "right");
        pointerMove(world, 1, 2, 3, 4);
        pointerWheel(world, 5);
        touchPoint(world, 1, 6, 7);
        const { pointer, touch } = world.resource(Devices);
        return [pointer.buttonEvents[0], pointer.motion[0], pointer.wheel[0], touch.events[0]];
    };
    const first = produce();
    expect(first).not.toContain(undefined);
    const { pointer, touch } = other.resource(Devices);
    expect([pointer.buttonEvents, pointer.motion, pointer.wheel, touch.events].flat()).toEqual([]);
    touchPoint(world, 1, 6, 7, false);
    releaseButton(world, "right");
    expect(world.resource(Devices).pointer.right).toBe(false);
    world.step(0);
    for (const [i, record] of produce().entries()) expect(record).toBe(first[i]);
    world.dispose();
    other.dispose();
});

function replaceGlobal(name: "document" | "window", value: unknown): () => void {
    const prior = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { configurable: true, value });
    return () => {
        if (prior) Object.defineProperty(globalThis, name, prior);
        else Reflect.deleteProperty(globalThis, name);
    };
}

test("line- and page-mode wheel deltas reach readers in CSS pixels, and a browser's own pixel conversion stands", () => {
    const fixture = declaredHost();
    Object.assign(fixture.canvas, { clientHeight: 600 });
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    // Firefox reports a line-mode notch as pixels once deltaY is read before deltaMode.
    const firefoxNotch = () => {
        let mode: number | null = null;
        return {
            get deltaMode() {
                mode ??= 1;
                return mode;
            },
            get deltaY() {
                mode ??= 0;
                return mode === 1 ? 3 : 57;
            },
            preventDefault() {},
        };
    };
    try {
        world.step(0);
        const pointer = world.resource(Devices).pointer;
        fixture.emitCanvas("wheel", { deltaY: 3, deltaMode: 1, preventDefault() {} });
        fixture.emitCanvas("wheel", { deltaY: -1, deltaMode: 2, preventDefault() {} });
        fixture.emitCanvas("wheel", firefoxNotch());
        expect(pointer.wheel.map(({ delta }) => delta)).toEqual([48, -600, 57]);
    } finally {
        world.dispose();
    }
});

test("a browser adapter setup exception unwinds its listeners and canvas capture effects", () => {
    const fixture = declaredHost({ failOn: "wheel" });
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    expect(() => world.step(0)).toThrow(
        'System "BrowserInput/browser" threw: fixture listener failure',
    );
    expect([fixture.listenerCount(), fixture.canvas.style.touchAction]).toEqual([0, "auto"]);
    world.dispose();
});

test("a game simulation system disabling input releases pointer lock in the same step", async () => {
    const fixture = declaredHost();
    const browser = createBrowserInputPlugin(fixture.host);
    let disable = false;
    const app = await createApp({
        defaults: false,
        plugins: [
            { ...InputPlugin, systems: [...InputPlugin.systems!, ...browser.systems] },
            {
                name: "Game",
                systems: [
                    {
                        group: "simulation",
                        update: (world) => {
                            if (disable) setInputEnabled(world, false);
                        },
                    },
                ],
            },
        ],
    });
    try {
        app.world.step(0);
        requestPointerLock(app.world);
        fixture.emitLockChange();
        expect(app.world.resource(Devices).pointer.lock.status).toBe("locked");
        disable = true;
        app.world.step(0);
        expect(fixture.lock.element).toBeNull();
        expect(fixture.releaseCount).toBe(1);
    } finally {
        app.dispose();
    }
});

const LockControlSystem: System = {
    name: "lock-control",
    group: "simulation",
    setup(world) {
        requirePointerLock(world, true);
        world.onDispose(() => releasePointerLock(world));
    },
    update() {},
};

test("a controller's lock intent works without browser globals and releases through the host adapter", () => {
    const controlled = inputState();
    controlled.addSystem(LockControlSystem, "Controller");
    controlled.step(0);
    const controlledDevices = controlled.resource(Devices);
    if (!controlledDevices.requireLock)
        throw new Error("Player did not retain its lock gate without a browser producer");
    controlled.dispose();
    if (controlledDevices.requireLock)
        throw new Error("Player disposal did not clear its lock intent");

    const fixture = declaredHost();
    const world = inputState();
    const _devices = world.resource(Devices);
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    world.addSystem(LockControlSystem, "Controller");
    world.step(0);
    pressButton(world, "left");
    if (_devices.pointer.left) throw new Error("Player lock gate did not hold before engagement");
    requestPointerLock(world);
    fixture.emitLockChange();
    pressButton(world, "left");
    if (!_devices.pointer.left) throw new Error("Player lock gate did not open after engagement");
    world.dispose();
    if (fixture.releaseCount !== 1)
        throw new Error("Player disposal did not release through the adapter");
});

test("a World with the plain input owner binds no browser listeners where browser globals exist", () => {
    let queried = 0;
    let listeners = 0;
    const canvas = {
        style: { touchAction: "" },
        addEventListener: () => listeners++,
    } as unknown as HTMLCanvasElement;
    const restoreDocument = replaceGlobal("document", {
        querySelectorAll: () => {
            queried++;
            return [canvas];
        },
        addEventListener: () => listeners++,
    });
    const restoreWindow = replaceGlobal("window", {
        addEventListener: () => listeners++,
    });
    const world = inputState();
    try {
        world.step(0);
        pressKey(world, "KeyW");
        world.step(Time.FIXED_DT);
        if (!world.resource(Devices).keys.held.has("KeyW"))
            throw new Error("application input was lost");
        if (queried !== 0 || listeners !== 0)
            throw new Error("host producer was composed implicitly");
    } finally {
        world.dispose();
        restoreWindow();
        restoreDocument();
    }
});

test("the default host drives the page's own canvases and releases only the lock on them", () => {
    const page = declaredHost();
    let exits = 0;
    const document = Object.assign(page.document, {
        querySelectorAll: () => page.canvases,
        exitPointerLock: () => {
            exits++;
            page.exitLock();
        },
    });
    Object.assign(page.canvas, {
        requestPointerLock: () => {
            page.lock.element = page.canvas;
        },
    });
    const restoreDocument = replaceGlobal("document", document);
    const restoreWindow = replaceGlobal("window", page.window);
    const world = browserInputState();
    try {
        world.step(0);
        const { pointer } = world.resource(Devices);
        pressButton(world, "left");
        expect(pointer.left).toBe(true);
        requestPointerLock(world);
        page.emitLockChange();
        expect(pointer.lock.status).toBe("locked");
        releasePointerLock(world);
        expect(pointer.lock.status).toBe("unlocked");
        expect(exits).toBe(1);
        releasePointerLock(world);
        expect(exits).toBe(1);
    } finally {
        world.dispose();
        restoreWindow();
        restoreDocument();
    }
});

test("a lock goes to a canvas that supports it, and none supporting it is reported, not asked for", () => {
    const page = declaredHost({ canvasCount: 2 });
    let supported = [page.canvases[1]];
    const host = {
        ...page.host,
        supportsPointerLock: (canvas: HTMLCanvasElement) => supported.includes(canvas),
    };
    const press = { pointerId: 1, pointerType: "mouse", buttons: 1, preventDefault() {} };
    const world = browserInputStateWith(host);
    world.step(0);
    const { lock } = world.resource(Devices).pointer;
    expect(lock).toEqual({ status: "unlocked", refusal: null });
    page.emitCanvas("pointerdown", press);
    requestPointerLock(world);
    expect(page.lock.element).toBe(page.canvases[1]);
    page.exitLock();
    supported = [];
    const unsupported: PointerLock = {
        status: "unsupported",
        refusal: "canvas has no requestPointerLock",
    };
    requestPointerLock(world);
    expect(lock).toEqual(unsupported);
    world.dispose();
    const second = browserInputStateWith(host);
    second.step(0);
    expect(second.resource(Devices).pointer.lock).toEqual(unsupported);
    supported = [page.canvas];
    requestPointerLock(second);
    expect(page.requestCount).toBe(1);
    second.dispose();
});

test("composing the browser input producer without host globals preserves the plain input owner's transitions", () => {
    const restoreDocument = replaceGlobal("document", undefined);
    const restoreWindow = replaceGlobal("window", undefined);
    const world = browserInputState();
    let pressed = false;
    let released = false;
    world.addSystem({
        group: "simulation",
        update(s: World) {
            const keys = s.resource(Devices).keys;
            pressed ||= keys.pressed.has("KeyW");
            released ||= keys.released.has("KeyW");
        },
    });
    try {
        world.step(0);
        pressKey(world, "KeyW");
        world.step(Time.FIXED_DT);
        releaseKey(world, "KeyW");
        world.step(0);
        if (!pressed || !released || world.resource(Devices).keys.held.has("KeyW"))
            throw new Error("browser composition lost shared input transitions");
    } finally {
        world.dispose();
        restoreWindow();
        restoreDocument();
    }
});

test("a draw system reads the frame's edges and deltas before they clear", () => {
    const world = inputState();
    const seen: number[][] = [];
    world.addSystem({
        group: "draw",
        update(s: World) {
            const { keys, pointer } = s.resource(Devices);
            seen.push([keys.pressed.size, pointer.scroll]);
        },
    });
    pressKey(world, "KeyW");
    pointerWheel(world, 7);
    world.step(0);
    world.step(0);
    expect(seen).toEqual([
        [1, 7],
        [0, 0],
    ]);
    world.dispose();
});

test("a World-scoped viewport row supplies CSS size and DPR to sizeView through backingSize", () => {
    const world = inputState();
    resizeViewport(world, 0, 100, 50, 2);
    const canvas = {
        clientHeight: 0,
        clientWidth: 0,
        height: 0,
        style: { imageRendering: "" },
        width: 0,
    } as unknown as HTMLCanvasElement;
    const view = {
        canvas,
        clientHeight: 0,
        clientWidth: 0,
        context: null,
        depth: null,
        framebuffer: null,
        height: 0,
        sampledClientHeight: 0,
        sampledClientWidth: 0,
        sampledDpr: (typeof window === "undefined" ? 1 : window.devicePixelRatio) || 1,
        present: null,
        slot: 0,
        camera: world.ref(0),
        viewportIndex: 0,
        width: 0,
    } as View;
    sizeView(world, 1, view);
    if (canvas.width !== 200 || canvas.height !== 100)
        throw new Error(`expected 200x100 backing, got ${canvas.width}x${canvas.height}`);
    world.dispose();
});

test("a normalized pointer coordinate follows its canvas's size, and stays in [0, 1] off it, before layout and at no position", () => {
    const world = inputState();
    const { pointer } = world.resource(Devices);
    const at = (x: number, y: number) => {
        pointerMove(world, x, y);
        return [pointer.normalizedX, pointer.normalizedY];
    };
    focusCanvas(world, 0);
    expect(at(50, 25)).toEqual([0, 0]);
    resizeViewport(world, 0, 100, 50, 1);
    expect(at(50, 25)).toEqual([0.5, 0.5]);
    resizeViewport(world, 1, 400, 200, 2);
    resizeViewport(world, 0, 200, 100, 1);
    expect(at(50, 25)).toEqual([0.25, 0.25]);
    expect(at(-10, 110)).toEqual([0, 1]);
    expect(at(Number.NaN, Number.NaN)).toEqual([0, 0]);
    world.dispose();
});

test("an injected press or first touch focuses the pointer's canvas, or the only one there is", () => {
    for (const press of [
        (world: World) => pressButton(world, 0),
        (world: World) => touchPoint(world, 1, 5, 5),
    ]) {
        const world = inputState();
        const d = world.resource(Devices);
        press(world);
        expect(d.focused).toBe(-1);
        blurCanvas(world);
        resizeViewport(world, 0, 100, 50, 1);
        setInputEnabled(world, false);
        press(world);
        pressKey(world, "KeyW");
        expect([d.focused, d.pointer.left, d.touch.count]).toEqual([-1, false, 0]);
        expect(d.keys.held.size).toBe(0);
        setInputEnabled(world, true);
        press(world);
        expect([d.focused, d.pointer.left]).toEqual([0, true]);
        blurCanvas(world);
        resizeViewport(world, 1, 200, 50, 1);
        pointerMove(world, { x: 50, y: 0, canvasIndex: 1 });
        // A move that names no canvas stays on the last one named.
        pointerMove(world, 100, 0);
        expect(d.pointer.normalizedX).toBe(0.5);
        press(world);
        expect(d.focused).toBe(1);
        world.dispose();
    }
    const world = inputState();
    resizeViewport(world, 0, 100, 50, 1);
    resizeViewport(world, 1, 100, 50, 1);
    pressButton(world, 1);
    expect(world.resource(Devices).pointer.middle).toBe(true);
    expect(world.resource(Devices).focused).toBe(-1);
    // A later finger is part of the first one's gesture.
    touchPoint(world, 1, 5, 5);
    focusCanvas(world, 1);
    world.resource(Devices).focused = 0;
    touchPoint(world, 2, 5, 5);
    expect(world.resource(Devices).focused).toBe(0);
    world.dispose();
});

test("two Worlds hold independent per-canvas viewport records", () => {
    const first = inputState();
    const second = inputState();
    resizeViewport(first, 0, 320, 180, 1);
    resizeViewport(second, 0, 640, 360, 2);
    const a = first.resource(Viewports).get(0);
    const b = second.resource(Viewports).get(0);
    if (a?.cssWidth !== 320 || a?.cssHeight !== 180 || a?.dpr !== 1)
        throw new Error("first viewport row was changed");
    if (b?.cssWidth !== 640 || b?.cssHeight !== 360 || b?.dpr !== 2)
        throw new Error("second viewport row was changed");
    first.dispose();
    second.dispose();
});
