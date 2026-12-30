import { expect, test } from "bun:test";
import {
    blurCanvas,
    cancelTouch,
    createApp,
    Devices,
    focusCanvas,
    InputPlugin,
    pointerLockChanged,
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

test("touch events retain event-time lifecycle, release displacement and pair-local ratios", () => {
    const world = inputState();
    const other = inputState();
    try {
        const touch = world.resource(Devices).touch;
        touchPoint(world, 1, 0, 0);
        touchPoint(world, 1, 30, 12);
        touchPoint(world, 2, 130, 12);
        touchPoint(world, 2, 150, 12, false);
        cancelTouch(world, 1);
        expect(touch.events.map((e) => e.phase)).toEqual([
            "start",
            "move",
            "start",
            "move",
            "end",
            "cancel",
        ]);
        expect(touch.events[1]).toMatchObject({ count: 1, deltaX: 30, deltaY: 12, ratio: 1 });
        expect(touch.events[3]).toMatchObject({
            count: 2,
            deltaX: 10,
            deltaY: 0,
            pinchDelta: 20,
            ratio: 1.2,
        });
        expect(touch.pointerDeltaX).toBe(30);
        expect(touch.deltaX).toBe(10);
        expect(touch.pinchDelta).toBe(20);
        expect(touch.count).toBe(0);
        expect(other.resource(Devices).touch.events).toHaveLength(0);
        const pooled = touch.events[0];
        world.step(0);
        expect(touch.events).toHaveLength(0);
        touchPoint(world, 3, 0, 0);
        expect(touch.events[0]).toBe(pooled);
        blurCanvas(world);
        expect(touch.events).toHaveLength(0);
    } finally {
        world.dispose();
        other.dispose();
    }
});

test("wheel history retains mouse/contact provenance and scalar total, pooling across frames", () => {
    const world = inputState();
    const other = inputState();
    try {
        const pointer = world.resource(Devices).pointer;
        pointerWheel(world, 20);
        pressButton(world, 2);
        pointerWheel(world, 120);
        releaseButton(world, 2);
        pointerWheel(world, -10);
        touchPoint(world, 1, 0, 0);
        touchPoint(world, 2, 100, 0);
        pointerWheel(world, 5);
        expect(pointer.wheel).toEqual([
            { delta: 20, buttons: 0, contacts: 0 },
            { delta: 120, buttons: 4, contacts: 0 },
            { delta: -10, buttons: 0, contacts: 0 },
            { delta: 5, buttons: 0, contacts: 2 },
        ]);
        expect(pointer.scroll).toBe(135);
        expect(other.resource(Devices).pointer.wheel).toHaveLength(0);
        const pooled = pointer.wheel[0];
        world.step(0);
        expect(pointer.wheel).toHaveLength(0);
        pointerWheel(world, 7);
        expect(pointer.wheel[0]).toBe(pooled);
        setInputEnabled(world, false);
        expect(pointer.wheel).toHaveLength(0);
        expect(pointer.scroll).toBe(0);
    } finally {
        world.dispose();
        other.dispose();
    }
});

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

type FixtureListener = (event: any) => void;

function fixtureTarget() {
    const listeners = new Map<string, Set<FixtureListener>>();
    return {
        addEventListener(type: string, listener: FixtureListener) {
            let entries = listeners.get(type);
            if (!entries) listeners.set(type, (entries = new Set()));
            entries.add(listener);
        },
        removeEventListener(type: string, listener: FixtureListener) {
            listeners.get(type)?.delete(listener);
        },
        emit(type: string, event: Record<string, unknown> = {}) {
            for (const listener of listeners.get(type) ?? [])
                listener(Object.assign(Object.create(event), { type }));
        },
        listenerCount() {
            let count = 0;
            for (const entries of listeners.values()) count += entries.size;
            return count;
        },
    };
}

function declaredHost(
    options: {
        failOn?: string;
        pendingLock?: boolean;
        pendingRequests?: number;
        pendingCanvas?: number;
        canvas?: HTMLCanvasElement;
        canvasCount?: number;
        lock?: { element: HTMLCanvasElement | null };
        documentTarget?: ReturnType<typeof fixtureTarget>;
    } = {},
) {
    const hostWindow = fixtureTarget();
    const hostDocument = options.documentTarget ?? fixtureTarget();
    const lock = options.lock ?? { element: null as HTMLCanvasElement | null };
    let hidden = false;
    let captured: number | null = null;
    let requestCount = 0;
    let releaseCount = 0;
    const canvasTargets = new Map<HTMLCanvasElement, ReturnType<typeof fixtureTarget>>();
    const pendingResolvers = new Map<
        HTMLCanvasElement,
        { resolve: () => void; reject: (error: unknown) => void }
    >();
    const makeCanvas = (target: ReturnType<typeof fixtureTarget>) =>
        ({
            style: { touchAction: "auto" },
            addEventListener(type: string, listener: FixtureListener) {
                if (options.failOn === type) throw new Error("fixture listener failure");
                target.addEventListener(type, listener);
            },
            removeEventListener(type: string, listener: FixtureListener) {
                target.removeEventListener(type, listener);
            },
            setPointerCapture(pointerId: number) {
                captured = pointerId;
            },
            hasPointerCapture(pointerId: number) {
                return captured === pointerId;
            },
            releasePointerCapture(pointerId: number) {
                if (captured === pointerId) captured = null;
            },
            getBoundingClientRect: () => ({ left: 10, top: 20 }),
        }) as unknown as HTMLCanvasElement;
    const canvasTarget = fixtureTarget();
    const canvas = options.canvas ?? makeCanvas(canvasTarget);
    canvasTargets.set(canvas, canvasTarget);
    const canvases = [canvas];
    for (let i = 1; i < (options.canvasCount ?? 1); i++) {
        const target = fixtureTarget();
        const extra = makeCanvas(target);
        canvasTargets.set(extra, target);
        canvases.push(extra);
    }
    const pendingCanvas = () => pendingResolvers.keys().next().value ?? null;
    const host = {
        window: Object.assign(hostWindow, { focus() {} }) as unknown as Window,
        document: Object.defineProperties(hostDocument, {
            hidden: { configurable: true, get: () => hidden },
            pointerLockElement: { configurable: true, get: () => lock.element },
        }) as unknown as Document,
        queryCanvases: () => canvases,
        supportsPointerLock: () => true,
        requestPointerLock: (requested: HTMLCanvasElement) => {
            requestCount++;
            const index = canvases.indexOf(requested);
            if (
                (options.pendingLock && requestCount === 1) ||
                (options.pendingRequests !== undefined &&
                    requestCount <= options.pendingRequests) ||
                options.pendingCanvas === index
            )
                return new Promise<void>((resolve, reject) => {
                    pendingResolvers.set(requested, { resolve, reject });
                });
            lock.element = requested;
        },
        releasePointerLock: (owned: HTMLCanvasElement) => {
            if (lock.element === owned) {
                releaseCount++;
                lock.element = null;
            }
        },
    } satisfies InputHost;
    return {
        host,
        canvas,
        canvases,
        lock,
        window: hostWindow,
        document: hostDocument,
        emitLockChange() {
            hostDocument.emit("pointerlockchange");
        },
        exitLock() {
            lock.element = null;
            hostDocument.emit("pointerlockchange");
        },
        emitCanvas(
            type: string,
            event: Record<string, unknown> = {},
            targetCanvas: HTMLCanvasElement = canvas,
        ) {
            canvasTargets
                .get(targetCanvas)
                ?.emit(type, Object.assign(Object.create(event), { target: targetCanvas }));
        },
        setHidden(value: boolean) {
            hidden = value;
        },
        rejectLock(error: unknown, targetCanvas = pendingCanvas()) {
            if (!targetCanvas) return;
            pendingResolvers.get(targetCanvas)?.reject(error);
        },
        resolveLock(targetCanvas = pendingCanvas()) {
            if (!targetCanvas) return;
            pendingResolvers.get(targetCanvas)?.resolve();
        },
        get requestCount() {
            return requestCount;
        },
        get releaseCount() {
            return releaseCount;
        },
        listenerCount() {
            let canvasListeners = 0;
            for (const target of canvasTargets.values()) canvasListeners += target.listenerCount();
            return hostWindow.listenerCount() + hostDocument.listenerCount() + canvasListeners;
        },
        captured() {
            return captured;
        },
    };
}

test("owned overlay presses keep and restore canvas keyboard focus without canvas pointer input", () => {
    const fixture = declaredHost({ canvasCount: 2 });
    const world = browserInputStateWith(fixture.host);
    const control = {};
    const overlay = { contains: (target: unknown) => target === control } as HTMLElement;
    try {
        world.step(0);
        // Ownership can be mounted after browser setup, as runApp does.
        world.resource(OverlayCanvases).set(overlay, fixture.canvases[1]);
        for (const afterBlur of [false, true]) {
            if (afterBlur) fixture.window.emit("blur");
            fixture.window.emit("pointerdown", { target: control });
            fixture.window.emit("keydown", { code: "ArrowRight" });
            const devices = world.resource(Devices);
            expect(devices.focused).toBe(1);
            expect(devices.keys.held.has("ArrowRight")).toBe(true);
            expect(devices.pointer.left).toBe(false);
            expect(devices.pointer.buttonEvents).toHaveLength(0);
            expect(devices.touch.count).toBe(0);
            expect(fixture.captured()).toBeNull();
            expect(fixture.requestCount).toBe(0);
        }
        fixture.window.emit("pointerdown", { target: {} });
        expect(world.resource(Devices).focused).toBe(-1);
        expect(world.resource(Devices).keys.held.size).toBe(0);
        fixture.window.emit("keydown", { code: "KeyW" });
        expect(world.resource(Devices).keys.held.size).toBe(0);
        world.resource(OverlayCanvases).delete(overlay);
        fixture.window.emit("pointerdown", { target: control });
        expect(world.resource(Devices).focused).toBe(-1);
    } finally {
        world.dispose();
    }
});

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

test("touch never requests pointer lock; any mouse button engages without a press edge", () => {
    const fixture = declaredHost();
    const world = browserInputStateWith(fixture.host);
    try {
        world.step(0);
        requirePointerLock(world, true);
        const down = (pointerType: string) =>
            fixture.emitCanvas("pointerdown", {
                pointerId: 1,
                pointerType,
                button: 0,
                buttons: 1,
                clientX: 30,
                clientY: 50,
                preventDefault() {},
            });
        down("touch");
        fixture.emitCanvas("click");
        expect(fixture.requestCount).toBe(0);
        down("touch");
        fixture.emitCanvas("click", { pointerType: "mouse" });
        expect(fixture.requestCount).toBe(0);
        fixture.emitCanvas("pointerdown", {
            pointerId: 2,
            pointerType: "mouse",
            button: 2,
            buttons: 2,
            clientX: 30,
            clientY: 50,
            preventDefault() {},
        });
        expect(fixture.requestCount).toBe(1);
        expect(world.resource(Devices).pointer.right).toBe(false);
        fixture.emitLockChange();
        expect(world.resource(Devices).pointer.right).toBe(true);
        expect(world.resource(Devices).pointer.buttonEvents).toEqual([]);
    } finally {
        world.dispose();
    }
});

test("the production browser adapter carries focus, pointer, touch and visibility transitions through the shared producers and tears down cleanly", () => {
    const fixture = declaredHost();
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    try {
        world.step(0);
        fixture.emitCanvas("pointerdown", {
            pointerId: 1,
            pointerType: "mouse",
            button: 0,
            buttons: 1,
            clientX: 30,
            clientY: 50,
            preventDefault() {},
        });
        fixture.window.emit("keydown", { code: "KeyW" });
        fixture.window.emit("pointermove", {
            target: fixture.canvas,
            pointerId: 1,
            buttons: 1,
            clientX: 35,
            clientY: 54,
            preventDefault() {},
        });
        fixture.emitCanvas("wheel", { target: fixture.canvas, deltaY: 7, preventDefault() {} });
        const input = world.resource(Devices);
        if (
            !input.keys.held.has("KeyW") ||
            input.focused !== 0 ||
            input.pointer.x !== 25 ||
            input.pointer.y !== 34 ||
            input.pointer.deltaX !== 5 ||
            input.pointer.deltaY !== 4 ||
            input.pointer.scroll !== 7 ||
            fixture.captured() !== 1
        )
            throw new Error("declared host events did not reach shared producers");
        fixture.emitCanvas("pointerdown", {
            pointerId: 2,
            pointerType: "touch",
            button: 0,
            buttons: 1,
            clientX: 40,
            clientY: 60,
            preventDefault() {},
        });
        if (input.touch.count !== 1 || Number(input.pointer.x) !== 30 || fixture.captured() !== 1)
            throw new Error("a touch did not reach the shared touch producer");

        fixture.setHidden(true);
        fixture.document.emit("visibilitychange");
        if (input.keys.held.has("KeyW") || Number(input.touch.count) !== 0 || input.pointer.left)
            throw new Error("visibility did not release captured input");
        focusCanvas(world, 0);
        fixture.window.emit("keydown", { code: "KeyW" });
        expect(input.keys.held.has("KeyW")).toBe(true);
        fixture.window.emit("blur");
        expect(input.keys.held.size).toBe(0);
        // Without these the page scrolls, zooms or opens a menu under the game.
        expect(fixture.canvas.style.touchAction).toBe("none");
        for (const type of ["wheel", "contextmenu"]) {
            let prevented = false;
            fixture.emitCanvas(type, { deltaY: 0, preventDefault: () => (prevented = true) });
            expect({ type, prevented }).toEqual({ type, prevented: true });
        }
        world.dispose();
        if (
            fixture.listenerCount() !== 0 ||
            fixture.canvas.style.touchAction !== "auto" ||
            fixture.captured() !== null
        )
            throw new Error("adapter teardown left listeners, capture or canvas state");
    } finally {
        world.dispose();
    }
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
    world.dispose();
    if (fixture.listenerCount() !== 0 || fixture.canvas.style.touchAction !== "auto")
        throw new Error("partial adapter setup was not unwound");
});

test("a pointer-lock promise rejection after disposal leaves the retired World and other canvases unchanged", async () => {
    const fixture = declaredHost({ pendingLock: true });
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    world.step(0);
    requestPointerLock(world);
    const input = world.resource(Devices);
    world.dispose();
    fixture.rejectLock(new Error("late refusal"));
    await Promise.resolve();
    if (input.pointer.lock.status !== "unlocked" || input.pointer.lock.refusal !== null)
        throw new Error("late lock rejection changed retired facts");
    if (fixture.releaseCount !== 0 || fixture.listenerCount() !== 0)
        throw new Error("late lock rejection crossed the retired adapter boundary");
});

test("a World recreated after disposal receives input through its own listeners and leaves none behind", () => {
    const fixture = declaredHost();
    const first = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) first.addSystem(system, plugin.name);
    first.step(0);
    first.dispose();
    const second = inputState();
    const replacement = createBrowserInputPlugin(fixture.host);
    for (const system of replacement.systems ?? []) second.addSystem(system, replacement.name);
    second.step(0);
    fixture.window.emit("keydown", { code: "KeyR" });
    if (!second.resource(Devices).keys.held.has("KeyR"))
        throw new Error("replacement adapter did not bind");
    second.dispose();
    if (fixture.listenerCount() !== 0) throw new Error("replacement adapter leaked listeners");
});

test("a DOM keyup releases an enabled World's key with an edge and leaves a disabled World's record unchanged", () => {
    const fixture = declaredHost();
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    try {
        world.step(0);
        const input = world.resource(Devices);
        fixture.window.emit("keydown", { code: "KeyW" });
        fixture.window.emit("keyup", { code: "KeyW" });
        if (input.keys.held.has("KeyW") || !input.keys.released.has("KeyW"))
            throw new Error("keyup did not release the key with an edge while enabled");
        fixture.window.emit("keydown", { code: "KeyA" });
        setInputEnabled(world, false);
        input.keys.released.clear();
        fixture.window.emit("keyup", { code: "KeyA" });
        if (input.keys.held.size !== 0 || input.keys.released.size !== 0)
            throw new Error("keyup changed the record while disabled");
    } finally {
        world.dispose();
    }
});

test("disabling input releases the pointer lock, and an enabled World keeps its lock", () => {
    const fixture = declaredHost();
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    try {
        world.step(0);
        requestPointerLock(world);
        fixture.emitLockChange();
        world.step(0);
        if (fixture.lock.element !== fixture.canvas || fixture.releaseCount !== 0)
            throw new Error("an enabled World released its lock");
        setInputEnabled(world, false);
        world.step(0);
        if (fixture.lock.element !== null || Number(fixture.releaseCount) !== 1)
            throw new Error("disabling input did not release the lock");
    } finally {
        world.dispose();
    }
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

test("releasing one World's pointer lock leaves a different World's canvas unchanged", () => {
    const firstFixture = declaredHost();
    const secondFixture = declaredHost();
    const first = inputState();
    const second = inputState();
    const firstPlugin = createBrowserInputPlugin(firstFixture.host);
    const secondPlugin = createBrowserInputPlugin(secondFixture.host);
    for (const system of firstPlugin.systems ?? []) first.addSystem(system, firstPlugin.name);
    for (const system of secondPlugin.systems ?? []) second.addSystem(system, secondPlugin.name);
    first.step(0);
    second.step(0);
    requestPointerLock(first);
    firstFixture.emitLockChange();
    first.dispose();
    if (firstFixture.releaseCount !== 1)
        throw new Error("adapter disposal did not release its own lock");
    requestPointerLock(second);
    secondFixture.emitLockChange();
    releasePointerLock(second);
    if (secondFixture.releaseCount !== 1 || firstFixture.releaseCount !== 1)
        throw new Error("lock release escaped its adapter");
    second.dispose();
});

test("after pointer-lock exit, another live adapter can lock the shared canvas", () => {
    const lock = { element: null as HTMLCanvasElement | null };
    const firstFixture = declaredHost({ lock });
    const secondFixture = declaredHost({
        canvas: firstFixture.canvas,
        documentTarget: firstFixture.document,
        lock,
    });
    const first = inputState();
    const second = inputState();
    const firstPlugin = createBrowserInputPlugin(firstFixture.host);
    const secondPlugin = createBrowserInputPlugin(secondFixture.host);
    for (const system of firstPlugin.systems ?? []) first.addSystem(system, firstPlugin.name);
    for (const system of secondPlugin.systems ?? []) second.addSystem(system, secondPlugin.name);
    first.step(0);
    second.step(0);
    requestPointerLock(first);
    firstFixture.emitLockChange();
    if (first.resource(Devices).pointer.lock.status !== "locked")
        throw new Error("first lock did not engage");
    firstFixture.exitLock();
    if (first.resource(Devices).pointer.lock.status !== "unlocked")
        throw new Error("first lock did not exit");
    requestPointerLock(second);
    secondFixture.emitLockChange();
    if (
        secondFixture.requestCount !== 1 ||
        second.resource(Devices).pointer.lock.status !== "locked"
    )
        throw new Error("second live adapter could not acquire the released canvas");
    first.dispose();
    second.dispose();
});

test("disposing a pending second-canvas pointer-lock request releases the first canvas, and its late settlement leaves a replacement adapter's lock unchanged", async () => {
    const fixture = declaredHost({ canvasCount: 2, pendingCanvas: 1 });
    const first = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) first.addSystem(system, plugin.name);
    first.step(0);

    requestPointerLock(first);
    fixture.emitLockChange();
    if (
        first.resource(Devices).pointer.lock.status !== "locked" ||
        fixture.lock.element !== fixture.canvases[0]
    )
        throw new Error("first canvas did not engage");

    fixture.emitCanvas(
        "pointerdown",
        { pointerId: 2, pointerType: "mouse", button: 0, buttons: 1, preventDefault() {} },
        fixture.canvases[1],
    );
    focusCanvas(first, 1);
    requestPointerLock(first);
    if (Number(fixture.requestCount) !== 2 || fixture.lock.element !== fixture.canvases[0])
        throw new Error("second canvas did not remain pending behind the first lock");

    first.dispose();
    if (fixture.releaseCount !== 1 || fixture.lock.element !== null)
        throw new Error("disposing the pending request did not release canvas A");

    const replacement = inputState();
    const replacementPlugin = createBrowserInputPlugin(fixture.host);
    for (const system of replacementPlugin.systems ?? [])
        replacement.addSystem(system, replacementPlugin.name);
    replacement.step(0);
    requestPointerLock(replacement);
    fixture.emitLockChange();
    if (
        replacement.resource(Devices).pointer.lock.status !== "locked" ||
        fixture.lock.element !== fixture.canvases[0]
    )
        throw new Error("replacement adapter could not reuse canvas A");

    fixture.resolveLock(fixture.canvases[1]);
    await Promise.resolve();
    if (
        replacement.resource(Devices).pointer.lock.status !== "locked" ||
        fixture.lock.element !== fixture.canvases[0] ||
        fixture.releaseCount !== 1
    )
        throw new Error("late canvas B settlement affected the replacement lock");
    replacement.dispose();
    if (Number(fixture.releaseCount) !== 2) throw new Error("replacement lock did not release");
});

test("a pointer-lock grant that arrives after adapter disposal is released", async () => {
    const fixture = declaredHost({ pendingLock: true });
    const world = inputState();
    const plugin = createBrowserInputPlugin(fixture.host);
    for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    world.step(0);
    requestPointerLock(world);
    world.dispose();

    fixture.lock.element = fixture.canvas;
    fixture.resolveLock(fixture.canvas);
    await Promise.resolve();
    if (fixture.releaseCount !== 1 || fixture.lock.element !== null)
        throw new Error("late retired grant was not released");
});

test("a retired adapter's late pointer-lock grant leaves a replacement adapter's lock held", async () => {
    const fixture = declaredHost({ pendingRequests: 1 });
    const retired = inputState();
    const retiredPlugin = createBrowserInputPlugin(fixture.host);
    for (const system of retiredPlugin.systems ?? []) retired.addSystem(system, retiredPlugin.name);
    retired.step(0);
    requestPointerLock(retired);
    retired.dispose();

    const replacement = inputState();
    const replacementPlugin = createBrowserInputPlugin(fixture.host);
    for (const system of replacementPlugin.systems ?? [])
        replacement.addSystem(system, replacementPlugin.name);
    replacement.step(0);
    requestPointerLock(replacement);
    fixture.emitLockChange();
    if (replacement.resource(Devices).pointer.lock.status !== "locked")
        throw new Error("replacement adapter did not acquire the canvas");

    fixture.lock.element = fixture.canvas;
    fixture.resolveLock(fixture.canvas);
    await Promise.resolve();
    if (
        replacement.resource(Devices).pointer.lock.status !== "locked" ||
        fixture.lock.element !== fixture.canvas ||
        fixture.releaseCount !== 0
    )
        throw new Error("late retired grant released the replacement lock");
    replacement.dispose();
    if (Number(fixture.releaseCount) !== 1) throw new Error("replacement lock did not release");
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

test("the composed browser input producer binds listeners and requests pointer lock without requiring it", () => {
    let listeners = 0;
    let requested = 0;
    const canvas = {
        style: { touchAction: "" },
        addEventListener: () => listeners++,
        requestPointerLock: () => {
            requested++;
        },
    } as unknown as HTMLCanvasElement;
    const restoreDocument = replaceGlobal("document", {
        querySelectorAll: () => [canvas],
        addEventListener: () => listeners++,
    });
    const restoreWindow = replaceGlobal("window", {
        addEventListener: () => listeners++,
    });
    const world = browserInputState();
    const _devices = world.resource(Devices);
    try {
        world.step(0);
        pressButton(world, "left");
        if (_devices.requireLock || !_devices.pointer.left)
            throw new Error("non-Player browser input unexpectedly required pointer lock");
        requestPointerLock(world);
        if (listeners === 0 || requested !== 1)
            throw new Error("browser input was not the default adapter");
    } finally {
        world.dispose();
        restoreWindow();
        restoreDocument();
    }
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

test("key press, pointer, wheel and touch facts reach the frame's readers, and a release edge follows", () => {
    const world = inputState();
    const seen: Array<{
        held: boolean;
        pressed: boolean;
        released: boolean;
        pointer: { x: number; y: number; deltaX: number; deltaY: number; scroll: number };
        left: boolean;
        touches: number;
    }> = [];
    const reader = {
        group: "simulation" as const,
        update(s: World) {
            const { keys, pointer, touch } = s.resource(Devices);
            seen.push({
                held: keys.held.has("KeyW"),
                pressed: keys.pressed.has("KeyW"),
                released: keys.released.has("KeyW"),
                pointer: {
                    x: pointer.x,
                    y: pointer.y,
                    deltaX: pointer.deltaX,
                    deltaY: pointer.deltaY,
                    scroll: pointer.scroll,
                },
                left: pointer.left,
                touches: touch.count,
            });
        },
    };
    world.addSystem(reader);
    pressKey(world, "KeyW");
    touchPoint(world, 1, 10, 20);
    pointerMove(world, 12, 24, 3, -2);
    pressButton(world, "left");
    pointerWheel(world, 7);
    world.step(Time.FIXED_DT);
    if (!seen[0]?.held || !seen[0].pressed || seen[0].released)
        throw new Error("press edge was not visible");
    expect(seen[0].pointer).toEqual({ x: 12, y: 24, deltaX: 3, deltaY: -2, scroll: 7 });
    expect(seen[0].left).toBe(true);
    expect(seen[0].touches).toBe(1);
    const d = world.resource(Devices);
    if (
        d.pointer.x !== 12 ||
        d.pointer.y !== 24 ||
        d.pointer.deltaX !== 0 ||
        d.pointer.scroll !== 0
    ) {
        // frame latches are deliberately cleared at the draw boundary; the reader above observes them.
        throw new Error("frame device deltas were not cleared");
    }
    if (d.touch.count !== 1 || !d.pointer.left) throw new Error("pointer/touch fact was lost");
    releaseKey(world, "KeyW");
    const releaseReader = {
        group: "simulation" as const,
        update(s: World) {
            if (
                !s.resource(Devices).keys.released.has("KeyW") ||
                s.resource(Devices).keys.held.has("KeyW")
            ) {
                throw new Error("release edge was not visible");
            }
        },
    };
    world.addSystem(releaseReader);
    world.step(0);
    world.dispose();
});

test("a press and release between frames latch both edges and leave the key up", () => {
    const world = inputState();
    let seen = false;
    world.addSystem({
        group: "simulation",
        update(s: World) {
            const keys = s.resource(Devices).keys;
            seen = keys.pressed.has("KeyQ") && keys.released.has("KeyQ") && !keys.held.has("KeyQ");
        },
    });
    pressKey(world, "KeyQ");
    releaseKey(world, "KeyQ");
    world.step(0);
    if (!seen) throw new Error("between-frame edges were not latched");
    world.dispose();
});

test("window blur releases held keys and pointer buttons with an edge", () => {
    const world = inputState();
    pressKey(world, "KeyW");
    pressButton(world, "left");
    blurCanvas(world);
    const input = world.resource(Devices);
    if (input.keys.held.has("KeyW") || !input.keys.released.has("KeyW"))
        throw new Error("blur did not emit a key release edge");
    if (
        input.pointer.left ||
        !input.pointer.buttonEvents.some((event) => event.button === "left" && !event.pressed)
    )
        throw new Error("blur left a pointer button held, or released it without an edge");
    world.dispose();
});

test("pointer-lock exit releases held keys and pointer buttons and records the lock refusal reason", () => {
    const world = inputState();
    const _devices = world.resource(Devices);
    pointerLockChanged(world, true);
    pressKey(world, "KeyD");
    pressButton(world, "middle");
    pointerLockChanged(world, false);
    const input = _devices;
    if (world.resource(Devices).pointer.lock.status !== "unlocked")
        throw new Error("lock status did not exit");
    pointerLockChanged(world, true);
    pointerLockChanged(world, false, "denied by browser");
    if (
        world.resource(Devices).pointer.lock.status !== "refused" ||
        _devices.pointer.lock.refusal !== "denied by browser"
    )
        throw new Error("lock refusal was not recorded");
    if (input.keys.held.has("KeyD") || !input.keys.released.has("KeyD"))
        throw new Error("lock exit did not emit a key release edge");
    if (input.pointer.middle) throw new Error("lock exit left a pointer button held");
    world.dispose();
});

test("a pointer button stays up until a required pointer lock engages", () => {
    const world = inputState();
    const _devices = world.resource(Devices);
    requirePointerLock(world, true);
    pressButton(world, "left");
    if (_devices.pointer.left) throw new Error("button crossed the lock gate");
    pointerLockChanged(world, true);
    pressButton(world, "left");
    if (!_devices.pointer.left) throw new Error("locked button did not engage");
    world.dispose();
});

test("suspension blocks pointer presses and releases, and the lock gate never holds a release", () => {
    const world = inputState();
    const pointer = world.resource(Devices).pointer;
    setInputEnabled(world, false);
    pressButton(world, "left");
    if (pointer.left) throw new Error("suspended press changed the record");
    pointer.left = true;
    releaseButton(world, "left");
    if (!pointer.left) throw new Error("suspended release changed the record");
    pointer.left = false;
    setInputEnabled(world, true);
    pressButton(world, "left");
    requirePointerLock(world, true);
    releaseButton(world, "left");
    if (pointer.left) throw new Error("release did not clear an ungated button");
    pressButton(world, "right");
    releaseButton(world, "right");
    if (pointer.right) throw new Error("gated release left a button held");
    pointerLockChanged(world, true);
    pressButton(world, "right");
    if (!pointer.right) throw new Error("locked press did not engage");
    releaseButton(world, "right");
    if (pointer.right) throw new Error("locked release did not clear");
    world.dispose();
});

test("a suspended World releases held keys with an edge, zeroes pointer and touch reads and refuses new presses", () => {
    const world = inputState();
    pressKey(world, "KeyS");
    pressButton(world, "left");
    pointerMove(world, 10, 20, 4, 3);
    pointerWheel(world, 5);
    touchPoint(world, 1, 30, 40);
    const input = world.resource(Devices);
    expect({
        left: input.pointer.left,
        deltaX: input.pointer.deltaX,
        deltaY: input.pointer.deltaY,
        scroll: input.pointer.scroll,
        touches: input.touch.count,
    }).toEqual({ left: true, deltaX: 4, deltaY: 3, scroll: 5, touches: 1 });
    setInputEnabled(world, false);
    if (input.enabled || input.keys.held.has("KeyS") || !input.keys.released.has("KeyS"))
        throw new Error("suspension did not neutralize the key with an edge");
    expect({
        left: input.pointer.left,
        deltaX: input.pointer.deltaX,
        deltaY: input.pointer.deltaY,
        scroll: input.pointer.scroll,
        touches: input.touch.count,
    }).toEqual({ left: false, deltaX: 0, deltaY: 0, scroll: 0, touches: 0 });
    pressKey(world, "KeyQ");
    if (input.keys.held.has("KeyQ")) throw new Error("suspended producer changed the record");
    world.dispose();
});

test("suspending one World leaves a second World's device record unchanged", () => {
    const first = inputState();
    const second = inputState();
    pressKey(first, "KeyW");
    pressKey(second, "KeyW");
    setInputEnabled(first, false);
    if (first.resource(Devices).enabled || first.resource(Devices).keys.held.has("KeyW"))
        throw new Error("first World did not suspend");
    if (!second.resource(Devices).enabled || !second.resource(Devices).keys.held.has("KeyW"))
        throw new Error("second World was affected by suspension");
    first.dispose();
    second.dispose();
});

test("interleaved producer calls on two Worlds keep each World's edges and held keys", () => {
    const a = inputState();
    const b = inputState();
    pressKey(a, "KeyW");
    pressKey(b, "KeyW");
    pressKey(a, "KeyA");
    a.step(Time.FIXED_DT);
    b.step(Time.FIXED_DT);
    expect([...a.resource(Devices).keys.held].sort()).toEqual(["KeyA", "KeyW"]);
    expect([...b.resource(Devices).keys.held]).toEqual(["KeyW"]);
    releaseKey(a, "KeyW");
    expect([...a.resource(Devices).keys.held]).toEqual(["KeyA"]);
    expect([...a.resource(Devices).keys.released]).toEqual(["KeyW"]);
    expect([...b.resource(Devices).keys.held]).toEqual(["KeyW"]);
    expect([...b.resource(Devices).keys.released]).toEqual([]);
    releaseKey(b, "KeyW");
    expect([...b.resource(Devices).keys.held]).toEqual([]);
    expect([...b.resource(Devices).keys.released]).toEqual(["KeyW"]);
    a.dispose();
    b.dispose();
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

test("the normalized pointer coordinate uses the World-scoped viewport row after resize", () => {
    const world = inputState();
    const _devices = world.resource(Devices);
    resizeViewport(world, 0, 100, 50, 1);
    focusCanvas(world, 0);
    pointerMove(world, 50, 25);
    if (_devices.pointer.normalizedX !== 0.5 || _devices.pointer.normalizedY !== 0.5)
        throw new Error("initial normalized pointer coordinate was wrong");
    resizeViewport(world, 1, 400, 200, 2);
    if (_devices.pointer.normalizedX !== 0.5 || _devices.pointer.normalizedY !== 0.5)
        throw new Error("another canvas changed the normalized pointer coordinate");
    resizeViewport(world, 0, 200, 100, 1);
    if (
        world.resource(Devices).pointer.normalizedX !== 0.25 ||
        world.resource(Devices).pointer.normalizedY !== 0.25
    )
        throw new Error("normalized pointer coordinate did not follow resize");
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

function edgeReader(world: World) {
    const frames: Array<{
        left: boolean;
        touches: number;
        pressed?: { x: number; y: number };
        released?: { x: number; y: number };
    }> = [];
    world.addSystem({
        group: "simulation",
        update(s: World) {
            const { pointer, touch } = s.resource(Devices);
            const left = pointer.buttonEvents.filter((event) => event.button === "left");
            const pressed = left.find((event) => event.pressed);
            const released = left.find((event) => !event.pressed);
            frames.push({
                left: pointer.left,
                touches: touch.count,
                pressed: pressed && { x: pressed.x, y: pressed.y },
                released: released && { x: released.x, y: released.y },
            });
        },
    });
    return frames;
}

test("a mouse press and release between two frames reach a simulation reader once, where they happened", () => {
    const world = inputState();
    const frames = edgeReader(world);
    pointerMove(world, 5, 6);
    pressButton(world, "left");
    pointerMove(world, 40, 50);
    releaseButton(world, "left");
    pointerMove(world, 90, 90);
    world.step(0);
    world.step(0);
    expect(frames).toEqual([
        { left: false, touches: 0, pressed: { x: 5, y: 6 }, released: { x: 40, y: 50 } },
        { left: false, touches: 0, pressed: undefined, released: undefined },
    ]);
    world.dispose();
});

test("two clicks between two frames keep their order and positions", () => {
    const world = inputState();
    const seen: string[][] = [];
    world.addSystem({
        group: "simulation",
        update(s: World) {
            seen.push(
                s
                    .resource(Devices)
                    .pointer.buttonEvents.map(
                        (e) => `${e.button} ${e.pressed ? "press" : "release"} ${e.x},${e.y}`,
                    ),
            );
        },
    });
    pointerMove(world, 1, 2);
    pressButton(world, "left");
    releaseButton(world, "left");
    pointerMove(world, 30, 40);
    pressButton(world, "right");
    pressButton(world, "left");
    releaseButton(world, "left");
    world.step(0);
    world.step(0);
    expect(seen).toEqual([
        [
            "left press 1,2",
            "left release 1,2",
            "right press 30,40",
            "left press 30,40",
            "left release 30,40",
        ],
        [],
    ]);
    world.dispose();
});

test("suspension keeps a frame's releases, and later events follow them", () => {
    const world = inputState();
    const events = world.resource(Devices).pointer.buttonEvents;
    const read = () =>
        events.map((e) => `${e.button} ${e.pressed ? "press" : "release"} ${e.x},${e.y}`);
    pointerMove(world, 1, 2);
    pressButton(world, "left");
    releaseButton(world, "left");
    pressButton(world, "middle");
    setInputEnabled(world, false);
    expect(read()).toEqual(["left release 1,2", "middle release 1,2"]);
    setInputEnabled(world, true);
    pointerMove(world, 30, 40);
    pressButton(world, "right");
    pressButton(world, "left");
    expect(read()).toEqual([
        "left release 1,2",
        "middle release 1,2",
        "right press 30,40",
        "left press 30,40",
    ]);
    world.dispose();
});

test("pointer modifiers survive missing keyboard events and reset on pooled reuse and cancellation", () => {
    const fixture = declaredHost();
    const world = browserInputStateWith(fixture.host);
    try {
        world.step(0);
        const input = world.resource(Devices);
        const event = (buttons: number, modified = false) => ({
            target: fixture.canvas,
            pointerId: 1,
            pointerType: "mouse",
            button: 0,
            buttons,
            clientX: 30,
            clientY: 50,
            preventDefault() {},
            shiftKey: modified,
            ctrlKey: modified,
            metaKey: modified,
            altKey: modified,
        });
        fixture.emitCanvas("pointerdown", event(1, true));
        const pooled = input.pointer.buttonEvents[0]!;
        expect([pooled.shiftKey, pooled.ctrlKey, pooled.metaKey, pooled.altKey]).toEqual([
            true,
            true,
            true,
            true,
        ]);
        expect(input.keys.held.size).toBe(0);
        world.step(0);
        expect(input.pointer.buttonEvents.length).toBe(0);
        fixture.window.emit("pointerup", event(0));
        expect(input.pointer.buttonEvents[0]).toBe(pooled);
        expect([pooled.shiftKey, pooled.ctrlKey, pooled.metaKey, pooled.altKey]).toEqual([
            false,
            false,
            false,
            false,
        ]);
        world.step(0);
        fixture.emitCanvas("pointerdown", event(1, true));
        fixture.window.emit("pointermove", { ...event(1), clientX: 60, clientY: 62 });
        expect(input.pointer.motion[0]).toMatchObject({
            deltaX: 30,
            deltaY: 12,
            buttons: 1,
            modifiers: 15,
        });
        fixture.window.emit("pointermove", { ...event(5), clientX: 90, clientY: 74 });
        expect(input.pointer.motion[1]).toMatchObject({ buttons: 3, modifiers: 15 });
        fixture.window.emit("pointercancel", event(0));
        expect(input.pointer.motion).toHaveLength(0);
        expect(input.pointer.left).toBe(false);
        expect(input.pointer.buttonEvents.map((edge) => edge.pressed)).toEqual([true, true]);
        world.step(0);
        setInputEnabled(world, false);
        fixture.emitCanvas("pointerdown", event(1, true));
        expect(input.pointer.buttonEvents.length).toBe(0);
        setInputEnabled(world, true);
        fixture.emitCanvas("pointerdown", event(1));
        expect(input.pointer.buttonEvents[0]?.shiftKey).toBe(false);
    } finally {
        world.dispose();
    }
});

test("a browser click between two frames reports its press and release at the down and up events", () => {
    const fixture = declaredHost();
    const world = browserInputStateWith(fixture.host);
    const frames = edgeReader(world);
    try {
        world.step(0);
        const event = (x: number, y: number, buttons: number) => ({
            target: fixture.canvas,
            pointerId: 1,
            pointerType: "mouse",
            button: 0,
            buttons,
            clientX: x,
            clientY: y,
            preventDefault() {},
        });
        fixture.emitCanvas("pointerdown", event(30, 50, 1));
        fixture.window.emit("pointermove", event(34, 53, 1));
        fixture.window.emit("pointerup", event(36, 54, 0));
        world.step(0);
        expect(frames[1]).toEqual({
            left: false,
            touches: 0,
            pressed: { x: 20, y: 30 },
            released: { x: 26, y: 34 },
        });
    } finally {
        world.dispose();
    }
});

test("a touch tap between two frames reaches a simulation reader once, where it happened", () => {
    const world = inputState();
    const frames = edgeReader(world);
    touchPoint(world, 1, 7, 8);
    touchPoint(world, 1, 9, 10, false);
    world.step(0);
    world.step(0);
    expect(frames).toEqual([
        { left: false, touches: 0, pressed: { x: 7, y: 8 }, released: { x: 9, y: 10 } },
        { left: false, touches: 0, pressed: undefined, released: undefined },
    ]);
    world.dispose();
});

function touchEvent(canvas: HTMLCanvasElement, pointerId: number, x: number, buttons: number) {
    return {
        target: canvas,
        pointerId,
        pointerType: "touch",
        button: 0,
        buttons,
        clientX: x,
        clientY: 70,
        preventDefault() {},
    };
}

test("a pinch released one finger at a time presents no one-finger press or release", () => {
    for (const firstLifted of [1, 2]) {
        const fixture = declaredHost();
        const world = browserInputStateWith(fixture.host);
        const frames = edgeReader(world);
        try {
            world.step(0);
            fixture.emitCanvas("pointerdown", touchEvent(fixture.canvas, 1, 100, 1));
            fixture.emitCanvas("pointerdown", touchEvent(fixture.canvas, 2, 200, 1));
            world.step(0);
            fixture.window.emit("pointermove", touchEvent(fixture.canvas, 1, 90, 1));
            fixture.window.emit("pointermove", touchEvent(fixture.canvas, 2, 210, 1));
            world.step(0);
            const last = firstLifted === 1 ? 2 : 1;
            fixture.window.emit("pointerup", touchEvent(fixture.canvas, firstLifted, 150, 0));
            world.step(0);
            fixture.window.emit("pointermove", touchEvent(fixture.canvas, last, 220, 1));
            world.step(0);
            fixture.window.emit("pointerup", touchEvent(fixture.canvas, last, 220, 0));
            world.step(0);
            const presses = frames.filter((frame) => frame.pressed).length;
            const releases = frames.filter((frame) => frame.released).length;
            const oneFingerHeld = frames.some((frame) => frame.left && frame.touches === 1);
            expect({ presses, releases, oneFingerHeld }).toEqual({
                presses: 1,
                releases: 0,
                oneFingerHeld: false,
            });
            expect(frames.at(-1)?.left).toBe(false);
            expect(fixture.captured()).toBeNull();
        } finally {
            world.dispose();
        }
    }
});

test("a cancelled touch ends pointer emulation without a release", () => {
    const fixture = declaredHost();
    const world = browserInputStateWith(fixture.host);
    const frames = edgeReader(world);
    try {
        world.step(0);
        fixture.emitCanvas("pointerdown", touchEvent(fixture.canvas, 1, 100, 1));
        fixture.window.emit("pointercancel", touchEvent(fixture.canvas, 1, 100, 0));
        const { touch } = world.resource(Devices);
        expect(touch.held.size).toBe(0);
        expect(touch.released.size).toBe(0);
        expect(touch.canceled.get(1)).toMatchObject({
            id: 1,
            startX: 90,
            startY: 50,
            x: 90,
            y: 50,
        });
        world.step(0);
        expect(touch.canceled.size).toBe(0);
        expect(frames[1]).toEqual({
            left: false,
            touches: 0,
            pressed: { x: 90, y: 50 },
            released: undefined,
        });
    } finally {
        world.dispose();
    }
});

test("held touches retain their starts and accumulate per-frame deltas independently", () => {
    const world = inputState();
    try {
        const { touch } = world.resource(Devices);
        touchPoint(world, 7, 10, 20);
        touchPoint(world, 8, 100, 200);
        touchPoint(world, 7, 15, 18);
        touchPoint(world, 7, 12, 25);
        expect(touch.held.get(7)).toEqual({
            id: 7,
            startX: 10,
            startY: 20,
            x: 12,
            y: 25,
            deltaX: 2,
            deltaY: 5,
        });
        expect(touch.pressed.get(7)).toMatchObject({ x: 10, y: 20, deltaX: 0, deltaY: 0 });
        expect(touch.held.get(8)).toMatchObject({ deltaX: 0, deltaY: 0 });
        const held = touch.held;
        const point = held.get(7);
        world.step(0);
        expect(touch.held).toBe(held);
        expect(touch.held.get(7)).toBe(point);
        expect(point).toMatchObject({ startX: 10, startY: 20, x: 12, y: 25, deltaX: 0, deltaY: 0 });
        expect(touch.pressed.size).toBe(0);
        touchPoint(world, 7, 20, 30, false);
        expect(touch.held.has(7)).toBe(false);
        expect(touch.released.get(7)).toMatchObject({
            startX: 10,
            startY: 20,
            x: 20,
            y: 30,
            deltaX: 8,
            deltaY: 5,
        });
        expect(touch.count).toBe(1);
        world.step(0);
        expect(touch.released.size).toBe(0);
    } finally {
        world.dispose();
    }
});

test("a touch pressed and released within a frame keeps both records until draw", () => {
    const world = inputState();
    try {
        const { touch } = world.resource(Devices);
        touchPoint(world, 1, 5, 6);
        touchPoint(world, 1, 8, 10, false);
        expect(touch.held.size).toBe(0);
        expect(touch.pressed.get(1)).toMatchObject({ id: 1, x: 5, y: 6 });
        expect(touch.released.get(1)).toEqual({
            id: 1,
            startX: 5,
            startY: 6,
            x: 8,
            y: 10,
            deltaX: 3,
            deltaY: 4,
        });
        world.step(0);
        expect(touch.pressed.size + touch.released.size).toBe(0);
        touchPoint(world, 2, 30, 40);
        cancelTouch(world, 2);
        expect(touch.canceled.has(2)).toBe(true);
        expect(touch.released.size).toBe(0);
        expect(touch.held.size).toBe(0);
        world.step(0);
        expect(touch.canceled.size).toBe(0);
    } finally {
        world.dispose();
    }
});

test("pointer capture is released once every chorded button is up", () => {
    const fixture = declaredHost();
    const world = browserInputStateWith(fixture.host);
    try {
        world.step(0);
        const event = (button: number, buttons: number) => ({
            target: fixture.canvas,
            pointerId: 1,
            pointerType: "mouse",
            button,
            buttons,
            clientX: 30,
            clientY: 50,
            preventDefault() {},
        });
        fixture.emitCanvas("pointerdown", event(0, 1));
        // DOM reports chorded button changes as pointermove; only the last button up is a pointerup.
        fixture.window.emit("pointermove", event(2, 3));
        fixture.window.emit("pointermove", event(0, 2));
        fixture.window.emit("pointerup", event(2, 0));
        const { pointer } = world.resource(Devices);
        expect(pointer.left || pointer.right).toBe(false);
        expect(fixture.captured()).toBeNull();
    } finally {
        world.dispose();
    }
});

test("mouse movement reaches pointer deltas only while locked and leaves the position", () => {
    const f = declaredHost();
    const world = browserInputStateWith(f.host);
    world.step(0);
    const { pointer } = world.resource(Devices);
    f.document.emit("mousemove", { movementX: 3, movementY: 2 });
    expect([pointer.deltaX, pointer.deltaY]).toEqual([0, 0]);
    requestPointerLock(world);
    f.emitLockChange();
    f.document.emit("mousemove", { movementX: 3, movementY: 2 });
    f.document.emit("mousemove", { movementX: 4, movementY: -1 });
    expect([pointer.x, pointer.y, pointer.deltaX, pointer.deltaY]).toEqual([0, 0, 7, 1]);
});

test("a refused pointer lock records its reason and leaves the canvas free for the next request", async () => {
    const f = declaredHost({ pendingLock: true });
    const world = browserInputStateWith(f.host);
    world.step(0);
    const { lock } = world.resource(Devices).pointer;
    requestPointerLock(world);
    f.rejectLock(new Error("user gesture needed"));
    await Promise.resolve();
    await Promise.resolve();
    expect(lock).toEqual({ status: "refused", refusal: "user gesture needed" });
    f.document.emit("pointerlockerror");
    expect(lock.refusal).toBe("user gesture needed");
    requestPointerLock(world);
    f.emitLockChange();
    expect(lock).toEqual({ status: "locked", refusal: null });
    f.exitLock();
    // A browser whose request returns no promise reports a refusal by the event alone.
    requestPointerLock(world);
    f.document.emit("pointerlockerror");
    expect(lock).toEqual({ status: "refused", refusal: "the browser rejected pointer lock" });
});

/** Deterministic draws for generated input orders; `seed` names a failure. */
function draws(seed: number) {
    let state = seed;
    return (n: number) => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) % n;
    };
}

test("every browser order of mouse, fingers, blur, suspension and lock leaves only physically held levels", () => {
    for (let seed = 1; seed <= 300; seed++) {
        const draw = draws(seed);
        const fixture = declaredHost();
        const world = browserInputStateWith(fixture.host);
        world.step(0);
        const d = world.resource(Devices);
        const log: string[] = [];
        const fingers = new Set<number>();
        let mouse = 0;
        const send = (
            type: string,
            pointerType: string,
            pointerId: number,
            x: number,
            buttons: number,
        ) => {
            const event = {
                target: fixture.canvas,
                pointerId,
                pointerType,
                button: 0,
                buttons,
                clientX: x,
                clientY: 70,
                preventDefault() {},
            };
            // The canvas hears an event before it bubbles to the window.
            fixture.emitCanvas(type, event);
            fixture.window.emit(type === "pointerdown" ? "ignored" : type, event);
        };
        requirePointerLock(world, seed % 2 === 0);
        for (let i = 0; i < 30; i++) {
            const id = 2 + draw(3);
            const x = 20 + draw(100);
            const op = draw(12);
            const was = d.pointer.x;
            const moved = d.pointer.motion.length;
            const drives = d.touch.held.keys().next().value === id;
            const count = d.touch.count;
            log.push(`${op}:${id},${x}`);
            if (op === 0 && mouse === 0 && fingers.size === 0)
                send("pointerdown", "mouse", 1, x, (mouse = 1 << draw(3)));
            else if (op === 1 && mouse) send("pointermove", "mouse", 1, x, mouse);
            else if (op === 2 && mouse) send("pointerup", "mouse", 1, x, (mouse = 0));
            else if (op === 3 && !mouse && !fingers.has(id)) {
                fingers.add(id);
                send("pointerdown", "touch", id, x, 1);
            } else if (op === 4 && fingers.has(id)) send("pointermove", "touch", id, x, 1);
            else if (op === 5 && fingers.delete(id)) send("pointerup", "touch", id, x, 0);
            else if (op === 6 && fingers.delete(id)) send("pointercancel", "touch", id, x, 0);
            else if (op === 7) fixture.window.emit("blur");
            else if (op === 8) setInputEnabled(world, !d.enabled);
            else if (op === 9) {
                if (d.pointer.lock.status === "locked") fixture.exitLock();
                else requestPointerLock(world);
            } else if (op === 10) world.step(0);
            else if (op === 11) fixture.emitLockChange();
            const { pointer, touch } = d;
            const fail = (what: string) => {
                throw new Error(`seed ${seed}: ${what} after ${log.join(" ")}`);
            };
            const levels =
                Number(pointer.left) | (Number(pointer.right) << 1) | (Number(pointer.middle) << 2);
            if (levels & ~(mouse | (touch.count === 1 ? 1 : 0)))
                fail("a button no one holds is down");
            if (!d.enabled && (levels || touch.count)) fail("a suspended World reads input");
            if (d.requireLock && pointer.lock.status !== "locked" && levels)
                fail("a button crossed the lock gate");
            if (op >= 4 && op <= 6 && !drives && pointer.x !== was)
                fail("a finger that does not drive the pointer moved it");
            if (op === 4 && drives && pointer.x !== x - 10)
                fail("the finger that drives the pointer did not move it");
            if (op !== 3 && touch.count > count) fail("a finger landed without a press");
            if (op >= 3 && op <= 6 && pointer.motion.length > moved)
                fail("a finger recorded mouse motion");
            if (!mouse && !fingers.size && fixture.captured() !== null)
                fail("capture outlived every pointer");
        }
        world.dispose();
        if (fixture.listenerCount() || fixture.lock.element || fixture.captured() !== null)
            throw new Error(`seed ${seed}: disposal left an effect`);
    }
});
