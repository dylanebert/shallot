import { OverlayCanvases } from "../../dom/overlay-canvases";
import type { Plugin, System, World } from "../../engine";
import {
    blurCanvas,
    cancelButtons,
    cancelTouch,
    type DeviceRecord,
    focusCanvas,
    gatedButtons,
    pointerButtons,
    pointerLockChanged,
    pointerMove,
    pointerWheel,
    pressKey,
    record,
    releaseKey,
    setPointerLock,
    setTouchPoint,
} from "./devices";

/** Host effects for the browser producer; the default host is created only when that producer is composed. */
export interface InputHost {
    readonly window: Window;
    readonly document: Document;
    queryCanvases(): readonly HTMLCanvasElement[];
    supportsPointerLock(canvas: HTMLCanvasElement): boolean;
    requestPointerLock(canvas: HTMLCanvasElement): void | PromiseLike<void>;
    releasePointerLock(canvas: HTMLCanvasElement): void;
}

interface ListenerRegistration {
    readonly target: EventTarget;
    readonly type: string;
    readonly listener: EventListener;
    readonly options?: AddEventListenerOptions | boolean;
}

/** Browser handles, effects and callbacks belong to this adapter, never to the World's plain device facts. */
interface BrowserAdapter {
    readonly host: InputHost;
    readonly canvases: Map<HTMLCanvasElement, number>;
    readonly listeners: ListenerRegistration[];
    readonly canvasStyles: Map<HTMLCanvasElement, string>;
    /** requests the host has not settled, per canvas */
    readonly pendingLocks: Map<HTMLCanvasElement, number>;
    readonly ownedCanvases: Set<HTMLCanvasElement>;
    activeCanvas: HTMLCanvasElement | null;
    disposed: boolean;
    lastPointerX: number;
    lastPointerY: number;
    activePointerId: number | null;
    pointerHover: (e: PointerEvent) => void;
    pointerEnter: (e: PointerEvent) => void;
    pointerLeave: (e: PointerEvent) => void;
    keyDown: (e: KeyboardEvent) => void;
    keyUp: (e: KeyboardEvent) => void;
    pointerDown: (e: PointerEvent) => void;
    pointerUp: (e: PointerEvent) => void;
    pointerCancel: (e: PointerEvent) => void;
    pointerMove: (e: PointerEvent) => void;
    wheel: (e: WheelEvent) => void;
    contextMenu: (e: Event) => void;
    windowPointerDown: (e: PointerEvent) => void;
    windowBlur: () => void;
    visibilityChange: () => void;
    pointerLockChange: () => void;
    pointerLockError: () => void;
    mouseButtons: number;
    lockMove: (e: MouseEvent) => void;
}

const adapters = new WeakMap<World, BrowserAdapter>();

const lockOwners = new WeakMap<HTMLCanvasElement, BrowserAdapter>();

function ownLock(a: BrowserAdapter, canvas: HTMLCanvasElement): void {
    lockOwners.set(canvas, a);
    a.ownedCanvases.add(canvas);
}

function releaseOwnedLock(a: BrowserAdapter, canvas: HTMLCanvasElement): void {
    a.ownedCanvases.delete(canvas);
    if (lockOwners.get(canvas) === a) lockOwners.delete(canvas);
}

function adapter(world: World, host: InputHost, d: DeviceRecord): BrowserAdapter {
    const existing = adapters.get(world);
    if (existing && !existing.disposed) return existing;
    const created: BrowserAdapter = {
        host,
        canvases: new Map(),
        listeners: [],
        canvasStyles: new Map(),
        pendingLocks: new Map(),
        ownedCanvases: new Set(),
        activeCanvas: null,
        disposed: false,
        lastPointerX: 0,
        lastPointerY: 0,
        activePointerId: null,
        pointerHover: null!,
        pointerEnter: null!,
        pointerLeave: null!,
        keyDown: null!,
        keyUp: null!,
        pointerDown: null!,
        pointerUp: null!,
        pointerCancel: null!,
        pointerMove: null!,
        wheel: null!,
        contextMenu: null!,
        windowPointerDown: null!,
        windowBlur: null!,
        visibilityChange: null!,
        pointerLockChange: null!,
        pointerLockError: null!,
        mouseButtons: 0,
        lockMove: null!,
    };
    d.canvasFocused = true;
    adapters.set(world, created);
    return created;
}

function releaseCapture(a: BrowserAdapter): void {
    a.activePointerId = null;
    a.activeCanvas = null;
    a.lastPointerX = 0;
    a.lastPointerY = 0;
}

/** Move capture to the touch that now drives the pointer, or release it when none is held. */
function followTouch(a: BrowserAdapter, d: DeviceRecord, pointerId: number): void {
    if (pointerId !== a.activePointerId) return;
    const canvas = a.activeCanvas;
    if (canvas?.hasPointerCapture(pointerId)) canvas.releasePointerCapture(pointerId);
    const next = d.primaryTouch;
    if (canvas === null || next === null) {
        releaseCapture(a);
        return;
    }
    a.activePointerId = next;
    try {
        canvas.setPointerCapture(next);
    } catch {}
}

/** The touch's position within the canvas it is captured to, or else the one it landed on. */
function touchPosition(
    a: BrowserAdapter,
    target: EventTarget | null,
    e: { clientX: number; clientY: number },
): { x: number; y: number } {
    const canvas = a.activeCanvas ?? (a.canvases.has(target as HTMLCanvasElement) ? target : null);
    const rect = (canvas as HTMLCanvasElement | null)?.getBoundingClientRect();
    return { x: e.clientX - (rect?.left ?? 0), y: e.clientY - (rect?.top ?? 0) };
}

function canvasPosition(
    world: World,
    a: BrowserAdapter,
    target: HTMLCanvasElement,
    e: { clientX: number; clientY: number },
    hover = true,
) {
    const rect = target.getBoundingClientRect();
    pointerMove(world, {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
        hover,
        canvasIndex: a.canvases.get(target),
    });
}

/** CSS pixels per line-mode wheel line, three.js OrbitControls' factor. */
const WHEEL_LINE_PIXELS = 16;

function createHandlers(a: BrowserAdapter, d: DeviceRecord, world: World): void {
    const { document, window } = a.host;
    a.pointerHover = (e) => {
        const target = e.target as HTMLCanvasElement;
        // A touch drives the pointer only through the producers, and only the first one held does.
        if (e.pointerType === "touch" || !a.canvases.has(target)) return;
        canvasPosition(world, a, target, e);
    };
    a.pointerEnter = a.pointerHover;
    a.pointerLeave = () => {
        if (a.activePointerId === null) d.pointer.hover = false;
    };
    a.keyDown = (e) => {
        if (a.disposed || !d.enabled) return;
        const lockElement = document.pointerLockElement as HTMLCanvasElement | null;
        if (!d.canvasFocused && !(lockElement && a.canvases.has(lockElement))) return;
        pressKey(world, e.code);
    };
    a.keyUp = (e) => {
        if (a.disposed || !d.enabled) return;
        const lockElement = document.pointerLockElement as HTMLCanvasElement | null;
        if (!d.canvasFocused && !(lockElement && a.canvases.has(lockElement))) return;
        releaseKey(world, e.code);
    };
    a.pointerDown = (e) => {
        const target = e.target as HTMLCanvasElement;
        const canvasIndex = a.canvases.get(target);
        if (canvasIndex === undefined) return;
        window.focus();
        if (e.pointerType === "touch") {
            if (d.touchPoints.size === 0) {
                d.pointerCanvasIndex = canvasIndex;
                d.pointer.hover = true;
            }
            const at = touchPosition(a, target, e);
            setTouchPoint(world, d, e.pointerId, at.x, at.y);
        } else if (a.activePointerId === null || a.activePointerId === e.pointerId) {
            a.mouseButtons = e.buttons;
            a.pointerHover(e);
            pointerButtons(world, gatedButtons(d, e.buttons), e);
        }
        if (a.activePointerId === null) {
            a.activePointerId = e.pointerId;
            a.activeCanvas = target;
            d.focused = canvasIndex;
            d.canvasFocused = true;
            a.lastPointerX = e.clientX;
            a.lastPointerY = e.clientY;
            try {
                target.setPointerCapture(e.pointerId);
            } catch {}
        }
        e.preventDefault();
        if (d.requireLock && e.pointerType !== "touch" && d.pointer.lock.status !== "locked")
            requestPointerLock(world);
    };
    const overlays = world.resource(OverlayCanvases);
    a.windowPointerDown = (e) => {
        if (a.canvases.has(e.target as HTMLCanvasElement)) return;
        for (const [overlay, canvas] of overlays) {
            const index = a.canvases.get(canvas as HTMLCanvasElement);
            if (index !== undefined && overlay.contains(e.target as Node)) {
                focusCanvas(world, index);
                return;
            }
        }
        blurCanvas(world);
    };
    a.windowBlur = () => blurCanvas(world);
    a.visibilityChange = () => {
        if (document.hidden) blurCanvas(world);
    };
    a.pointerLockChange = () => {
        if (a.disposed) return;
        const element = document.pointerLockElement as HTMLCanvasElement | null;
        if (element && lockOwners.get(element) === a) {
            for (const canvas of a.ownedCanvases) {
                if (canvas !== element && !a.pendingLocks.has(canvas)) releaseOwnedLock(a, canvas);
            }
            pointerLockChanged(world, true);
            if (!d.enabled) return;
            // Engagement restores held levels, not the press that requested the lock.
            d.pointer.left = (a.mouseButtons & 1) !== 0 || d.touchPress;
            d.pointer.right = (a.mouseButtons & 2) !== 0;
            d.pointer.middle = (a.mouseButtons & 4) !== 0;
        } else {
            if (d.pointer.lock.status === "locked") pointerLockChanged(world, false);
            for (const canvas of a.ownedCanvases) {
                if (!a.pendingLocks.has(canvas)) releaseOwnedLock(a, canvas);
            }
        }
    };
    a.pointerLockError = () => {
        if (a.disposed) return;
        for (const canvas of a.ownedCanvases) {
            // A promise settles its own request, and names its canvas and reason.
            if (document.pointerLockElement === canvas || a.pendingLocks.has(canvas)) continue;
            refuseLock(world, d, "the browser rejected pointer lock");
            releaseOwnedLock(a, canvas);
        }
    };
    a.lockMove = (e) => {
        if (d.pointer.lock.status !== "locked") return;
        pointerMove(world, {
            x: d.pointer.x,
            y: d.pointer.y,
            deltaX: e.movementX,
            deltaY: e.movementY,
            hover: true,
            canvasIndex: d.pointerCanvasIndex,
        });
    };
    const moveActive = (e: PointerEvent) => {
        pointerMove(world, {
            x: e.clientX - (a.activeCanvas?.getBoundingClientRect().left ?? 0),
            y: e.clientY - (a.activeCanvas?.getBoundingClientRect().top ?? 0),
            deltaX: e.clientX - a.lastPointerX,
            deltaY: e.clientY - a.lastPointerY,
            hover: true,
            canvasIndex: a.activeCanvas === null ? undefined : a.canvases.get(a.activeCanvas),
        });
        a.lastPointerX = e.clientX;
        a.lastPointerY = e.clientY;
    };
    a.pointerUp = (e) => {
        if (e.pointerType === "touch") {
            const at = touchPosition(a, e.target, e);
            setTouchPoint(world, d, e.pointerId, at.x, at.y, false);
            followTouch(a, d, e.pointerId);
            return;
        }
        if (e.pointerId !== a.activePointerId) return;
        a.mouseButtons = e.buttons;
        if (d.pointer.lock.status !== "locked") moveActive(e);
        pointerButtons(world, gatedButtons(d, e.buttons), e);
        // Chorded button changes arrive as pointermove; a mouse pointerup is the last button up.
        const canvas = a.activeCanvas;
        if (canvas?.hasPointerCapture(e.pointerId)) canvas.releasePointerCapture(e.pointerId);
        releaseCapture(a);
    };
    a.pointerCancel = (e) => {
        if (e.pointerType === "touch") {
            cancelTouch(world, e.pointerId);
            followTouch(a, d, e.pointerId);
            return;
        }
        if (e.pointerId !== a.activePointerId) return;
        a.mouseButtons = 0;
        cancelButtons(d);
        releaseCapture(a);
    };
    a.pointerMove = (e) => {
        if (e.pointerType === "touch") {
            // A finger outlives the touch that a blur or a suspension ended.
            if (!d.touchPoints.has(e.pointerId)) return;
            const at = touchPosition(a, e.target, e);
            setTouchPoint(world, d, e.pointerId, at.x, at.y);
            if (e.pointerId === a.activePointerId) e.preventDefault();
            return;
        }
        if (e.pointerId !== a.activePointerId) return;
        // A move reports every button that is down. One that a blur, a suspension or a lock's end released
        // stays up until it is pressed again.
        const pressed = e.buttons & ~a.mouseButtons;
        const { left, right, middle } = d.pointer;
        const held = Number(left) | (Number(right) << 1) | (Number(middle) << 2);
        a.mouseButtons = e.buttons;
        pointerButtons(world, gatedButtons(d, e.buttons & (held | pressed)), e);
        if (d.pointer.lock.status !== "locked") {
            e.preventDefault();
            moveActive(e);
        }
    };
    a.wheel = (e) => {
        if (!a.canvases.has(e.target as HTMLCanvasElement)) return;
        // Read deltaY before deltaMode so Firefox keeps its own pixel conversion; line or page
        // mode still arrives, such as when another listener read deltaMode first.
        const delta = e.deltaY;
        const scale =
            e.deltaMode === 1
                ? WHEEL_LINE_PIXELS
                : e.deltaMode === 2
                  ? (e.target as HTMLCanvasElement).clientHeight
                  : 1;
        pointerWheel(world, delta * scale);
        e.preventDefault();
    };
    a.contextMenu = (e) => {
        if (a.canvases.has(e.target as HTMLCanvasElement)) e.preventDefault();
    };
}

function listen(
    a: BrowserAdapter,
    target: EventTarget,
    type: string,
    listener: EventListener,
    options?: AddEventListenerOptions | boolean,
): void {
    target.addEventListener(type, listener, options);
    a.listeners.push({ target, type, listener, options });
}

function attachCanvas(a: BrowserAdapter, canvas: HTMLCanvasElement): void {
    listen(a, canvas, "pointerdown", a.pointerDown as EventListener);
    listen(a, canvas, "pointermove", a.pointerHover as EventListener);
    listen(a, canvas, "pointerenter", a.pointerEnter as EventListener);
    listen(a, canvas, "pointerleave", a.pointerLeave as EventListener);
    listen(a, canvas, "wheel", a.wheel as EventListener, { passive: false });
    listen(a, canvas, "contextmenu", a.contextMenu as EventListener);
}

function attachGlobal(a: BrowserAdapter): void {
    const { document, window } = a.host;
    listen(a, window, "keydown", a.keyDown as EventListener);
    listen(a, window, "keyup", a.keyUp as EventListener);
    listen(a, window, "pointerdown", a.windowPointerDown as EventListener, true);
    listen(a, window, "pointerup", a.pointerUp as EventListener);
    listen(a, window, "pointercancel", a.pointerCancel as EventListener);
    listen(a, window, "pointermove", a.pointerMove as EventListener);
    listen(a, window, "blur", a.windowBlur as EventListener);
    listen(a, document, "visibilitychange", a.visibilityChange as EventListener);
    listen(a, document, "pointerlockchange", a.pointerLockChange as EventListener);
    listen(a, document, "pointerlockerror", a.pointerLockError as EventListener);
    listen(a, document, "mousemove", a.lockMove as EventListener);
}

function disposeAdapter(a: BrowserAdapter): void {
    if (a.disposed) return;
    a.disposed = true;
    const captureCanvas = a.activeCanvas;
    if (captureCanvas !== null && a.activePointerId !== null) {
        try {
            if (captureCanvas.hasPointerCapture(a.activePointerId))
                captureCanvas.releasePointerCapture(a.activePointerId);
        } catch {}
    }
    for (const canvas of a.ownedCanvases) {
        if (a.host.document.pointerLockElement === canvas) {
            try {
                a.host.releasePointerLock(canvas);
            } catch {}
        }
        releaseOwnedLock(a, canvas);
    }
    for (let i = a.listeners.length - 1; i >= 0; i--) {
        const listener = a.listeners[i];
        try {
            listener.target.removeEventListener(listener.type, listener.listener, listener.options);
        } catch {}
    }
    a.listeners.length = 0;
    for (const [canvas, touchAction] of a.canvasStyles) canvas.style.touchAction = touchAction;
    a.canvasStyles.clear();
    a.canvases.clear();
    a.pendingLocks.clear();
    a.ownedCanvases.clear();
    releaseCapture(a);
}

function setup(world: World, canvasElements: readonly HTMLCanvasElement[], host: InputHost): void {
    const d = record(world);
    const a = adapter(world, host, d);
    if (a.canvases.size > 0) return;
    world.onDispose(() => disposeAdapter(a));
    try {
        for (let i = 0; i < canvasElements.length; i++) {
            const canvas = canvasElements[i];
            a.canvases.set(canvas, i);
            a.canvasStyles.set(canvas, canvas.style.touchAction);
            canvas.style.touchAction = "none";
        }
        if (a.canvases.size === 0) return;
        createHandlers(a, d, world);
        attachGlobal(a);
        for (const canvas of a.canvases.keys()) attachCanvas(a, canvas);
        const supported = [...a.canvases.keys()].some((canvas) => host.supportsPointerLock(canvas));
        setPointerLock(
            d,
            supported ? "unlocked" : "unsupported",
            supported ? null : "canvas has no requestPointerLock",
        );
        d.canvasFocused = true;
    } catch (error) {
        disposeAdapter(a);
        throw error;
    }
}

/** Request pointer lock through the composed browser adapter from an engagement gesture. */
export function requestPointerLock(world: World): void {
    const d = record(world);
    if (!d.enabled) return;
    if (d.pointer.lock.status === "unsupported") return;
    const a = adapters.get(world);
    if (!a || a.disposed) return;
    const canvas =
        a.activeCanvas && a.host.supportsPointerLock(a.activeCanvas)
            ? a.activeCanvas
            : ([...a.canvases.entries()].find(
                  ([candidate, index]) =>
                      index === d.focused && a.host.supportsPointerLock(candidate),
              )?.[0] ??
              [...a.canvases.keys()].find((candidate) => a.host.supportsPointerLock(candidate)));
    if (!canvas) {
        setPointerLock(d, "unsupported", "canvas has no requestPointerLock");
        return;
    }
    const owner = lockOwners.get(canvas);
    if (owner && owner !== a) return;
    ownLock(a, canvas);
    try {
        const result = a.host.requestPointerLock(canvas);
        if (result && typeof result.then === "function") {
            a.pendingLocks.set(canvas, (a.pendingLocks.get(canvas) ?? 0) + 1);
            result.then(
                () => finishPointerLockRequest(a, canvas),
                (error: unknown) => {
                    if (!a.disposed)
                        refuseLock(
                            world,
                            d,
                            error instanceof Error ? error.message : String(error),
                        );
                    finishPointerLockRequest(a, canvas, true);
                },
            );
        }
    } catch (error) {
        refuseLock(world, d, error instanceof Error ? error.message : String(error));
        dropClaim(a, canvas);
    }
}

/** Record a refusal, unless an earlier lock still stands. */
function refuseLock(world: World, d: DeviceRecord, reason: string): void {
    if (d.pointer.lock.status !== "locked") pointerLockChanged(world, false, reason);
}

/** Give up a canvas that no lock and no other request holds. */
function dropClaim(a: BrowserAdapter, canvas: HTMLCanvasElement): void {
    if (a.pendingLocks.has(canvas) || a.host.document.pointerLockElement === canvas) return;
    releaseOwnedLock(a, canvas);
}

function finishPointerLockRequest(
    a: BrowserAdapter,
    canvas: HTMLCanvasElement,
    rejected = false,
): void {
    const pending = a.pendingLocks.get(canvas) ?? 0;
    if (pending > 1) a.pendingLocks.set(canvas, pending - 1);
    else a.pendingLocks.delete(canvas);
    if (rejected && !a.disposed) dropClaim(a, canvas);
    if (a.disposed) {
        const owner = lockOwners.get(canvas);
        if (owner === a || owner === undefined) {
            if (a.host.document.pointerLockElement === canvas) {
                try {
                    a.host.releasePointerLock(canvas);
                } catch {}
            }
            if (owner === a) releaseOwnedLock(a, canvas);
        }
        return;
    }
    // A settled request never grants a lock fact by itself; pointerlockchange is the host report.
}

/** Release this adapter's lock, if it owns the currently locked canvas. */
export function releasePointerLock(world: World): void {
    const a = adapters.get(world);
    if (!a || a.disposed) return;
    const element = a.host.document.pointerLockElement as HTMLCanvasElement | null;
    if (!element || !a.ownedCanvases.has(element) || lockOwners.get(element) !== a) return;
    a.host.releasePointerLock(element);
}

function defaultInputHost(): InputHost | null {
    if (typeof document === "undefined" || typeof window === "undefined") return null;
    return {
        window,
        document,
        queryCanvases: () => Array.from(document.querySelectorAll("canvas")),
        supportsPointerLock: (canvas) => typeof canvas.requestPointerLock === "function",
        requestPointerLock: (canvas) => canvas.requestPointerLock(),
        releasePointerLock: (canvas) => {
            if (
                document.pointerLockElement === canvas &&
                typeof document.exitPointerLock === "function"
            )
                document.exitPointerLock();
        },
    };
}

/** Create a browser input producer with an explicit host, or browser globals resolved at setup when omitted. */
export function createBrowserInputPlugin(host?: InputHost) {
    const browserHost = host;
    const browserSystem: System = {
        name: "browser",
        group: "simulation",
        last: true, // Release lock in the frame a game system disables input.
        setup(world: World) {
            const currentHost = browserHost ?? defaultInputHost();
            if (!currentHost) return;
            const elements = currentHost.queryCanvases();
            if (elements.length > 0) setup(world, elements, currentHost);
        },
        update(world: World) {
            const input = record(world);
            if (!input.enabled && input.pointer.lock.status === "locked") releasePointerLock(world);
        },
    };
    return {
        name: "BrowserInput",
        systems: [browserSystem],
    } satisfies Plugin;
}

export const BrowserInputPlugin = createBrowserInputPlugin();

export const hostSystems = BrowserInputPlugin.systems;
