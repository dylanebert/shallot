import type { InputHost } from "./host.web";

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

/** A page of canvases that delivers events by hand and records capture, focus, lock and listeners. It grants
 * a pointer lock at once and reports it on `emitLockChange`. `failOn` names an event no canvas can listen to. */
export function declaredHost(options: { failOn?: string; canvasCount?: number } = {}) {
    const window = fixtureTarget();
    const document = fixtureTarget();
    const lock = { element: null as HTMLCanvasElement | null };
    let hidden = false;
    let captured: number | null = null;
    let requestCount = 0;
    let releaseCount = 0;
    let focusCount = 0;
    const targets = new Map<HTMLCanvasElement, ReturnType<typeof fixtureTarget>>();
    for (let i = 0; i < (options.canvasCount ?? 1); i++) {
        const target = fixtureTarget();
        const canvas = {
            style: { touchAction: "auto" },
            addEventListener(type: string, listener: FixtureListener) {
                if (options.failOn === type) throw new Error("fixture listener failure");
                target.addEventListener(type, listener);
            },
            removeEventListener: target.removeEventListener,
            setPointerCapture(pointerId: number) {
                captured = pointerId;
            },
            hasPointerCapture: (pointerId: number) => captured === pointerId,
            releasePointerCapture(pointerId: number) {
                if (captured === pointerId) captured = null;
            },
            getBoundingClientRect: () => ({ left: 10 + 200 * i, top: 20 + 30 * i }),
        };
        targets.set(canvas as unknown as HTMLCanvasElement, target);
    }
    const canvases = [...targets.keys()];
    const host = {
        window: Object.assign(window, {
            focus() {
                focusCount++;
            },
        }) as unknown as Window,
        document: Object.defineProperties(document, {
            hidden: { configurable: true, get: () => hidden },
            pointerLockElement: { configurable: true, get: () => lock.element },
        }) as unknown as Document,
        queryCanvases: () => canvases,
        supportsPointerLock: () => true,
        requestPointerLock: (requested: HTMLCanvasElement) => {
            requestCount++;
            lock.element = requested;
        },
        releasePointerLock: (owned: HTMLCanvasElement) => {
            if (lock.element !== owned) return;
            releaseCount++;
            lock.element = null;
        },
    } satisfies InputHost;
    return {
        host,
        canvas: canvases[0],
        canvases,
        lock,
        window,
        document,
        emitLockChange() {
            document.emit("pointerlockchange");
        },
        exitLock() {
            lock.element = null;
            document.emit("pointerlockchange");
        },
        emitCanvas(type: string, event: Record<string, unknown> = {}, target = canvases[0]) {
            targets.get(target)?.emit(type, Object.assign(Object.create(event), { target }));
        },
        setHidden(value: boolean) {
            hidden = value;
        },
        get requestCount() {
            return requestCount;
        },
        get releaseCount() {
            return releaseCount;
        },
        get focusCount() {
            return focusCount;
        },
        listenerCount: () =>
            [window, document, ...targets.values()].reduce((n, t) => n + t.listenerCount(), 0),
        captured: () => captured,
    };
}
