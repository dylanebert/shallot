import { expect, test } from "bun:test";
import {
    Devices,
    focusCanvas,
    InputPlugin,
    pressKey,
    requirePointerLock,
    resizeViewport,
    setInputEnabled,
    World,
} from "@dylanebert/shallot";
import { OverlayCanvases } from "../../dom/overlay-canvases";
import { declaredHost } from "./browser.fixture";
import type {
    PointerButtonEvent,
    PointerLock,
    PointerMotion,
    PointerWheel,
    TouchEvent,
    TouchPoint,
} from "./devices";
import {
    createBrowserInputPlugin,
    type InputHost,
    releasePointerLock,
    requestPointerLock,
} from "./host.web";

/** Deterministic draws; `seed` names a failure. */
function draws(seed: number) {
    let state = seed;
    // mulberry32
    return (n: number) => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) % n;
    };
}

function browserWorld(host: InputHost): World {
    const world = new World();
    for (const plugin of [InputPlugin, createBrowserInputPlugin(host)])
        for (const system of plugin.systems ?? []) world.addSystem(system, plugin.name);
    world.step(0);
    return world;
}

const MOUSE = [
    ...["down", "down", "drag", "drag", "drag", "drag", "chord", "chord", "up"],
    ...["cancelMouse", "hover", "relative", "ask", "change", "exit"],
];
const TOUCH = [
    ...["land", "land", "land", "slide", "slide", "slide", "slide", "slide", "lift", "cancel"],
];
const REST = [
    ...["leave", "key", "key", "keyup", "wheel", "wheel", "step", "step", "blur", "outside"],
    ...["overlay", "overlay", "suspend", "resume", "resume"],
];
/** A game played mostly with the mouse, mostly by touch, or with both, so that gestures last. */
const SCENES = [
    [...MOUSE, ...MOUSE, ...MOUSE, ...REST],
    [...TOUCH, ...TOUCH, ...TOUCH, ...REST, "ask", "ask", "change", "change", "exit"],
    [...MOUSE, ...TOUCH, ...REST],
];
const BUTTONS = ["left", "right", "middle"] as const;
type Button = (typeof BUTTONS)[number];
/** Each button's bit in the levels of `motion` and `wheel`, and a fourth of its place in `modifiers`. */
const BIT: Record<Button, number> = { left: 0, middle: 1, right: 2 };
const VIEWPORTS = [
    { width: 80, height: 60 },
    { width: 160, height: 90 },
];
const FLAGS = ["shiftKey", "ctrlKey", "metaKey", "altKey"] as const;
type Mutable<T> = { -readonly [K in keyof T]: T[K] };
type Point = Mutable<TouchPoint>;

const flags = (bits: number) =>
    Object.fromEntries(FLAGS.map((name, i) => [name, ((bits >> i) & 1) === 1])) as Record<
        (typeof FLAGS)[number],
        boolean
    >;

/** The distance and center of exactly two touches. */
function pair(touches: Map<number, Point>) {
    if (touches.size !== 2) return null;
    const [a, b] = [...touches.values()];
    return { span: Math.hypot(b.x - a.x, b.y - a.y), x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

/** Plays `steps` random events on a page of two canvases, comparing every device fact after each. */
function play(seed: number, steps: number, reached: Map<string, number>) {
    const draw = draws(seed);
    const gestures = SCENES[seed % SCENES.length];
    const page = declaredHost({ canvasCount: 2 });
    const world = browserWorld(page.host);
    const d = world.resource(Devices);
    VIEWPORTS.forEach((v, i) => void resizeViewport(world, i, v.width, v.height, 1));
    const overlay = {};
    world
        .resource(OverlayCanvases)
        .set({ contains: (t: unknown) => t === overlay } as HTMLElement, page.canvases[1]);
    const require = draw(2) === 1;
    requirePointerLock(world, require);

    // The page: what the hands hold, and what the browser has reported.
    const fingers = new Set<number>();
    const mouse = { x: 0, y: 0, buttons: 0 };
    /** The mouse owns the gesture: it pressed before any finger landed. */
    let drags = false;
    /** A boundary ended the mouse's press while its button stayed down. Whether its next move presses again is
     * not settled, so none is made. */
    let stale = false;
    let captor: number | null = null;
    let canvas = 0;
    let lockReported = true;

    // The facts a reader should find.
    let enabled = true;
    let locked = false;
    let listening = true;
    let focused = -1;
    let hover = false;
    let at = { x: 0, y: 0 };
    let over = -1;
    const held = new Set<string>();
    let levels: Record<Button, boolean> = { left: false, right: false, middle: false };
    let latched = 0;
    const touches = new Map<number, Point>();
    /** The finger whose press of `left` stands. */
    let pressing = false;
    let frame = emptyFrame();
    function emptyFrame() {
        return {
            pressed: new Set<string>(),
            released: new Set<string>(),
            delta: { x: 0, y: 0 },
            edges: [] as PointerButtonEvent[],
            motion: [] as PointerMotion[],
            wheel: [] as PointerWheel[],
            touchPressed: new Map<number, Point>(),
            touchReleased: new Map<number, Point>(),
            touchCanceled: new Map<number, Point>(),
            events: [] as TouchEvent[],
            primary: { x: 0, y: 0 },
        };
    }

    const log: string[] = [];
    const mask = () => BUTTONS.reduce((bits, b) => bits | (Number(levels[b]) << BIT[b]), 0);
    const ours = () => page.canvases.includes(page.lock.element as HTMLCanvasElement);
    const primary = () => touches.keys().next().value ?? null;
    const gated = () => require && !locked;
    const set = (button: Button, down: boolean, mods: number) => {
        if (levels[button] === down) return;
        levels[button] = down;
        const shift = BIT[button] * 4;
        latched = (latched & ~(15 << shift)) | (down ? mods << shift : 0);
        frame.edges.push({ button, pressed: down, ...at, ...flags(mods) });
    };
    const setAll = (buttons: number, mods: number) => {
        if (!enabled) return;
        BUTTONS.forEach((b, i) => void set(b, !gated() && ((buttons >> i) & 1) === 1, mods));
    };
    const move = (x: number, y: number, byMouse: boolean) => {
        if (!enabled) return;
        frame.delta.x += x;
        frame.delta.y += y;
        if (byMouse && !touches.size && mask() && (x || y))
            frame.motion.push({ deltaX: x, deltaY: y, buttons: mask(), modifiers: latched });
    };
    const touched = (phase: TouchEvent["phase"]) =>
        frame.events.push({
            phase,
            count: touches.size,
            ratio: 1,
            deltaX: 0,
            deltaY: 0,
            pinchDelta: 0,
        });
    /** Everything held is let go, with an edge but for touches. */
    const boundary = () => {
        frame.motion = [];
        for (const code of held) frame.released.add(code);
        held.clear();
        for (const b of BUTTONS) set(b, false, 0);
        for (const [id, touch] of touches) frame.touchCanceled.set(id, touch);
        touches.clear();
        pressing = false;
        frame.events = [];
        frame.primary = { x: 0, y: 0 };
        stale = mouse.buttons !== 0;
    };
    const slide = (id: number, x: number, y: number) => {
        const touch = touches.get(id);
        if (!touch) return;
        const before = pair(touches);
        const [dx, dy] = [x - touch.x, y - touch.y];
        Object.assign(touch, { x, y, deltaX: touch.deltaX + dx, deltaY: touch.deltaY + dy });
        if (id === primary()) {
            at = { x, y };
            move(dx, dy, false);
            frame.primary.x += dx;
            frame.primary.y += dy;
        }
        const after = pair(touches);
        const fact =
            before && after
                ? {
                      deltaX: after.x - before.x,
                      deltaY: after.y - before.y,
                      pinchDelta: after.span - before.span,
                      ratio: before.span && after.span ? after.span / before.span : 1,
                  }
                : { deltaX: dx, deltaY: dy, pinchDelta: 0, ratio: 1 };
        if (touches.size < 3 && (fact.deltaX || fact.deltaY || fact.pinchDelta))
            frame.events.push({ phase: "move", count: touches.size, ...fact });
    };
    /** A finger leaves the page, and the next one held drives the pointer. */
    const leave = (id: number) => {
        fingers.delete(id);
        const drove = id === primary();
        touches.delete(id);
        if (drove) pressing = false;
        if (captor === id) captor = primary();
    };

    let prevented = false;
    const send = (type: string, pointer: number, x: number, y: number, mods = 0) => {
        const touch = pointer !== 1;
        const event = {
            target: page.canvases[canvas],
            pointerId: pointer,
            pointerType: touch ? "touch" : "mouse",
            buttons: touch ? 1 : mouse.buttons,
            clientX: x + 10 + 200 * canvas,
            clientY: y + 20 + 30 * canvas,
            ...flags(mods),
            preventDefault: () => {
                prevented = true;
            },
        };
        prevented = false;
        // The window hears a press before its canvas, and everything else after.
        if (type === "pointerdown") page.window.emit(type, event);
        page.emitCanvas(type, event, page.canvases[canvas]);
        if (type !== "pointerdown") page.window.emit(type, event);
        // The browser takes back a cancelled pointer's capture.
        if (type === "pointercancel") page.canvases[canvas].releasePointerCapture(pointer);
    };
    const engage = () => {
        focused = canvas;
        listening = true;
    };
    const point = () => ({ x: 20 * draw(5), y: 15 * draw(4) });

    for (let i = 0; i < steps; i++) {
        const gesture = gestures[draw(gestures.length)];
        const id = 2 + draw(3);
        const { x, y } = point();
        const mods = gated() ? 0 : draw(16);
        const idle = !mouse.buttons && !fingers.size;
        log.push(`${gesture} ${id} ${x},${y}`);
        const mark = () => void reached.set(gesture, (reached.get(gesture) ?? 0) + 1);

        if (gesture === "down" && !mouse.buttons && (idle || captor !== null)) {
            mark();
            if (idle) canvas = draw(2);
            mouse.buttons = 1 << draw(3);
            const own = captor === null;
            // A press under a finger's gesture asks for the lock and does nothing else.
            if (own) {
                Object.assign(mouse, { x, y });
                drags = true;
                captor = 1;
                if (enabled) {
                    at = { x, y };
                    hover = true;
                    over = canvas;
                }
                setAll(mouse.buttons, mods);
                stale = !enabled;
                engage();
            }
            const asks = require && !locked && enabled;
            const before = page.requestCount;
            const focuses = page.focusCount;
            send("pointerdown", 1, x, y, mods);
            // A page in a frame hears no keys until its window has focus.
            check("a press focuses the window", page.focusCount - focuses, 1);
            check("a press selects no text", prevented, true);
            check("requests", page.requestCount - before, Number(asks));
            if (asks) lockReported = false;
        } else if ((gesture === "drag" || gesture === "chord") && drags && mouse.buttons) {
            if (stale && enabled && !gated()) continue;
            mark();
            if (gesture === "chord") mouse.buttons = 1 + draw(7);
            const [dx, dy] = locked ? [0, 0] : [x - mouse.x, y - mouse.y];
            if (!locked) Object.assign(mouse, { x, y });
            if (enabled) {
                at = { x: mouse.x, y: mouse.y };
                hover = true;
                over = canvas;
            }
            setAll(mouse.buttons, mods);
            move(dx, dy, true);
            send("pointermove", 1, mouse.x, mouse.y, mods);
            check("a drag selects no text", prevented, !locked);
        } else if (gesture === "up" && mouse.buttons) {
            mark();
            mouse.buttons = 0;
            if (drags) {
                const [dx, dy] = locked ? [0, 0] : [x - mouse.x, y - mouse.y];
                if (!locked) {
                    Object.assign(mouse, { x, y });
                    if (enabled) {
                        at = { x, y };
                        hover = true;
                        over = canvas;
                    }
                    move(dx, dy, true);
                }
                setAll(0, mods);
                captor = null;
            }
            drags = false;
            stale = false;
            send("pointerup", 1, mouse.x, mouse.y, mods);
        } else if (gesture === "cancelMouse" && mouse.buttons) {
            mark();
            mouse.buttons = 0;
            stale = false;
            if (drags) {
                captor = null;
                frame.motion = [];
                levels = { left: false, right: false, middle: false };
                latched = 0;
            }
            drags = false;
            send("pointercancel", 1, mouse.x, mouse.y);
        } else if (gesture === "hover" && idle) {
            mark();
            canvas = draw(2);
            Object.assign(mouse, { x, y });
            if (enabled) {
                at = { x, y };
                hover = true;
                over = canvas;
            }
            // A canvas can also come under a pointer that does not move.
            send(draw(2) ? "pointerenter" : "pointermove", 1, x, y);
        } else if (gesture === "leave") {
            mark();
            if (captor === null) hover = false;
            page.emitCanvas("pointerleave", {}, page.canvases[canvas]);
        } else if (gesture === "relative") {
            mark();
            if (locked) {
                move(x, -y, true);
                if (enabled) hover = true;
            }
            page.document.emit("mousemove", { movementX: x, movementY: -y });
        } else if (gesture === "land" && !mouse.buttons && !fingers.has(id)) {
            mark();
            if (!fingers.size) canvas = draw(2);
            fingers.add(id);
            if (!touches.size) {
                hover = true;
                over = canvas;
            }
            if (captor === null) {
                captor = id;
                engage();
            }
            if (enabled) {
                const touch = { id, startX: x, startY: y, x, y, deltaX: 0, deltaY: 0 };
                touches.set(id, touch);
                frame.touchPressed.set(id, { ...touch });
                touched("start");
                if (touches.size === 1) {
                    at = { x, y };
                    set("left", !gated(), 0);
                    pressing = levels.left;
                } else if (pressing) {
                    pressing = false;
                    levels.left = false;
                }
            }
            const requests = page.requestCount;
            send("pointerdown", id, x, y);
            check("a finger never asks for the lock", page.requestCount, requests);
            check("a finger clicks nothing", prevented, true);
        } else if (gesture === "slide" && fingers.has(id)) {
            mark();
            slide(id, x, y);
            send("pointermove", id, x, y);
            if (touches.has(id))
                check("a driving finger does not scroll", prevented, id === captor);
        } else if (gesture === "lift" && fingers.has(id)) {
            mark();
            slide(id, x, y);
            const touch = touches.get(id);
            if (touch) {
                if (id === primary() && pressing) set("left", false, 0);
                touched("end");
                frame.touchReleased.set(id, touch);
            }
            leave(id);
            send("pointerup", id, x, y);
        } else if (gesture === "cancel" && fingers.has(id)) {
            mark();
            const touch = touches.get(id);
            if (touch) {
                touched("cancel");
                frame.touchCanceled.set(id, touch);
                if (id === primary() && pressing) levels.left = false;
            }
            leave(id);
            send("pointercancel", id, x, y);
        } else if (gesture === "key" || gesture === "keyup") {
            mark();
            const code = `Key${id}`;
            if (enabled && (listening || ours())) {
                if (gesture === "key" && !held.has(code)) {
                    held.add(code);
                    frame.pressed.add(code);
                } else if (gesture === "keyup" && held.delete(code)) frame.released.add(code);
            }
            page.window.emit(gesture === "key" ? "keydown" : "keyup", { code });
        } else if (gesture === "wheel") {
            mark();
            if (enabled)
                frame.wheel.push({ delta: x - 40, buttons: mask(), contacts: touches.size });
            page.emitCanvas(
                "wheel",
                { deltaY: x - 40, deltaMode: 0, preventDefault() {} },
                page.canvases[canvas],
            );
        } else if (gesture === "step") {
            mark();
            const lock = page.lock.element;
            world.step(0);
            frame = emptyFrame();
            for (const touch of touches.values()) Object.assign(touch, { deltaX: 0, deltaY: 0 });
            const ends = !enabled && locked;
            check(
                "a step ends only a suspended World's lock",
                page.lock.element,
                ends ? null : lock,
            );
            if (ends) lockReported = false;
        } else if (gesture === "blur" || gesture === "outside") {
            mark();
            boundary();
            listening = false;
            focused = -1;
            if (gesture === "outside") page.window.emit("pointerdown", { target: {} });
            else if (draw(2)) page.window.emit("blur");
            else {
                page.setHidden(true);
                page.document.emit("visibilitychange");
                page.setHidden(false);
                page.document.emit("visibilitychange");
            }
        } else if (gesture === "overlay" && idle) {
            mark();
            if (enabled) {
                canvas = 1;
                over = 1;
                engage();
            }
            page.window.emit("pointerdown", { target: overlay });
        } else if (gesture === "suspend" && enabled) {
            mark();
            enabled = false;
            boundary();
            Object.assign(frame, { delta: { x: 0, y: 0 }, wheel: [], pressed: new Set() });
            frame.edges = frame.edges.filter((edge) => !edge.pressed);
            setInputEnabled(world, false);
        } else if (gesture === "resume" && !enabled) {
            mark();
            enabled = true;
            setInputEnabled(world, true);
        } else if (gesture === "ask" && !locked) {
            mark();
            if (draw(6)) requestPointerLock(world);
            else page.lock.element = {} as HTMLCanvasElement;
            if (enabled || page.lock.element) lockReported = false;
        } else if (gesture === "exit" && page.lock.element) {
            mark();
            page.lock.element = null;
            lockReported = false;
        } else if (gesture === "change" && !lockReported) {
            mark();
            lockReported = true;
            const was = locked;
            locked = ours();
            if (was && !locked) boundary();
            if (locked && enabled) {
                // Held levels come back without an edge.
                BUTTONS.forEach((b, i) => {
                    levels[b] =
                        (drags && ((mouse.buttons >> i) & 1) === 1) || (b === "left" && pressing);
                });
                stale = false;
            }
            page.emitLockChange();
        } else {
            log.pop();
            continue;
        }

        const moves = frame.events.filter((e) => e.count === 2);
        const sum = (key: "deltaX" | "deltaY" | "pinchDelta") =>
            moves.reduce((total, event) => total + event[key], 0);
        const size = VIEWPORTS[over] ?? { width: 0, height: 0 };
        const share = (value: number, of: number) =>
            of ? Math.min(Math.max(value / of, 0), 1) : 0;
        check(
            "facts",
            {
                enabled: d.enabled,
                focused: d.focused,
                lock: d.pointer.lock.status,
                captured: page.captured(),
                held: [...d.keys.held],
                pressed: d.keys.pressed,
                released: d.keys.released,
                hover: d.pointer.hover,
                at: { x: d.pointer.x, y: d.pointer.y },
                normalized: [d.pointer.normalizedX, d.pointer.normalizedY],
                delta: { x: d.pointer.deltaX, y: d.pointer.deltaY },
                levels: {
                    left: d.pointer.left,
                    right: d.pointer.right,
                    middle: d.pointer.middle,
                },
                edges: d.pointer.buttonEvents,
                motion: d.pointer.motion,
                scroll: d.pointer.scroll,
                wheel: d.pointer.wheel,
                touches: [...d.touch.held],
                count: d.touch.count,
                touchPressed: d.touch.pressed,
                touchReleased: d.touch.released,
                touchCanceled: d.touch.canceled,
                primary: { x: d.touch.pointerDeltaX, y: d.touch.pointerDeltaY },
                events: d.touch.events.map(round),
                pan: [d.touch.deltaX, d.touch.deltaY].map(near),
                pinch: near(d.touch.pinchDelta),
            },
            {
                enabled,
                focused,
                lock: locked ? "locked" : "unlocked",
                captured: captor,
                held: [...held],
                pressed: frame.pressed,
                released: frame.released,
                hover,
                at,
                normalized: [share(at.x, size.width), share(at.y, size.height)],
                delta: frame.delta,
                levels,
                edges: frame.edges,
                motion: frame.motion,
                scroll: frame.wheel.reduce((total, wheel) => total + wheel.delta, 0),
                wheel: frame.wheel,
                touches: [...touches],
                count: touches.size,
                touchPressed: frame.touchPressed,
                touchReleased: frame.touchReleased,
                touchCanceled: frame.touchCanceled,
                primary: frame.primary,
                events: frame.events.map(round),
                pan: [sum("deltaX"), sum("deltaY")].map(near),
                pinch: near(sum("pinchDelta")),
            },
        );
    }
    world.dispose();
    check(
        "effects after disposal",
        [page.listenerCount(), ours(), page.captured()],
        [0, false, null],
    );

    function check(what: string, got: unknown, want: unknown) {
        if (Bun.deepEquals(got, want)) return;
        expect({ what, seed, got, log: log.join("; ") }).toEqual({
            what,
            seed,
            got: want,
            log: "",
        });
    }
}

/** Spans and their running sums differ in the last bits by the order they are added. */
const near = (value: number) => Math.round(value * 1e6) / 1e6 + 0;
const round = (event: TouchEvent) => ({
    ...event,
    deltaX: near(event.deltaX),
    deltaY: near(event.deltaY),
    pinchDelta: near(event.pinchDelta),
    ratio: near(event.ratio),
});

test("over any order of browser events, every device fact is what the hands on the page did", () => {
    const reached = new Map<string, number>();
    for (let seed = 1; seed <= 200; seed++) play(seed, 60, reached);
    expect(
        [...new Set(SCENES.flat())].filter((gesture) => (reached.get(gesture) ?? 0) < 20),
    ).toEqual([]);
});

/** Weighted so that requests overlap and settle after the lock has moved on. */
const LOCKS = [
    ...["ask", "ask", "ask", "ask", "grant", "grant", "refuse", "refuse"],
    ...["release", "exit", "dispose", "foreign"],
];

/** Plays `steps` random lock events on a page where two Worlds share two canvases. */
function playLocks(seed: number, steps: number, reached: Map<string, number>) {
    const draw = draws(seed);
    const page = declaredHost({ canvasCount: 2 });
    const { lock, canvases } = page;
    interface Request {
        world: World;
        canvas: HTMLCanvasElement;
        settle: { resolve: () => void; reject: (error: unknown) => void } | null;
    }
    const requests: Request[] = [];
    /** Whether the browser answers a request with a promise, or by its events alone. */
    const promises = draw(3) > 0;
    let asking: World;
    /** The host refuses the next request on the spot. */
    let throws = false;
    let reason: unknown;
    const host: InputHost = {
        ...page.host,
        requestPointerLock(canvas) {
            if (throws) throw reason;
            const request: Request = { world: asking, canvas, settle: null };
            requests.push(request);
            if (!promises) return;
            // Settled in the step that settles it, not in a later microtask.
            return {
                // biome-ignore lint/suspicious/noThenProperty: a host may return any thenable
                then(resolve: () => void, reject: (error: unknown) => void) {
                    request.settle = { resolve, reject };
                },
            } as unknown as PromiseLike<void>;
        },
    };
    const worlds = [browserWorld(host), browserWorld(host)];
    /** What each World should report, and the World whose request the lock answers. */
    const status = new Map<World, { status: string; refusal: string | null }>();
    let holder: World | null = null;
    let stands: HTMLCanvasElement | null = null;
    /** What each disposed World reported last. */
    const retired = new Map<PointerLock, PointerLock>();
    const log: string[] = [];
    const start = (world: World) => {
        status.set(world, { status: "unlocked", refusal: null });
        pressKey(world, "KeyW");
    };
    worlds.forEach(start);
    const claims = (world: World, canvas: HTMLCanvasElement) =>
        (holder === world && lock.element === canvas) ||
        requests.some((r) => r.world === world && r.canvas === canvas);
    const keys = (world: World) => [...world.resource(Devices).keys.held];

    for (let i = 0; i < steps; i++) {
        const op = LOCKS[draw(LOCKS.length)];
        const slot = draw(2);
        const world = worlds[slot];
        const canvas = canvases[draw(2)];
        // Without a promise, nothing tells which request a later report answers.
        if (!promises && requests.length && op !== "grant" && op !== "refuse") continue;
        log.push(`${op} ${slot},${canvases.indexOf(canvas)}`);
        if (op === "ask") {
            asking = world;
            focusCanvas(world, canvases.indexOf(canvas));
            const free = !worlds.some((other) => other !== world && claims(other, canvas));
            const count = requests.length;
            throws = free && draw(5) === 0;
            reason = draw(2) ? new Error("no") : "no";
            requestPointerLock(world);
            if (throws) {
                if (holder !== world) status.set(world, { status: "refused", refusal: "no" });
                verify();
                continue;
            }
            check("a free canvas is asked for", requests.length - count, Number(free));
            if (free) check("the focused canvas is asked for", requests.at(-1)?.canvas, canvas);
        } else if ((op === "grant" || op === "refuse") && requests.length) {
            const [request] = requests.splice(draw(requests.length), 1);
            // A canvas belongs to the live World that claims it, whoever asked first.
            const live = worlds.includes(request.world)
                ? request.world
                : worlds.find((other) => claims(other, request.canvas));
            if (op === "grant") {
                // Chromium settles a request that overlaps another before it reports the lock.
                const early = live && draw(3) === 0;
                if (early) request.settle?.resolve();
                move(request.canvas, live ?? null);
                if (!early) request.settle?.resolve();
                if (!live && promises) check("a disposed World's grant", lock.element, null);
                if (!live) move(null, null);
            } else {
                if (live === request.world && holder !== live)
                    status.set(live, {
                        status: "refused",
                        refusal: promises ? "no" : "the browser rejected pointer lock",
                    });
                page.document.emit("pointerlockerror");
                request.settle?.reject(draw(2) ? new Error("no") : "no");
            }
        } else if (op === "release") {
            const held = lock.element;
            const own = holder === world;
            releasePointerLock(world);
            check("only its holder releases a lock", lock.element, own ? null : held);
            if (own) move(null, null);
        } else if (op === "exit" && lock.element) move(null, null);
        else if (op === "foreign") move({} as HTMLCanvasElement, null);
        else if (op === "dispose") {
            const held = lock.element;
            const own = holder === world;
            worlds.splice(slot, 1);
            const lockOf = world.resource(Devices).pointer.lock;
            world.dispose();
            retired.set(lockOf, { ...lockOf });
            check("disposal releases only its own lock", lock.element, own ? null : held);
            if (own) move(null, null);
            const next = browserWorld(host);
            worlds.splice(slot, 0, next);
            start(next);
        } else {
            log.pop();
            continue;
        }
        reached.set(op, (reached.get(op) ?? 0) + 1);
        verify();
    }
    for (const world of worlds) world.dispose();
    check("disposal", [page.listenerCount(), holder && lock.element], [0, null]);

    function verify() {
        check("nothing else ends the lock", lock.element, stands);
        for (const [lock, last] of retired) check("a disposed World's lock", lock, last);
        for (const each of worlds) {
            check("lock", { ...each.resource(Devices).pointer.lock }, status.get(each));
            check("another World's lock releases nothing", keys(each), ["KeyW"]);
        }
    }
    /** Moves the lock, tells the page, and holds each World to letting go only at its own lock's end. */
    function move(element: HTMLCanvasElement | null, to: World | null) {
        const was = holder;
        holder = to;
        stands = lock.element = element;
        if (to) status.set(to, { status: "locked", refusal: null });
        const ended = was !== to && was && worlds.includes(was) ? was : null;
        if (ended) status.set(ended, { status: "unlocked", refusal: null });
        page.emitLockChange();
        if (!ended) return;
        check("a lock's end releases what is held", keys(ended), []);
        pressKey(ended, "KeyW");
    }
    function check(what: string, got: unknown, want: unknown) {
        if (Bun.deepEquals(got, want)) return;
        expect({ what, seed, promises, got, log: log.join("; ") }).toEqual({
            what,
            seed,
            promises,
            got: want,
            log: "",
        });
    }
}

test("over any order of two Worlds' lock requests, each reports exactly the lock it holds", () => {
    const reached = new Map<string, number>();
    for (let seed = 1; seed <= 200; seed++) playLocks(seed, 30, reached);
    expect([...new Set(LOCKS)].filter((op) => (reached.get(op) ?? 0) < 20)).toEqual([]);
});
