import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { type createTestGpuApp, disposeGpuApps, gpuApps } from "../../../scripts/gpu.fixture";
import { useWebRenderingHost } from "../../../scripts/web-host.fixture";
import type { System } from "../../engine";
import { CanvasContext } from "../../engine/app/canvas.fixture";
import { rawDevice } from "../../engine/runtime";
import { GlobalTransform } from "../transform";
import { renderFrameKey } from "./frame-state";
import {
    AmbientLight,
    attachCanvas,
    attachTexture,
    attachView,
    BaseColorPrepass,
    BeginFrameSystem,
    Camera,
    CameraMode,
    CameraViewport,
    CorePipelinePlugin,
    captureFrame,
    computeClipFromWorld,
    computeViewFromWorld,
    DepthPrepass,
    detachView,
    EffectPasses,
    EntityPrepass,
    Exposure,
    MainPassSystem,
    NormalPrepass,
    OverlaySystem,
    PrepassSystem,
    RenderContext,
    Resolution,
    sceneTransform,
    VIEW_BYTES,
    type View,
    Views,
    ViewUniforms,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = 16;
/** Runs the drawn world's turn between two of core's draw systems. */
const turns = { create: () => [] as ((place: number) => void)[] };
const places: System[] = [
    [BeginFrameSystem, PrepassSystem],
    [PrepassSystem, MainPassSystem],
    [MainPassSystem, OverlaySystem],
].map(([after, before], place) => ({
    name: `view-orders-${place}`,
    group: "draw",
    after: [after!],
    before: [before!],
    update: (world) => world.resource(turns).at(-1)?.(place),
}));
const RATIOS = [1, 0.5, 2, "auto"] as const;
const subjects = gpuApps(
    import.meta.path,
    Array.from({ length: SEEDS }, (_, seed) => ({
        defaults: false,
        pixelRatio: RATIOS[seed % 4],
        plugins: [
            CorePipelinePlugin,
            { name: "ViewOrders", dependencies: [CorePipelinePlugin], systems: places },
        ],
    })),
);

class TestCanvas {
    style = { imageRendering: "auto" };
}

type Rect = { x: number; y: number; width: number; height: number };
type Size = { width: number; height: number };

interface Surface {
    /** CSS pixels of a canvas, or a texture's own size; absent for a depth-only view. */
    size?: Size;
    /** The size a canvas had before its last resize. */
    former?: Size;
    canvas?: HTMLCanvasElement;
    texture?: GPUTexture;
    /** The canvas's backing size, as its bottom camera last set it. */
    backing?: Size;
    /** The canvas's texture in this frame and in the last one it was drawn in. */
    acquired?: GPUTexture;
    spent?: GPUTexture;
    /** The camera that acquires the canvas's texture, the lowest this frame draws. */
    first?: Eye;
}

interface Eye {
    eid: number;
    order: number;
    active: boolean;
    antialias: boolean;
    pin?: Size;
    rect?: Rect;
    lanes: Set<unknown>;
    before: number;
    after: number;
    surface?: Surface;
    /** The size its image is drawn at, resolved each frame. */
    size: Size;
    aspect: number;
    drawing: boolean;
    /** Every texture core holds for its view, by label. */
    held: Map<string, string>;
    view?: View;
    uniform?: number;
    ev100?: number;
    ambient?: number;
}

const AMBIENT = d.memoryLayoutOf(ViewUniforms, (view) => view.ambientColor).offset / 4;
const EXPOSURE = d.memoryLayoutOf(ViewUniforms, (view) => view.exposure).offset / 4;
const LANES = [DepthPrepass, NormalPrepass, BaseColorPrepass, EntityPrepass];

function clamp(at: number, length: number, size: number): [number, number] {
    if (at + length <= size) return [at, length];
    return at < size ? [at, size - at] : [Math.max(0, size - 1), size > 0 ? 1 : 0];
}

/**
 * Plays one World's cameras through `steps` random attachments, shares, settings, resizes, captures and frames, some
 * changed between two passes of a frame. After each frame, every camera's slot, size and packed view matches one built
 * afresh, and the live textures are exactly those its views need.
 */
async function play(
    app: Awaited<ReturnType<typeof createTestGpuApp>>,
    seed: number,
    steps: number,
    paths: Record<string, number>,
) {
    let state = seed + 1;
    const random = () => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
    const draw = (n: number) => Math.floor(random() * n);
    const { world } = app;
    const setting = RATIOS[seed % 4]!;
    const log: string[] = [];
    const did = (path: string, detail: unknown = "") => {
        paths[path] = (paths[path] ?? 0) + 1;
        log.push(`${path} ${detail}`);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-20).join(", ")}`).toEqual(want);
    };

    const live = new Map<GPUTexture, string>();
    // Core allocates through the World's device, and an attached texture through the native one.
    const native = rawDevice(world.gpu.device);
    const factories = [world.gpu.device, native].map((device) => {
        const create = device.createTexture;
        device.createTexture = (descriptor) => {
            const texture = create.call(device, descriptor);
            const { width, height, sampleCount } = texture;
            live.set(texture, `${descriptor.label} ${width}x${height}x${sampleCount}`);
            const destroy = texture.destroy.bind(texture);
            texture.destroy = () => {
                live.delete(texture);
                destroy();
            };
            return texture;
        };
        return () => {
            device.createTexture = create;
        };
    });

    let scale = 1;
    const canvases = [0, 1].map((): Surface => {
        const size = { width: 4 + draw(36), height: 4 + draw(36) };
        const canvas = Object.defineProperties(new TestCanvas(), {
            clientWidth: { get: () => size.width },
            clientHeight: { get: () => size.height },
            getContext: { value: () => context },
            getBoundingClientRect: { value: () => ({ ...size }) },
        }) as unknown as HTMLCanvasElement;
        const context = new CanvasContext(canvas, 1, 1);
        const surface: Surface = { canvas, size, backing: { width: 1, height: 1 } };
        const acquire = context.getCurrentTexture.bind(context);
        context.getCurrentTexture = () => {
            surface.acquired = acquire();
            return surface.acquired;
        };
        for (const side of ["width", "height"] as const) {
            let value = 1;
            Object.defineProperty(canvas, side, {
                get: () => value,
                set(next: number) {
                    value = next;
                    context.setSize(canvas.width ?? 1, canvas.height ?? 1);
                },
            });
        }
        return surface;
    });
    // Half the pages hold a canvas a camera without a target takes by itself.
    const taken = seed % 2 ? canvases[0] : undefined;
    const elements = canvases.map((surface) => surface.canvas);
    Object.assign(globalThis, {
        HTMLCanvasElement: TestCanvas,
        window: { devicePixelRatio: scale },
        document: { querySelector: () => taken?.canvas, querySelectorAll: () => elements },
    });
    let eyes: Eye[] = [];
    const captures: { surface: Surface; size: Size; got?: string; want?: string }[] = [];
    /** Views of destroyed cameras, which go at the next frame or at their eid's next lookup. */
    let ghosts: { eid: number; surface: Surface }[] = [];
    const camera = world.storage(Camera);

    const sharing = (surface: Surface) => eyes.filter((eye) => eye.surface === surface);
    const settle = (surface: Surface, want: string) => {
        for (const capture of captures) if (capture.surface === surface) capture.want ??= want;
    };
    /** The last view to leave a canvas takes the canvas's captures with it. */
    function leave(surface: Surface) {
        if (sharing(surface).length || ghosts.some((ghost) => ghost.surface === surface)) return;
        settle(surface, "canvas detached before presentation");
    }
    function exorcise(eid?: number) {
        const gone = ghosts.filter((ghost) => eid === undefined || ghost.eid === eid);
        ghosts = ghosts.filter((ghost) => !gone.includes(ghost));
        for (const { surface } of gone) leave(surface);
    }
    function release(eye: Eye) {
        const { surface } = eye;
        eye.surface = eye.view = eye.uniform = undefined;
        eye.drawing = false;
        eye.held.clear();
        if (surface) leave(surface);
    }
    /** Clamps a camera's rectangle to its target, as each frame writes it back. */
    function fit(eye: Eye, size: Size) {
        if (!eye.rect) return;
        const [x, width] = clamp(eye.rect.x, eye.rect.width, size.width);
        const [y, height] = clamp(eye.rect.y, eye.rect.height, size.height);
        eye.rect = { x, y, width, height };
    }
    function attach(eye: Eye, surface: Surface) {
        const { eid } = eye;
        exorcise(eid);
        const shared = sharing(surface).length || ghosts.some((ghost) => ghost.surface === surface);
        // The first camera on a canvas is sized as it attaches.
        if (surface.canvas && !shared) fit(eye, surface.size!);
        if (surface.canvas) attachCanvas(world, eid, surface.canvas);
        else if (surface.texture)
            check("a shared texture", attachTexture(world, eid, surface.texture), surface.texture);
        else if (surface.size) surface.texture = attachTexture(world, eid, surface.size);
        else attachView(world, eid);
        eye.surface = surface;
        eye.view = world.resource(Views).get(eid);
    }

    function change(drawing: boolean) {
        const eye = eyes[draw(eyes.length)];
        const kind = draw(drawing ? 3 : 17);
        if (!eye || (kind === 0 && eyes.length < 7)) {
            const eid = world.create();
            did("camera", eid);
            const next: Eye = {
                eid,
                order: draw(4) - 1,
                active: true,
                antialias: draw(2) === 0,
                lanes: new Set(),
                before: 0,
                after: 0,
                size: { width: 0, height: 0 },
                aspect: 1,
                drawing: false,
                held: new Map(),
            };
            eyes.push(next);
            world.add(eid, GlobalTransform, { translation: [draw(9), draw(9), draw(9)] });
            world.add(eid, Camera, {
                order: next.order,
                antialias: next.antialias ? 1 : 0,
                mode: draw(2) ? CameraMode.Perspective : CameraMode.Orthographic,
            });
        } else if (kind === 1) {
            if (!drawing && draw(3)) return;
            did("destroy", eye.eid);
            world.resource(EffectPasses).delete(eye.eid);
            world.destroy(eye.eid);
            eyes = eyes.filter((other) => other !== eye);
            if (drawing) detachView(world, eye.eid);
            else if (eye.surface) ghosts.push({ eid: eye.eid, surface: eye.surface });
            release(eye);
        } else if (kind === 2 && eye.surface) {
            if (!drawing && draw(2)) return;
            did("detach", eye.eid);
            detachView(world, eye.eid);
            release(eye);
        } else if (!eye.surface) {
            const kind = draw(6);
            const other = eyes[draw(eyes.length)]!.surface;
            const surface: Surface =
                kind < 3
                    ? canvases[draw(2)]!
                    : kind > 2 && draw(2) && other?.texture
                      ? other
                      : kind === 4
                        ? {}
                        : { size: { width: 1 + draw(40), height: 1 + draw(40) } };
            did(
                surface.canvas
                    ? "canvas"
                    : surface.texture
                      ? "share a texture"
                      : surface.size
                        ? "texture"
                        : "depth-only",
                eye.eid,
            );
            attach(eye, surface);
        } else if (kind < 5 || (!eye.active && draw(2))) {
            eye.active = !eye.active;
            did(eye.active ? "wake" : "sleep", eye.eid);
            camera.active.set(eye.eid, eye.active ? 1 : 0);
        } else if (kind === 5) {
            eye.order = draw(4) - 1;
            did("order", `${eye.eid} ${eye.order}`);
            camera.order.set(eye.eid, eye.order);
        } else if (kind === 6 && !eye.lanes.has(EntityPrepass)) {
            eye.antialias = !eye.antialias;
            did("antialias", eye.eid);
            camera.antialias.set(eye.eid, eye.antialias ? 1 : 0);
        } else if (kind === 7) {
            if (eye.pin) world.remove(eye.eid, Resolution);
            eye.pin = eye.pin ? undefined : { width: draw(12), height: draw(12) };
            did(eye.pin ? "pin" : "unpin", eye.eid);
            if (eye.pin) world.add(eye.eid, Resolution, eye.pin);
        } else if (kind < 10) {
            eye.rect = draw(4)
                ? { x: draw(30), y: draw(30), width: draw(30), height: draw(30) }
                : undefined;
            did(eye.rect ? "rectangle" : "no rectangle", eye.eid);
            if (eye.rect) world.add(eye.eid, CameraViewport, eye.rect);
            else world.remove(eye.eid, CameraViewport);
        } else if (kind === 10) {
            const lane = [...eye.lanes, ...LANES][draw(4)]!;
            if (lane === EntityPrepass && eye.antialias) return;
            did(eye.lanes.has(lane) ? "drop a prepass" : "ask for a prepass", eye.eid);
            if (eye.lanes.delete(lane)) world.remove(eye.eid, lane);
            else {
                eye.lanes.add(lane);
                world.add(eye.eid, lane);
            }
        } else if (kind === 11) {
            eye.before = draw(4);
            eye.after = draw(4);
            did("effects", `${eye.eid} ${eye.before}+${eye.after}`);
            const { before, after } = eye;
            let written: GPUTextureView | undefined;
            const pass =
                (i: number) =>
                (_: unknown, eid: number, view: View, from: GPUTextureView, to: GPUTextureView) => {
                    check(`an effect of ${eid} never reads what it writes`, from === to, false);
                    if (i && i !== before)
                        check(`effect ${i} of ${eid} reads the last one`, from === written, true);
                    if (after && i === before + after - 1)
                        check(`the last effect of ${eid} presents`, to === view.present, true);
                    written = to;
                    world
                        .frameEncoder()!
                        .beginRenderPass({
                            colorAttachments: [{ view: to, loadOp: "clear", storeOp: "store" }],
                        })
                        .end();
                };
            const passes = Array.from({ length: before + after }, (_, i) => pass(i));
            world.resource(EffectPasses).set(eye.eid, {
                before: passes.slice(0, before),
                after: passes.slice(before),
            });
        } else if (kind === 12) {
            if (draw(2)) {
                did("light", eye.eid);
                Object.assign(eye, { ev100: draw(12), ambient: draw(100) });
                world.add(eye.eid, Exposure, { ev100: eye.ev100 });
                world.add(eye.eid, AmbientLight, { color: 0xffffff, brightness: eye.ambient });
                return;
            }
            did("move", eye.eid);
            world.storage(GlobalTransform).translation.set(eye.eid, draw(9), draw(9), draw(9));
        } else if (kind === 13) {
            const surface = canvases[draw(2)]!;
            if (draw(4) === 0) {
                scale = [1, 1.5, 3][draw(3)]!;
                did("scale", scale);
                window.devicePixelRatio = scale;
                return;
            }
            const side = draw(2) ? "width" : "height";
            const { size, former } = surface;
            surface.former = { ...size! };
            // A window often goes back to the size it had.
            if (former && draw(4)) Object.assign(size!, former);
            else size![side] = draw(8) ? 1 + draw(40) : 0;
            did("resize", JSON.stringify(surface.size));
        } else {
            const surface = canvases[draw(2)]!;
            if (ghosts.some((ghost) => ghost.surface === surface)) return;
            did("capture");
            const { width, height } = surface.canvas!;
            const capture: (typeof captures)[number] = { surface, size: { width, height } };
            // A canvas no camera holds is read as a page's bitmap, which this page cannot give.
            if (!sharing(surface).length) capture.want = "requestAnimationFrame";
            captures.push(capture);
            captureFrame(surface.canvas!).then(
                (shot) => {
                    capture.got = `${shot.width}x${shot.height}`;
                },
                (error: Error) => {
                    capture.got = error.message;
                },
            );
        }
    }

    /** Every camera's place on its target and size, as this frame should resolve them. */
    function resolve() {
        const slots: Eye[] = [];
        exorcise();
        const ratio = setting === "auto" ? Math.min(Math.max(scale, 1), 2) : setting;
        if (taken)
            for (const eye of eyes) {
                if (eye.surface || !eye.active) continue;
                did("take the first canvas", eye.eid);
                eye.surface = taken;
                eye.view = world.resource(Views).get(eye.eid);
            }
        for (const eye of eyes) eye.drawing = false;
        lone = eyes
            .filter((eye) => eye.active && eye.surface && !eye.surface.size)
            .map((eye) => ({ eid: eye.eid, view: eye.view! }));
        for (const surface of canvases) surface.first = undefined;
        for (const surface of new Set(eyes.map((eye) => eye.surface))) {
            if (!surface?.size) continue;
            const stack = sharing(surface)
                .filter((eye) => eye.active)
                .sort((a, b) => a.order - b.order || a.eid - b.eid);
            const { size } = surface;
            const shown = size.width > 0 && size.height > 0;
            for (const [index, eye] of stack.entries()) {
                check(`the place of ${eye.eid}`, eye.view!.sortedIndexForTarget, index);
                let image: Size = { width: 0, height: 0 };
                if (!surface.canvas) image = size;
                else if (shown) {
                    const { width = 0, height = 0 } = eye.pin ?? {};
                    if (index && !eye.pin) image = surface.backing!;
                    else if (!width && !height)
                        image = {
                            width: Math.max(1, Math.floor(size.width * ratio)),
                            height: Math.max(1, Math.floor(size.height * ratio)),
                        };
                    else
                        image = {
                            width:
                                width ||
                                Math.max(1, Math.round((height * size.width) / size.height)),
                            height:
                                height ||
                                Math.max(1, Math.round((width * size.height) / size.width)),
                        };
                    if (!index) surface.backing = image;
                }
                eye.size = image;
                eye.aspect = image.height ? image.width / image.height : 1;
                if (eye.rect) {
                    fit(eye, size);
                    const { x, y, width, height } = eye.rect;
                    eye.aspect = height ? width / height : 1;
                    const part = (whole: number, length: number, of: number) =>
                        length ? Math.max(1, Math.floor((whole * length) / of)) : 0;
                    eye.size = {
                        width: part(image.width, width, size.width),
                        height: part(image.height, height, size.height),
                    };
                    const target = surface.backing ?? size;
                    const pixel = (at: number, whole: number, of: number) =>
                        of ? Math.floor((at * whole) / of) : 0;
                    const covers: Rect = {
                        x: pixel(x, target.width, size.width),
                        y: pixel(y, target.height, size.height),
                        width: 0,
                        height: 0,
                    };
                    covers.width = pixel(x + width, target.width, size.width) - covers.x;
                    covers.height = pixel(y + height, target.height, size.height) - covers.y;
                    const got = eye.view!.viewport!;
                    if (shown) check(`the pixels ${eye.eid} covers`, got, covers);
                    else check(`${eye.eid} covers none`, Math.min(got.width, got.height), 0);
                    // A rectangle under one pixel of its target covers none of it.
                    if (!covers.width || !covers.height) continue;
                }
                if (!shown) continue;
                eye.drawing = true;
                surface.first ??= eye;
                slots.push(eye);
            }
        }
        return slots;
    }

    let drawn: Eye[] = [];
    let lone: { eid: number; view: View }[] = [];
    world.resource(turns).push((place) => {
        if (place === 0) {
            drawn = resolve();
            for (const eye of drawn) {
                const { eid, held, size } = eye;
                const at = `${eid} ${size.width}x${size.height}x`;
                const hold = (key: string, label?: string) =>
                    label ? held.set(key, label) : held.delete(key);
                hold("offscreen", `shallot-offscreen-${at}1`);
                const alone = !eye.view!.sortedIndexForTarget && !eye.rect;
                hold("stacked", alone ? undefined : `shallot-stacked-${at}1`);
            }
        }
        for (const { eid, held, size, antialias, lanes, drawing } of eyes) {
            if (!drawing) continue;
            const samples = antialias ? 4 : 1;
            const at = `${eid} ${size.width}x${size.height}x${samples}`;
            const names = ["depth", "normal", "base-color", "entities"];
            if (place === 1)
                for (const [i, lane] of LANES.entries()) {
                    // Stored depth stays with the view once any lane has asked for it.
                    if (i === 0 ? lanes.size : lanes.has(lane))
                        held.set(names[i]!, `standard-${names[i]}-${at}`);
                    else if (i) held.delete(names[i]!);
                }
            if (place !== 2) continue;
            held.set("color depth", `standard-color-depth-${at}`);
            if (antialias) held.set("color", `standard-color-msaa-${at}`);
            else held.delete("color");
        }
        if (place === 2)
            for (const eye of eyes) {
                if (!eye.drawing || draw(3)) continue;
                const { eid, held, size } = eye;
                const view = eye.view!;
                did("scene effects", eid);
                const at = `${size.width}x${size.height}x1`;
                for (const slot of ["a", "b"])
                    if (held.has(slot) && !held.get(slot)!.endsWith(` ${at}`)) held.delete(slot);
                for (let n = 0; n < 1 + draw(3); n++) {
                    const from = view.framebuffer;
                    const { read, write } = sceneTransform(world, view, eid);
                    check("a scene effect reads the scene", read === from, true);
                    check("and writes the next one", write === view.framebuffer, true);
                    check("never the same", read === write, false);
                    const slot = n % 2 ? "b" : "a";
                    held.set(slot, `scene-scratch-${eid}-${slot} ${at}`);
                }
            }
        if (draw(12) === 0) change(true);
        if (place !== 2) return;
        for (const eye of eyes) {
            if (!eye.drawing) continue;
            const { width, height } = eye.size;
            for (let i = 0; i < 4; i++) {
                const count = i < 2 ? eye.before : eye.after;
                if (i % 2 < count)
                    eye.held.set(`effect ${i}`, `effect-intermediate ${width}x${height}x1`);
                else eye.held.delete(`effect ${i}`);
            }
        }
    });

    function present() {
        // A browser hands each frame a new texture.
        const reused = draw(5) === 0;
        for (const { canvas } of canvases) {
            if (reused) continue;
            const context = canvas!.getContext("webgpu") as unknown as CanvasContext;
            context.setSize(canvas!.width + 1, canvas!.height);
            context.setSize(canvas!.width, canvas!.height);
        }
        did(reused ? "frame on the last texture" : "frame");
        // A later camera at the same order warns once; which one is not this test's claim.
        const warn = console.warn;
        console.warn = (message: string) => {
            if (!/share Camera\.order/.test(message)) warn(message);
        };
        try {
            world.step(0);
        } finally {
            console.warn = warn;
        }
        for (const surface of canvases) {
            const { width, height } = surface.canvas!;
            const shown = surface.first?.drawing;
            for (const capture of captures) {
                if (capture.surface !== surface) continue;
                const { size } = capture;
                capture.want ??= !shown
                    ? "no canvas texture in the presenting frame"
                    : surface.acquired === surface.spent
                      ? "canvas texture already used by an earlier frame"
                      : size.width === width && size.height === height
                        ? `${width}x${height}`
                        : "canvas resized before presentation";
            }
            if (surface.first) surface.spent = surface.acquired;
        }
    }

    for (let step = 0; step < steps; step++) {
        if (draw(3)) {
            change(false);
            continue;
        }
        present();
        const frame = world.resource(renderFrameKey);
        const { viewStaging, viewBuffers, shadeCount, viewCount } = world.resource(RenderContext);
        check("each drawing camera takes one slot", shadeCount, drawn.length);
        const uniforms = new Set<number>();
        for (const eye of drawn) {
            const { eid, view, size } = eye;
            // Detached between two passes, it may already hold a view of the next frame.
            if (!view || !eye.drawing) continue;
            check(`the size of ${eid}`, { width: view.width, height: view.height }, size);
            check(
                `the view in the slot of ${eid}`,
                frame.presentingViews[view.slot] === view,
                true,
            );
            check(
                `the uniform index of ${eid}`,
                view.uniformIndex,
                eye.uniform ?? view.uniformIndex,
            );
            eye.uniform = view.uniformIndex;
            uniforms.add(view.uniformIndex!);
            check(
                `the uniforms of ${eid}`,
                viewBuffers[view.slot] === frame.viewUniforms[view.uniformIndex!],
                true,
            );
            const clip = new Float32Array(16);
            const matrix = new Float32Array(16);
            computeClipFromWorld(world, eid, eye.aspect, clip, undefined, matrix);
            check(`the clip matrix of ${eid}`, frame.clipFromWorlds[view.slot], clip);
            check(`the projection of ${eid}`, frame.clipFromViews[view.slot], matrix);
            computeViewFromWorld(world, eid, matrix);
            check(`the view matrix of ${eid}`, view.viewFromWorld, matrix);
            const at = (view.slot * VIEW_BYTES) / 4;
            check(
                `the resolution of ${eid}`,
                [...viewStaging.subarray(at + 16, at + 18)],
                [size.width, size.height],
            );
            if (eye.ambient !== undefined)
                check(
                    `the light of ${eid}`,
                    [viewStaging[at + AMBIENT], viewStaging[at + EXPOSURE]],
                    [eye.ambient, Math.fround(2 ** -eye.ev100! / 1.2)],
                );
            if (eye.rect)
                check(`the rectangle of ${eid}`, world.get(eid, CameraViewport), eye.rect);
        }
        check(
            "no two views share uniforms",
            uniforms.size,
            drawn.filter((eye) => eye.drawing).length,
        );
        const depthOnly = lone.filter(({ view }) => eyes.some((eye) => eye.view === view));
        const above = new Set(depthOnly.map(({ view }) => view.slot));
        check("each active depth-only view takes one more", viewCount - shadeCount, lone.length);
        check("no two depth-only views share a slot", above.size, depthOnly.length);
        for (const { eid, view } of depthOnly) {
            const clip = new Float32Array(16);
            computeClipFromWorld(world, eid, 1, clip);
            const { slot } = view;
            check(`${eid} is above the drawn`, slot >= shadeCount && slot < viewCount, true);
            check(`the projection of ${eid}`, frame.clipFromWorlds[slot], clip);
        }
        const textures = new Set(eyes.flatMap((eye) => eye.surface?.texture ?? []));
        check(
            "the live textures",
            [...live.values()].filter((label) => !label.startsWith("headless-canvas")).sort(),
            [
                ...eyes.flatMap((eye) => [...eye.held.values()]),
                ...[...textures].map((t) => `camera final texture ${t.width}x${t.height}x1`),
            ].sort(),
        );
    }
    await native.queue.onSubmittedWorkDone();
    for (const surface of canvases) settle(surface, "world disposed before presentation");
    app.dispose();
    await new Promise((resolve) => setTimeout(resolve));
    for (const { got = "nothing", want = "" } of captures) {
        did(`capture: ${want.replace(/\d+x\d+/, "a frame")}`);
        if (!got.includes(want)) check("a capture", got, want);
    }
    check(
        "a disposed World leaves no texture",
        [...live.values()].filter((label) => !label.startsWith("headless-canvas")),
        [],
    );
    for (const restore of factories) restore();
}

const globals = ["HTMLCanvasElement", "window", "document"].map(
    (name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const,
);
let restoreHost: () => void;
beforeAll(() => {
    restoreHost = useWebRenderingHost();
});
afterAll(() => {
    restoreHost();
    for (const [name, descriptor] of globals)
        if (descriptor) Object.defineProperty(globalThis, name, descriptor);
        else Reflect.deleteProperty(globalThis, name);
});

const paths: Record<string, number> = {};
// A few seeds a test, so a busy host has the tier's time for each.
test.each([0, 4, 8, 12])(
    "every order of attaching, sharing, sizing and dropping cameras draws each from a fresh view and keeps only its textures, from seed %d",
    async (from) => {
        for (let seed = from; seed < from + 4; seed++) {
            const app = subjects()[seed]!;
            const { device } = app.world.gpu;
            device.pushErrorScope("validation");
            await play(app, seed, 240, paths);
            const error = await rawDevice(device).popErrorScope();
            expect(error?.message ?? null, `seed: ${seed}`).toBeNull();
        }
    },
);

test("those orders reach the rare paths", () => {
    for (const path of ["share a texture", "drop a prepass", "capture: a frame", "scale", "sleep"])
        expect(paths[path], path).toBeGreaterThan(5);
});

test("cleanup", () => disposeGpuApps(subjects()));
