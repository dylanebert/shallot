import type { Plugin, System, World } from "../../engine";
import { component, u32 } from "../../engine";
import {
    beginRenderPass,
    draw,
    endRenderPass,
    precompile,
    setRenderBindGroup,
    setRenderPipeline,
} from "../../engine/runtime";
import { ColorGrading, GradingConfig } from "./color-grading";
import {
    BeginFrameSystem,
    Camera,
    INITIAL_VIEW_CAPACITY,
    PresentationSystem,
    RenderingPlugin,
    type View,
    Views,
} from "./substrate";
import { composite } from "./tonemapping";
import { viewUniformIndex } from "./view";

export { ColorGrading } from "./color-grading";
export { TonemappingMethod } from "./tonemap";

/** Per-camera presentation; absent cameras use TonyMcMapface. None only display-encodes
 * linear input, bypassing grading, exposure and dither. Linear keeps them with an identity curve. */
export const Tonemapping = component("Tonemapping", { method: u32 });

/** Per-camera debanding in gamma-2.2 space before display encoding. Enabled when absent;
 * set enabled to 0 to disable. TonemappingMethod.None always bypasses dither.
 */
export const DebandDither = component(
    "DebandDither",
    { enabled: u32 },
    { defaults: () => ({ enabled: 1 }) },
);

/** Camera marker: core skips this view's tonemapping and EffectPasses.
 * The replacement owns grading and encoding and must write every presented pixel
 * through `world.frameEncoder()` after PresentationSystem and before engine submission.
 * Above the bottom camera of a shared target, `view.present` is the camera's own image, blended
 * over the cameras below by the premultiplied alpha the replacement writes.
 * Removing the marker resumes core presentation on the next draw.
 */
export const CustomPresentation = component("CustomPresentation", {});

/** An effect records commands on the frame encoder. Input and output never alias.
 * A camera's effects read and write only its own image: on a shared target, a lower camera's effects
 * never reach a higher camera's pixels, and a higher camera's reach the pixels below only through
 * the premultiplied alpha its last pass writes, which blends its image over them. Input color is
 * premultiplied by that alpha; a pass that keeps its input's alpha outside what it draws, as the shipped
 * effects do, leaves the cameras below untouched there.
 * Before-tonemapping passes receive linear HDR; after-tonemapping passes receive
 * encoded display-referred values in an rgba8unorm intermediate. The last pass
 * writes the presented target in the preferred canvas format. Before outputs are
 * rgba16float; non-final after outputs are rgba8unorm. Register before the view draws; keep registrations
 * stable during draw. A pass must write every output pixel.
 */
export type EffectPass = (
    world: World,
    eid: number,
    view: View,
    input: GPUTextureView,
    output: GPUTextureView,
) => void;
export const EffectPasses = {
    create: () => new Map<number, { before: EffectPass[]; after: EffectPass[] }>(),
};

interface Target {
    texture: GPUTexture;
    view: GPUTextureView;
}
interface Targets {
    eid: number;
    width: number;
    height: number;
    hdr: Target[];
    display: Target[];
}
const tonemappingState = () => {
    const bytes = new Float32Array(30);
    return {
        configs: [] as ReturnType<typeof configBuffer>[],
        built: null as ReturnType<typeof composite> | null,
        pipeline: null as GPURenderPipeline | null,
        displayPipeline: null as GPURenderPipeline | null,
        buffers: [] as GPUBuffer[],
        groups: new WeakMap<View, { input: GPUTextureView; index: number; group: GPUBindGroup }>(),
        targets: new Map<View, Targets>(),
        bytes,
        words: new Uint32Array(bytes.buffer),
        pass: {
            label: "tonemapping",
            colorAttachments: [{ view: null!, loadOp: "clear", storeOp: "store" }],
        } as GPURenderPassDescriptor,
    };
};
export const tonemappingStateKey = { create: tonemappingState };

function configBuffer(world: World, index: number) {
    return world.gpu.root
        .createBuffer(GradingConfig)
        .$usage("uniform")
        .$name(`tonemapping-config-${index}`);
}

function target(world: World, view: View, format: GPUTextureFormat): Target {
    const texture = world.gpu.device.createTexture({
        label: "effect-intermediate",
        size: [view.width, view.height],
        format,
        usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.RENDER_ATTACHMENT,
    });
    return { texture, view: texture.createView() };
}
function destroyTargets(targets: Targets) {
    for (const t of targets.hdr) t.texture.destroy();
    for (const t of targets.display) t.texture.destroy();
}

function pruneTargets(this: World, targets: Targets, view: View): void {
    if (this.resource(Views).get(targets.eid) !== view) {
        destroyTargets(targets);
        this.resource(tonemappingStateKey).targets.delete(view);
    }
}
function intermediates(world: World, eid: number, view: View, before: number, after: number) {
    const state = world.resource(tonemappingStateKey);
    let targets = state.targets.get(view);
    if (!targets || targets.width !== view.width || targets.height !== view.height) {
        if (targets) destroyTargets(targets);
        targets = { eid, width: view.width, height: view.height, hdr: [], display: [] };
        state.targets.set(view, targets);
    }
    const hdrCount = Math.min(before, 2);
    const displayCount = Math.min(after, 2);
    while (targets.hdr.length < hdrCount) targets.hdr.push(target(world, view, "rgba16float"));
    while (targets.display.length < displayCount)
        targets.display.push(target(world, view, "rgba8unorm"));
    while (targets.hdr.length > hdrCount) targets.hdr.pop()!.texture.destroy();
    while (targets.display.length > displayCount) targets.display.pop()!.texture.destroy();
    return targets;
}

const CAMERAS = [Camera];
const SECTION_FIELDS = ["saturation", "contrast", "gamma", "gain", "lift"] as const;
export const TonemappingSystem: System = {
    name: "tonemapping",
    group: "draw",
    after: [BeginFrameSystem, PresentationSystem],
    update(world) {
        const state = world.resource(tonemappingStateKey);
        if (!state.built || !state.pipeline) return;
        const device = world.gpu.device;
        const grading = world.storage(ColorGrading);
        const methods = world.storage(Tonemapping);
        const dither = world.storage(DebandDither);
        for (const eid of world.query(CAMERAS)) {
            const view = world.resource(Views).get(eid);
            if (!view?.present || !view.framebuffer || world.has(eid, CustomPresentation)) continue;
            const encoder = world.frameEncoder()!;
            const effects = world.resource(EffectPasses).get(eid);
            const before = effects?.before.length ?? 0;
            const after = effects?.after.length ?? 0;
            const targets = intermediates(world, eid, view, before, after);
            let input = view.framebuffer;
            for (let i = 0; i < before; i++) {
                const output = targets.hdr[i % 2].view;
                effects!.before[i](world, eid, view, input, output);
                input = output;
            }
            const b = state.bytes;
            const hasGrade = world.has(eid, ColorGrading);
            b[0] = hasGrade ? grading.exposure.get(eid) : 0;
            b[1] = hasGrade ? grading.temperature.get(eid) : 0;
            b[2] = hasGrade ? grading.tint.get(eid) : 0;
            b[3] = hasGrade ? grading.hue.get(eid) : 0;
            b[4] = hasGrade ? grading.postSaturation.get(eid) : 1;
            b[5] = 0;
            b[6] = hasGrade ? grading.midtonesRange.x.get(eid) : 0.2;
            b[7] = hasGrade ? grading.midtonesRange.y.get(eid) : 0.7;
            for (let i = 0; i < 5; i++) {
                const field = grading[SECTION_FIELDS[i]];
                b[8 + i * 4] = hasGrade ? field.x.get(eid) : i === 4 ? 0 : 1;
                b[9 + i * 4] = hasGrade ? field.y.get(eid) : i === 4 ? 0 : 1;
                b[10 + i * 4] = hasGrade ? field.z.get(eid) : i === 4 ? 0 : 1;
                b[11 + i * 4] = 0;
            }
            state.words[5] = world.has(eid, Tonemapping) ? methods.method.get(eid) : 0;
            state.words[28] = world.has(eid, DebandDither) ? dither.enabled.get(eid) : 1;
            state.words[29] = view.sortedIndexForTarget ? 1 : 0;
            const index = viewUniformIndex(world, view);
            while (state.configs.length <= index) {
                const config = configBuffer(world, state.configs.length);
                state.configs.push(config);
                state.buffers.push(world.gpu.root.unwrap(config));
            }
            device.queue.writeBuffer(state.buffers[index], 0, b);
            let cached = state.groups.get(view);
            if (!cached || cached.input !== input || cached.index !== index) {
                cached = {
                    input,
                    index,
                    group: device.createBindGroup({
                        layout: world.gpu.root.unwrap(state.built.layout),
                        entries: [
                            { binding: 0, resource: input },
                            { binding: 1, resource: { buffer: state.buffers[index] } },
                            { binding: 2, resource: state.built.lut },
                            { binding: 3, resource: state.built.sampler },
                            { binding: 4, resource: state.built.agx },
                        ],
                    }),
                };
                state.groups.set(view, cached);
            }
            const attachment = (state.pass.colorAttachments as GPURenderPassColorAttachment[])[0];
            attachment.view = after ? targets.display[0].view : view.present;
            state.pass.timestampWrites = world.gpu.span?.("tonemapping");
            const pass = beginRenderPass(encoder, state.pass);
            setRenderPipeline(pass, after ? state.displayPipeline! : state.pipeline);
            setRenderBindGroup(pass, 0, cached.group);
            draw(pass, 3);
            endRenderPass(pass);
            input = attachment.view;
            for (let i = 0; i < after; i++) {
                const output = i === after - 1 ? view.present : targets.display[(i + 1) % 2].view;
                effects!.after[i](world, eid, view, input, output);
                input = output;
            }
        }
        state.targets.forEach(pruneTargets, world);
    },
};

/** Included by CorePipelinePlugin, not a separate presentation pass. */
export const TonemappingPlugin: Plugin = {
    gpu: {},
    name: "Tonemapping",
    dependencies: [RenderingPlugin],
    components: [Tonemapping, DebandDither, CustomPresentation, ColorGrading],
    initialize(world) {
        world.resource(tonemappingStateKey);
        world.resource(EffectPasses);
    },
    async warm(world) {
        const state = world.resource(tonemappingStateKey);
        for (const buffer of state.configs) buffer.destroy();
        state.configs.length = 0;
        state.groups = new WeakMap();
        for (let index = 0; index < INITIAL_VIEW_CAPACITY; index++)
            state.configs.push(configBuffer(world, index));
        state.buffers = state.configs.map((buffer) => world.gpu.root.unwrap(buffer));
        state.built = composite(world, navigator.gpu.getPreferredCanvasFormat());
        state.pipeline = world.gpu.root.unwrap(state.built.pipeline);
        const display = composite(world, "rgba8unorm");
        state.displayPipeline = world.gpu.root.unwrap(display.pipeline);
        precompile(world, "tonemapping-display", () => [state.displayPipeline!]);
        precompile(world, "tonemapping", () => [state.pipeline!]);
    },
    dispose(world) {
        const state = world.resource(tonemappingStateKey);
        for (const targets of state.targets.values()) destroyTargets(targets);
        state.targets.clear();
        for (const buffer of state.configs) buffer.destroy();
        state.configs.length = 0;
        state.buffers.length = 0;
        state.groups = new WeakMap();
        state.pipeline = null;
        state.displayPipeline = null;
        state.built = null;
        world.resource(EffectPasses).clear();
    },
};
