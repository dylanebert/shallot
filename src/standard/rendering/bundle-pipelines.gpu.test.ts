import { afterAll, expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import {
    compileGpuFile,
    createTestGpuApp,
    disposeGpuApps,
    gpuRequirements,
} from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    AmbientLight,
    attachTexture,
    Camera,
    captureTexture,
    DEPTH_FORMAT,
    DepthPrepass,
    DirectionalLight,
    NormalPrepass,
    PointLight,
    RenderContext,
    RenderPhases,
    SAMPLE_COUNT,
    SpotLight,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { lookAtRotation, type World } from "../../engine";
import { rawDevice } from "../../engine/runtime";
import { StandardRenderer } from "./forward";
import {
    BackgroundContext,
    backgroundLayout,
    CameraBackground,
    MaterialPlugin,
    materialType,
    registerBackground,
    StandardRenderingPlugin,
} from "./index";
import { AlphaMode, Materials, MeshMaterial, StandardMaterial } from "./material";
import { MeshRenderPlugin } from "./mesh-render";

setDefaultTimeout(TIMEOUT.gpu);

const VaryingParameters = d.struct({ color: d.vec4f });
const VaryingMaterial = materialType({
    name: "BundleVaryingMaterial",
    parameters: VaryingParameters,
    varyings: { tint: d.vec4f },
    vertex: (input) => {
        "use gpu";
        return { world: input.world, worldNormal: input.worldNormal, tint: input.parameters.color };
    },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.tint);
    },
    defaults: { color: d.vec4f(1) },
});

const plugins = [StandardRenderingPlugin, MeshRenderPlugin, MaterialPlugin(VaryingMaterial)];

// The alpha keys whose pipelines draw opaque, and so are primed into bundles
const OPAQUE = 0;
const MASK = 1;
const ALPHA_TO_COVERAGE = 5;
const KEYS = [OPAQUE, MASK, ALPHA_TO_COVERAGE];
const MODES = [AlphaMode.Opaque, AlphaMode.Mask(0.5), AlphaMode.AlphaToCoverage];
const SURFACES = ["StandardMaterial", "BundleVaryingMaterial"];

type Bundled = { label: string; fragment: boolean };
type Sink = {
    into: Bundled[];
    bundledIndirect: number;
    passIndirect: number;
    bundledVertices: number;
    executions: string[];
    directPasses: Set<string>;
};

// WebKit fails `setPipeline` on a bundle encoder given a pipeline with no fragment stage, though Dawn
// and the spec accept it; this device records each bundled pipeline so the test holds WebKit's rule.
// WebKit also replays a bundle holding an indirect draw into new Metal command buffers on every
// executeBundles (bugs.webkit.org/show_bug.cgi?id=320490); the device counts indirect draws by encoder.
function bundleRecorder(device: GPUDevice): Sink {
    const fragmentless = new WeakSet<GPURenderPipeline>();
    const sink: Sink = {
        into: [],
        bundledIndirect: 0,
        passIndirect: 0,
        bundledVertices: 0,
        executions: [],
        directPasses: new Set(),
    };
    const create = device.createRenderPipeline.bind(device);
    device.createRenderPipeline = (descriptor) => {
        const pipeline = create(descriptor);
        if (!descriptor.fragment) fragmentless.add(pipeline);
        return pipeline;
    };
    const createAsync = device.createRenderPipelineAsync.bind(device);
    device.createRenderPipelineAsync = async (descriptor) => {
        const pipeline = await createAsync(descriptor);
        if (!descriptor.fragment) fragmentless.add(pipeline);
        return pipeline;
    };
    const createBundle = device.createRenderBundleEncoder.bind(device);
    device.createRenderBundleEncoder = (descriptor) => {
        const encoder = createBundle(descriptor);
        const setPipeline = encoder.setPipeline.bind(encoder);
        encoder.setPipeline = (pipeline) => {
            sink.into.push({ label: pipeline.label, fragment: !fragmentless.has(pipeline) });
            setPipeline(pipeline);
        };
        for (const name of ["drawIndirect", "drawIndexedIndirect"] as const) {
            const indirect = encoder[name].bind(encoder);
            encoder[name] = (buffer, offset) => {
                sink.bundledIndirect++;
                indirect(buffer, offset);
            };
        }
        const draw = encoder.draw.bind(encoder);
        encoder.draw = (vertices, instances, firstVertex, firstInstance) => {
            sink.bundledVertices += vertices;
            draw(vertices, instances, firstVertex, firstInstance);
        };
        return encoder;
    };
    const createEncoder = device.createCommandEncoder.bind(device);
    device.createCommandEncoder = (descriptor) => {
        const encoder = createEncoder(descriptor);
        const begin = encoder.beginRenderPass.bind(encoder);
        encoder.beginRenderPass = (passDescriptor) => {
            const pass = begin(passDescriptor);
            const indirect = pass.drawIndexedIndirect.bind(pass);
            pass.drawIndexedIndirect = (buffer, offset) => {
                sink.passIndirect++;
                sink.directPasses.add(pass.label);
                indirect(buffer, offset);
            };
            const execute = pass.executeBundles.bind(pass);
            pass.executeBundles = (bundles) => {
                sink.executions.push(pass.label);
                execute(bundles);
            };
            return pass;
        };
        return encoder;
    };
    return sink;
}

function camera(
    world: World,
    config: { antialias: number; order?: number },
    target?: ReturnType<typeof attachTexture>,
) {
    const eid = world.create();
    world.add(eid, Transform, { translation: [0, 0, 8, 0] });
    world.add(eid, Camera, config);
    world.add(eid, AmbientLight, { brightness: 0.2 });
    world.add(eid, StandardRenderer);
    world.add(eid, DepthPrepass);
    return { eid, target: attachTexture(world, eid, target ?? { width: 32, height: 32 }) };
}

function surfaces(world: World): void {
    let x = -2.5;
    for (const mode of MODES) {
        for (const handle of [
            world.resource(Materials).add(StandardMaterial(), { alphaMode: mode }),
            world.resource(VaryingMaterial).add({ color: d.vec4f(1) }, { alphaMode: mode }),
        ]) {
            const eid = world.create();
            world.add(eid, Transform, { translation: [x, 0, 0, 0], scale: [0.4, 0.4, 0.4, 0] });
            world.add(eid, MeshInstance);
            world.add(eid, MeshMaterial, handle);
            x += 1;
        }
    }
}

async function frames(world: World, device: GPUDevice): Promise<string | null> {
    device.pushErrorScope("validation");
    world.step(0);
    world.step(0);
    return (await device.popErrorScope())?.message ?? null;
}

const subjects = compileGpuFile(import.meta.path, async () => {
    const owner = await createTestGpuApp({
        defaults: false,
        plugins: [{ name: "BundlePipelinesTestDevice", gpu: gpuRequirements(plugins) }],
    });
    const device = rawDevice(owner.world.gpu.device);
    const sink = bundleRecorder(device);

    // AA on and off with a prepass each, and an AA camera stacked over another on one target;
    // a shadowed sun and point light
    const scene: Bundled[] = (sink.into = []);
    let captureCamera = 0;
    let normalCamera = 0;
    const litConfig: Parameters<typeof createTestGpuApp>[0] = {
        defaults: false,
        plugins: [
            ...plugins,
            {
                name: "BundleLitScene",
                dependencies: plugins,
                initialize(world) {
                    captureCamera = camera(world, { antialias: 1 }).eid;
                    const background = registerBackground(world, {
                        name: "BundleTestBackground",
                        layout: backgroundLayout({}),
                        fs: tgpu.fn(
                            [BackgroundContext],
                            d.vec3f,
                        )(() => {
                            "use gpu";
                            return d.vec3f(0, 0, 1);
                        }),
                    });
                    world.add(captureCamera, CameraBackground, { background });
                    normalCamera = camera(world, { antialias: 0 }).eid;
                    world.add(normalCamera, NormalPrepass);
                    const { target: lower } = camera(world, { antialias: 1 });
                    camera(world, { antialias: 1, order: 1 }, lower);
                    surfaces(world);
                    const sun = world.create();
                    world.add(sun, Transform, {
                        rotation: lookAtRotation(0, 0, 0, -0.3, -0.3, -1),
                    });
                    world.add(sun, DirectionalLight, {
                        illuminance: 9406.831,
                        shadowMapsEnabled: 1,
                    });
                    const point = world.create();
                    world.add(point, Transform, { translation: [0, 1, 3, 0] });
                    world.add(point, PointLight, {
                        intensity: 788064.8,
                        range: 20,
                        shadowMapsEnabled: 1,
                    });
                },
            },
        ],
    };
    const lit = await createTestGpuApp({ ...litConfig, device });
    const directCamera = captureCamera;
    const sceneError = await frames(lit.world, device);
    const bundled = await createTestGpuApp(litConfig);
    const bundledCamera = captureCamera;
    const bundledDevice = rawDevice(bundled.world.gpu.device);
    const cached = bundleRecorder(bundledDevice);

    // a spot light is the only shadow caster
    const spotted: Bundled[] = (sink.into = []);
    const spot = await createTestGpuApp({
        defaults: false,
        device,
        plugins: [
            ...plugins,
            {
                name: "BundleSpotScene",
                dependencies: plugins,
                initialize(world) {
                    camera(world, { antialias: 1 });
                    surfaces(world);
                    const light = world.create();
                    world.add(light, Transform, { translation: [0, 0, 4, 0] });
                    world.add(light, SpotLight, {
                        intensity: 788064.8,
                        range: 20,
                        shadowMapsEnabled: 1,
                    });
                },
            },
        ],
    });
    const spotError = await frames(spot.world, device);

    const indirect = { bundled: sink.bundledIndirect, pass: sink.passIndirect };
    return {
        owner,
        lit,
        spot,
        scene,
        sceneError,
        spotted,
        spotError,
        indirect,
        directCamera,
        bundledCamera,
        normalCamera,
        bundled,
        bundledDevice,
        cached,
    };
});

function families(): string[] {
    const out: string[] = [];
    for (const surface of SURFACES) {
        for (const key of KEYS) {
            out.push(
                `standard-${surface}-${key}`,
                `standard-${surface}-${key}-1x`,
                `standard-prepass-${surface}-${key}-4x`,
                `standard-prepass-${surface}-${key}-1x`,
                `standard-cascade-${surface}-${key}`,
                `standard-point-${surface}-${key}`,
            );
        }
        out.push(`standard-${surface}-${ALPHA_TO_COVERAGE}-stacked`);
    }
    return out;
}

test("every pipeline family standard primes into a render bundle has a fragment stage", () => {
    const { scene, sceneError, spotted, spotError } = subjects();
    expect(sceneError).toBeNull();
    expect(spotError).toBeNull();
    const reached = new Set(scene.map((step) => step.label));
    expect(families().filter((label) => !reached.has(label))).toEqual([]);
    const spotReached = new Set(spotted.map((step) => step.label));
    const spotFamilies = SURFACES.flatMap((s) => KEYS.map((k) => `standard-point-${s}-${k}`));
    expect(spotFamilies.filter((label) => !spotReached.has(label))).toEqual([]);
    expect([...scene, ...spotted].filter((step) => !step.fragment)).toEqual([]);
});

test("standard frames draw indirect in their passes, never in a render bundle", () => {
    const { indirect } = subjects();
    expect(indirect.bundled).toBe(0);
    expect(indirect.pass).toBeGreaterThan(0);
});

test("installed Dawn reuses only qualified passes and matches direct pixels through AA changes", async () => {
    const { lit, bundled, bundledDevice, cached, directCamera, bundledCamera, normalCamera } =
        subjects();
    const compare = async () => {
        const direct = await captureTexture(lit.world, directCamera);
        const replayed = await captureTexture(bundled.world, bundledCamera);
        expect(replayed.rgba).toEqual(direct.rgba);
        expect(direct.rgba.some((value, index) => value !== direct.rgba[index % 4])).toBe(true);
    };
    const colorCounts: number[] = [];
    bundled.world.gpu.indirect = (label, count) => {
        if (label === "standard:color") colorCounts.push(count);
    };
    bundledDevice.pushErrorScope("validation");
    bundled.world.step(0);
    expect(cached.bundledIndirect).toBe(0);
    expect(cached.executions).toEqual([]);
    bundled.world.step(0);
    expect(cached.executions).toContain(`standard-color/${bundledCamera}`);
    expect(cached.bundledVertices).toBe(3);
    expect(colorCounts).toEqual(Array(8).fill(6));
    bundled.world.step(0);
    expect(cached.executions).toContain(`standard-prepass/${bundledCamera}`);
    expect(cached.executions).not.toContain(`standard-prepass/${normalCamera}`);
    expect(cached.directPasses.has(`standard-prepass/${normalCamera}`)).toBe(true);
    expect(cached.executions).toContain("standard-cascadeshadow");
    expect(cached.executions).not.toContain("standard-pointshadow");
    expect(cached.directPasses.has("standard-pointshadow")).toBe(true);
    await compare();
    lit.world.storage(Camera).antialias.set(directCamera, 0);
    bundled.world.storage(Camera).antialias.set(bundledCamera, 0);
    const colorPass = `standard-color/${bundledCamera}`;
    cached.executions.length = 0;
    lit.world.step(0);
    bundled.world.step(0);
    expect(cached.executions).not.toContain(colorPass);
    await compare();
    lit.world.step(0);
    bundled.world.step(0);
    expect(cached.executions).toContain(colorPass);
    await compare();
    expect(await bundledDevice.popErrorScope()).toBeNull();
});

test.each(["peer renderer", "augmented standard renderer"])(
    "%s retains vertex bindings across standard draws",
    async (kind) => {
        const { bundled, bundledDevice: device, bundledCamera: eid, cached } = subjects();
        const { world } = bundled;
        const antialias = world.storage(Camera).antialias;
        // Change the sample count to force a direct first frame regardless of earlier tests.
        const aa = antialias.get(eid) === 0;
        antialias.set(eid, Number(aa));
        const colorPass = `standard-color/${eid}`;
        const depthPass = `standard-prepass/${eid}`;
        const shader = device.createShaderModule({
            code: `
            @vertex fn vs(@location(0) position: vec2f) -> @builtin(position) vec4f {
                return vec4f(position, 0, 1);
            }
            @fragment fn fs() -> @location(0) vec4f { return vec4f(1); }
        `,
        });
        const pipeline = await device.createRenderPipelineAsync({
            layout: "auto",
            vertex: {
                module: shader,
                entryPoint: "vs",
                buffers: [
                    {
                        arrayStride: 8,
                        attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }],
                    },
                ],
            },
            fragment: {
                module: shader,
                entryPoint: "fs",
                targets: [{ format: world.resource(RenderContext).format }],
            },
            depthStencil: {
                format: DEPTH_FORMAT,
                depthWriteEnabled: false,
                depthCompare: "always",
            },
            multisample: { count: aa ? SAMPLE_COUNT : 1 },
        });
        const vertices = device.createBuffer({ size: 24, usage: GPUBufferUsage.VERTEX });
        const renderers = world.resource(RenderPhases);
        const standard = renderers[0];
        const { opaque } = standard;
        const extension: typeof standard = {
            opaque(_world, camera, _view, pass) {
                if (camera === eid) pass.setVertexBuffer(0, vertices);
            },
            afterOpaque(_world, camera, _view, pass) {
                if (camera !== eid) return;
                pass.setPipeline(pipeline);
                pass.draw(3);
            },
        };
        if (kind === "peer renderer") renderers.unshift(extension);
        else {
            standard.opaque = (world, camera, view, pass) => {
                extension.opaque?.(world, camera, view, pass);
                opaque?.(world, camera, view, pass);
            };
            standard.afterOpaque = extension.afterOpaque;
        }
        try {
            for (const frame of ["first direct frame", "stable reuse frame"]) {
                cached.executions.length = 0;
                cached.directPasses.clear();
                device.pushErrorScope("validation");
                world.step(0);
                const error = await device.popErrorScope();
                expect({
                    frame,
                    error: error?.message ?? null,
                    replayed: cached.executions.includes(colorPass),
                }).toEqual({ frame, error: null, replayed: false });
                if (kind === "peer renderer") {
                    expect(cached.executions).not.toContain(depthPass);
                    expect(cached.directPasses.has(depthPass)).toBe(true);
                }
                expect(cached.directPasses.has(colorPass)).toBe(true);
            }
        } finally {
            if (kind === "peer renderer") renderers.shift();
            else {
                standard.opaque = opaque;
                delete standard.afterOpaque;
            }
            await device.queue.onSubmittedWorkDone();
            vertices.destroy();
        }
        cached.executions.length = 0;
        expect(await frames(world, device)).toBeNull();
        expect(cached.executions).toContain(colorPass);
        expect(cached.executions).toContain(depthPass);
        expect(cached.executions).toContain("standard-cascadeshadow");
    },
);

test("only hooks that can record into a pass disqualify its bundle", async () => {
    const { bundled, bundledDevice: device, bundledCamera: eid, cached } = subjects();
    const { world } = bundled;
    const renderer = world.resource(RenderPhases)[0];
    const { prepass, drawTransparent } = renderer;
    const color = `standard-color/${eid}`;
    const depth = `standard-prepass/${eid}`;
    const patchedPrepass: NonNullable<typeof prepass> = (...args) => {
        // Restoring the registry cannot change which hook core actually called.
        renderer.prepass = prepass;
        try {
            prepass?.(...args);
        } finally {
            renderer.prepass = patchedPrepass;
        }
    };
    for (const hook of ["prepass", "afterOpaque", "drawTransparent"] as const) {
        cached.executions.length = 0;
        expect(await frames(world, device)).toBeNull();
        expect(cached.executions).toContain(color);
        expect(cached.executions).toContain(depth);
        if (hook === "prepass") renderer.prepass = patchedPrepass;
        if (hook === "afterOpaque") renderer.afterOpaque = () => {};
        if (hook === "drawTransparent")
            renderer.drawTransparent = (...args) => drawTransparent?.(...args);
        try {
            cached.executions.length = 0;
            expect(await frames(world, device)).toBeNull();
            expect({
                hook,
                color: cached.executions.includes(color),
                depth: cached.executions.includes(depth),
            }).toEqual({ hook, color: hook === "prepass", depth: hook !== "prepass" });
        } finally {
            renderer.prepass = prepass;
            renderer.drawTransparent = drawTransparent;
            delete renderer.afterOpaque;
        }
    }
});

afterAll(() => {
    const { owner, lit, spot, bundled } = subjects();
    return disposeGpuApps([owner, lit, spot, bundled]);
});
