import { expect, test } from "bun:test";
import { expectWarning } from "../../../scripts/test-console";
import { RenderingPlugin } from "../../core/rendering";
import { DEFAULT_PLUGINS } from "../../standard";
import { StandardRenderingPlugin } from "../../standard/rendering";
import { creations, fakeDevice } from "../runtime/device.fixture";
import { createApp } from "./index";

const fallbackAdapter = {
    info: {
        vendor: "google",
        architecture: "swiftshader",
        device: "fallback",
        description: "SwiftShader",
        isFallbackAdapter: true,
    },
} as unknown as GPUAdapter;

function withGpu(gpu: GPU | undefined): () => void {
    const previous = Object.getOwnPropertyDescriptor(navigator, "gpu");
    Object.defineProperty(navigator, "gpu", { configurable: true, value: gpu });
    return () => {
        if (previous) Object.defineProperty(navigator, "gpu", previous);
        else Reflect.deleteProperty(navigator, "gpu");
    };
}

test("native hardware policy refuses acquired software at splash before plugin hooks and releases its device", async () => {
    Object.defineProperty(globalThis, "__shallotRequireHardwareGpu", {
        configurable: true,
        value: true,
    });
    let destroyed = 0;
    const device = {
        destroy() {
            destroyed++;
        },
    } as unknown as GPUDevice;
    const adapter = {
        ...fallbackAdapter,
        features: new Set(),
        limits: {},
        requestDevice: async () => device,
    };
    const restore = withGpu({ requestAdapter: async () => adapter } as unknown as GPU);
    const hooks: string[] = [];
    let splashError = "";
    expectWarning(/fallback adapter, not a real device/);
    try {
        const message = await buildFailure({
            defaults: false,
            plugins: [
                {
                    name: "Probe",
                    gpu: {},
                    prepareGpu() {
                        hooks.push("prepare");
                    },
                    initialize() {
                        hooks.push("initialize");
                    },
                    warm() {
                        hooks.push("warm");
                    },
                },
            ],
            loading: {
                show() {
                    hooks.push("splash");
                },
                update() {},
                error(error) {
                    splashError = error instanceof Error ? error.message : String(error);
                },
            },
        });
        expect(message).toContain("Hardware WebGPU is required:");
        expect(message).toContain("fallback");
        expect(splashError).toBe(message);
        expect(hooks).toEqual(["splash"]);
        expect(destroyed).toBe(1);
        const cpu = await createApp({ defaults: false, plugins: [] });
        cpu.dispose();
        expect(destroyed).toBe(1);
    } finally {
        restore();
        Reflect.deleteProperty(globalThis, "__shallotRequireHardwareGpu");
    }
});

function fakeAdapter(
    features: readonly GPUFeatureName[],
    onRequest: (descriptor: GPUDeviceDescriptor) => void,
    limits: Partial<GPUSupportedLimits> = {},
): GPUAdapter {
    return {
        features: new Set(features),
        limits: { maxStorageBuffersPerShaderStage: 16, ...limits },
        requestDevice: async (descriptor: GPUDeviceDescriptor) => {
            onRequest(descriptor);
            throw new Error("stop after capability request");
        },
    } as unknown as GPUAdapter;
}

async function buildFailure(config: Parameters<typeof createApp>[0]): Promise<string> {
    try {
        const app = await createApp(config);
        app.dispose();
        return "build unexpectedly succeeded";
    } catch (error) {
        return error instanceof Error ? error.message : String(error);
    }
}

test("rendering prefers three compression features, requires none, and keeps the device-default storage floor", () => {
    expect(RenderingPlugin.gpu).toEqual({
        preferredFeatures: [
            "texture-compression-bc",
            "texture-compression-etc2",
            "texture-compression-astc",
        ],
    });
    expect(StandardRenderingPlugin.gpu).toEqual({ features: ["indirect-first-instance"] });
});

test("acquisition requests only enabled plugin requirements before warm-up", async () => {
    const requests: GPUDeviceDescriptor[] = [];
    const adapter = fakeAdapter(["indirect-first-instance"], (descriptor) =>
        requests.push(descriptor),
    );
    const restore = withGpu({ requestAdapter: async () => adapter } as unknown as GPU);
    let warmed = false;
    try {
        await buildFailure({
            defaults: false,
            plugins: [
                ...DEFAULT_PLUGINS,
                {
                    name: "WarmProbe",
                    warm() {
                        warmed = true;
                    },
                },
            ],
        });
        expect(requests).toHaveLength(1);
        expect([...requests[0].requiredFeatures!].sort()).toEqual(["indirect-first-instance"]);
        expect(requests[0].requiredLimits).toEqual({});
        expect(warmed).toBe(false);
    } finally {
        restore();
    }
});

test("standard rendering names the missing indirect feature before device creation", async () => {
    let requestedDevice = false;
    const adapter = fakeAdapter([], () => (requestedDevice = true));
    const restore = withGpu({ requestAdapter: async () => adapter } as unknown as GPU);
    try {
        const message = await buildFailure({ defaults: false, plugins: [StandardRenderingPlugin] });
        expect(message).toContain('Plugin "StandardRendering"');
        expect(message).toContain('feature "indirect-first-instance"');
        expect(requestedDevice).toBe(false);
    } finally {
        restore();
    }
});

test("plugins that need no GPU ask for no adapter, and their World says which declaration is missing", async () => {
    const restore = withGpu({
        requestAdapter() {
            throw new Error("asked");
        },
    } as unknown as GPU);
    try {
        const app = await createApp({ defaults: false, plugins: [{ name: "Cpu" }] });
        expect(() => app.world.gpu).toThrow("no enabled plugin declares a GPU requirement");
        app.dispose();
    } finally {
        restore();
    }
});

for (const real of [true, false])
    test(`a ${real ? "real" : "fallback"} adapter's context reaches plugins before they initialize, and the screen ${real ? "says nothing" : "shows a notice"}`, async () => {
        const { device } = fakeDevice({ ...creations().calls, queue: {} });
        const adapter = {
            info: real ? { vendor: "apple" } : fallbackAdapter.info,
            features: new Set(),
            limits: {},
            requestDevice: async () => device,
        };
        const restore = withGpu({ requestAdapter: async () => adapter } as unknown as GPU);
        const events: unknown[] = [];
        if (!real) expectWarning(/fallback adapter, not a real device/);
        try {
            const app = await createApp({
                defaults: false,
                plugins: [
                    {
                        name: "Probe",
                        gpu: {},
                        prepareGpu: (_world, gpu) => void events.push(gpu),
                        initialize: (world) => void events.push("initialize", world.gpu),
                    },
                ],
                loading: {
                    show() {},
                    update() {},
                    notice: (verdict) => void events.push(verdict),
                },
            });
            const { gpu } = app.world;
            expect(events).toEqual([gpu, ...(real ? [] : [gpu.adapter]), "initialize", gpu]);
            app.dispose();
        } finally {
            restore();
        }
    });
