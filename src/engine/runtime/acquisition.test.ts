import { afterEach, expect, spyOn, test } from "bun:test";
import tgpu from "typegpu";
import { expectWarning } from "../../../scripts/test-console";
import { type AdapterInfoFacts, classifyAdapter } from "./adapter";
import { creations, fakeDevice } from "./device.fixture";
import {
    checkStorageBinding,
    checkTextureLimits,
    checkTgsl,
    GpuDiagnosticError,
    type NamedGpuRequirements,
    requestGPU,
    UnsupportedError,
    validateGpu,
} from "./gpu";

const restores: (() => void)[] = [];
afterEach(() => {
    for (const restore of restores.splice(0)) restore();
});
function replace(owner: object, name: string, value: unknown): void {
    const previous = Object.getOwnPropertyDescriptor(owner, name);
    Object.defineProperty(owner, name, { configurable: true, value });
    restores.push(() => {
        if (previous) Object.defineProperty(owner, name, previous);
        else Reflect.deleteProperty(owner, name);
    });
}
const HARDWARE = { vendor: "apple", architecture: "metal-3" };
const SOFTWARE = { vendor: "google", architecture: "swiftshader" };

/** A host whose adapter grants a fake device, and the descriptors it was asked with. */
function host(adapter: object = {}) {
    const fake = fakeDevice({ ...creations().calls, queue: {}, destroy: () => void destroyed++ });
    let destroyed = 0;
    const asked: GPUDeviceDescriptor[] = [];
    const granted = {
        info: HARDWARE,
        features: new Set(),
        limits: {},
        async requestDevice(descriptor: GPUDeviceDescriptor) {
            asked.push(descriptor);
            return fake.device;
        },
        ...adapter,
    } as unknown as GPUAdapter;
    replace(navigator, "gpu", { requestAdapter: async () => granted });
    return { ...fake, asked, adapter: granted, destroyed: () => destroyed };
}
const refused = async (work: Promise<unknown>): Promise<UnsupportedError> => {
    const error = await work.then(
        () => undefined,
        (error: unknown) => error,
    );
    expect(error).toBeInstanceOf(UnsupportedError);
    return error as UnsupportedError;
};

/** Where acquisition stops, in each host the message tells apart. */
const HOSTS: [string, object, string, string][] = [
    [
        "Bun",
        { bun: "1", node: "24" },
        " Install the optional webgpu peer dependency to enable GPU builds.",
        "Use a supported Dawn backend; on Linux without a GPU, install a software Vulkan driver such as mesa-vulkan-drivers.",
    ],
    [
        "Node.js",
        { node: "24" },
        "",
        "Use a supported Dawn backend; on Linux without a GPU, install a software Vulkan driver such as mesa-vulkan-drivers.",
    ],
    [
        "Browser",
        {},
        "",
        "In a browser, enable hardware acceleration or use a browser with WebGPU support.",
    ],
];
for (const [runtime, versions, peer, remedy] of HOSTS)
    test(`${runtime} names each stage of acquisition that fails, and its remedy`, async () => {
        replace(process, "versions", versions);
        const cause = new Error("driver");
        const fails = async () => {
            throw cause;
        };
        for (const [gpu, message, kept] of [
            [undefined, `WebGPU unavailable: navigator.gpu is missing in ${runtime}.${peer}`],
            [
                { requestAdapter: async () => null },
                `No WebGPU adapter is available in ${runtime}. ${remedy}`,
            ],
            [
                { requestAdapter: fails },
                `WebGPU adapter request failed in ${runtime}: driver`,
                cause,
            ],
            [
                { requestAdapter: async () => ({ ...host().adapter, requestDevice: fails }) },
                `WebGPU device creation failed in ${runtime}: driver`,
                cause,
            ],
        ] as const) {
            replace(navigator, "gpu", gpu);
            const error = await refused(requestGPU());
            expect([error.message, error.cause, error.missing]).toEqual([message, kept, []]);
        }
    });

const plugin = (requirements: object, name = "Owner") =>
    ({ plugin: name, ...requirements }) as NamedGpuRequirements;
const OFFERED = {
    features: new Set(["timestamp-query", "float32-filterable"]),
    limits: { maxBufferSize: 100, minUniformBufferOffsetAlignment: 64 },
};
const REFUSALS: [string, object, string, string[]?][] = [
    [
        "a feature",
        { features: ["timestamp-query", "shader-f16"] },
        'requires unsupported WebGPU feature "shader-f16"',
        ["shader-f16"],
    ],
    [
        "a limit",
        { limits: { maxBufferSize: 101 } },
        "requires WebGPU limit maxBufferSize 101, but the device provides 100",
    ],
    [
        "an alignment",
        { limits: { minUniformBufferOffsetAlignment: 32 } },
        "requires WebGPU limit minUniformBufferOffsetAlignment no greater than 32, but the device provides 64",
    ],
    [
        "a limit the device does not report",
        { limits: { maxStorageBuffersInVertexStage: 1 } },
        "requires WebGPU limit maxStorageBuffersInVertexStage 1, but the device provides undefined",
    ],
];
for (const [name, needs, message, missing = []] of REFUSALS)
    test(`${name} beyond what an adapter or a supplied device offers is refused by its plugin, before any device is asked for`, async () => {
        const { asked, adapter } = host(OFFERED);
        const needed = [plugin({}, "Other"), plugin(needs)];
        for (const supplied of [undefined, adapter as unknown as GPUDevice]) {
            const error = await refused(requestGPU(supplied, needed));
            expect([error.message, error.missing]).toEqual([`Plugin "Owner" ${message}`, missing]);
        }
        expect(asked).toEqual([]);
    });

test("one device is asked for with every plugin's needs: each feature once, a preferred one if offered, the tighter of two limits", async () => {
    const { asked } = host({
        ...OFFERED,
        limits: {
            ...OFFERED.limits,
            // An older host governs these by one limit, and reports each as zero.
            maxStorageBuffersInVertexStage: 0,
            maxStorageBuffersInFragmentStage: 0,
            maxStorageTexturesInVertexStage: 0,
            maxStorageTexturesInFragmentStage: 0,
        },
    });
    await requestGPU(undefined, [
        plugin({
            features: ["timestamp-query"],
            limits: { maxBufferSize: 100, minUniformBufferOffsetAlignment: 256 },
        }),
        plugin({
            features: ["timestamp-query"],
            preferredFeatures: ["timestamp-query", "float32-filterable", "shader-f16"],
            limits: { maxBufferSize: 50, minUniformBufferOffsetAlignment: 128 },
        }),
    ]);
    expect(asked).toEqual([
        {
            requiredFeatures: ["timestamp-query", "float32-filterable"],
            requiredLimits: {
                maxBufferSize: 100,
                minUniformBufferOffsetAlignment: 128,
                maxStorageBuffersInVertexStage: 0,
                maxStorageBuffersInFragmentStage: 0,
                maxStorageTexturesInVertexStage: 0,
                maxStorageTexturesInFragmentStage: 0,
            },
        },
    ]);
});

test("without needs the device is asked for plain", async () => {
    const { asked } = host(OFFERED);
    await requestGPU();
    expect(asked).toEqual([{ requiredFeatures: [], requiredLimits: {} }]);
});

for (const supplied of [false, true])
    for (const info of [HARDWARE, SOFTWARE])
        for (const required of [undefined, false, true])
            test(`a ${supplied ? "supplied" : "requested"} ${info.vendor} device ${required ? "where hardware is required" : `where the policy is ${required}`}`, async () => {
                const { device, adapter, destroyed } = host({ info });
                replace(globalThis, "__shallotRequireHardwareGpu", required);
                if (info === SOFTWARE)
                    expectWarning(/fallback adapter, not a real device: google swiftshader/);
                const request = requestGPU(
                    supplied ? device : undefined,
                    [],
                    supplied ? adapter : undefined,
                );
                if (info === HARDWARE || !required) {
                    const gpu = await request;
                    expect(gpu.adapter.class).toBe(info === HARDWARE ? "real" : "fallback");
                    expect(gpu.device).toBe(device);
                    expect(destroyed()).toBe(0);
                    return;
                }
                await expect(request).rejects.toThrow(
                    "Hardware WebGPU is required: WebGPU reports a fallback adapter, not a real device: google swiftshader. Startup stopped before plugin initialization.",
                );
                // Only a device this call asked for is its own to release.
                expect(destroyed()).toBe(supplied ? 0 : 1);
            });

const ADAPTERS: [AdapterInfoFacts | undefined, string, string][] = [
    [HARDWARE, "real", "apple metal-3"],
    [{ vendor: " nvidia ", architecture: "", device: "4090" }, "real", "nvidia 4090"],
    [{ vendor: "intel", isFallbackAdapter: true }, "fallback", "intel"],
    [{ isFallbackAdapter: true }, "fallback", "unidentified"],
    [{ vendor: "", description: "  " }, "unidentified", "unidentified"],
    [undefined, "unidentified", "unidentified"],
    ...[
        ...["SwiftShader Device", "llvmpipe (LLVM 20)", "lavapipe", "softpipe"],
        ...["Microsoft Basic Render Driver", "Software Adapter", "Software Rasterizer"],
        "Microsoft Basic Display",
    ].map((description): [AdapterInfoFacts, string, string] => [
        { description },
        "fallback",
        description,
    ]),
];
test("an adapter is real only when it names itself and no software renderer", () => {
    for (const [info, kind, identity] of ADAPTERS) {
        const verdict = classifyAdapter({ present: true, info });
        expect([verdict.class, verdict.identity]).toEqual([kind, identity] as never);
        expect(verdict.reason === undefined).toBe(kind === "real");
    }
    expect(classifyAdapter({ present: false, info: HARDWARE })).toEqual({
        class: "absent",
        identity: "none",
        reason: "no WebGPU adapter is available",
    });
});

test("a validated operation gives its value, or one error that names it and keeps its cause, and closes its scope", async () => {
    class GPUValidationError {
        message = "bad layout";
    }
    const invalid = new GPUValidationError();
    const thrown = new TypeError("thrown");
    const inner = new GpuDiagnosticError("inner", thrown);
    const { device, raise, openScopes } = fakeDevice();
    const dropped = new Error("dropped");
    const lost = fakeDevice({ popErrorScope: () => Promise.reject(dropped) }).device;
    const run = (operation: () => unknown, on = device) =>
        validateGpu(on, "outer", operation).catch((error: unknown) => error);
    expect(await run(async () => 7)).toBe(7);
    for (const [operation, cause, message, on] of [
        [() => raise(invalid), invalid, "GPUValidationError: bad layout"],
        [() => Promise.reject(thrown), thrown, "TypeError: thrown"],
        [() => Promise.reject("text"), "text", "Error: text"],
        [() => Promise.reject({}), {}, "Object: [object Object]"],
        [() => {}, dropped, "Error: dropped", lost],
        [() => Promise.reject(thrown), thrown, "TypeError: thrown", lost],
        [
            () => {
                raise(invalid);
                throw thrown;
            },
            thrown,
            "TypeError: thrown",
        ],
    ] as [() => unknown, unknown, string, GPUDevice?][]) {
        const error = (await run(operation, on)) as GpuDiagnosticError;
        expect(error).toBeInstanceOf(GpuDiagnosticError);
        expect([error.message, error.label, error.cause]).toEqual([
            `GPU "outer" ${message}`,
            "outer",
            cause,
        ]);
    }
    expect(await run(() => Promise.reject(inner))).toBe(inner);
    expect(openScopes()).toBe(0);
});

test("a buffer or texture beyond the device is refused by name, size, limit and remedy", () => {
    const Mb = 2 ** 20;
    const limits = { maxTextureDimension2D: 8, maxTextureArrayLayers: 4 };
    const texture = (width: number, height: number, layers?: number) => () =>
        checkTextureLimits("atlas", { width, height, layers }, limits, "Shrink it.");
    const buffer = (bytes: number) => () => checkStorageBinding("rows", bytes, 2 * Mb, "Split it.");
    for (const accepted of [texture(8, 8), texture(8, 8, 4), buffer(2 * Mb), buffer(0)])
        expect(accepted).not.toThrow();
    for (const [check, message] of [
        [
            buffer(3 * Mb),
            "rows needs 3 MB, but the device's maxStorageBufferBindingSize is 2 MB. Split it.",
        ],
        [buffer(Number.NaN), "rows received a non-finite byte count (NaN)"],
        [
            texture(9, 1),
            "atlas needs a 9×1 texture, but the device's maxTextureDimension2D is 8. Shrink it.",
        ],
        [
            texture(1, 9),
            "atlas needs a 1×9 texture, but the device's maxTextureDimension2D is 8. Shrink it.",
        ],
        [
            texture(1, 1, 5),
            "atlas needs 5 array layers, but the device's maxTextureArrayLayers is 4. Shrink it.",
        ],
        [texture(Infinity, 1), "atlas received a non-finite extent (Infinity×1)"],
        [texture(1, Number.NaN), "atlas received a non-finite extent (1×NaN)"],
        [texture(1, 1, Infinity), "atlas received a non-finite layer count (Infinity)"],
    ] as const) {
        let error: unknown;
        try {
            check();
        } catch (thrown) {
            error = thrown;
        }
        expect(error).toBeInstanceOf(UnsupportedError);
        expect((error as Error).message).toBe(message);
    }
});

test("a second copy of TypeGPU, seen by its stamp, is refused before the adapter is asked for", async () => {
    checkTgsl();
    const globals = globalThis as unknown as Record<string, unknown>;
    const writes = globals.__SHALLOT_TYPEGPU_WRITES__;
    const version = globals.__TYPEGPU_VERSION__;
    let asked = false;
    replace(navigator, "gpu", {
        requestAdapter() {
            asked = true;
        },
    });
    try {
        globals.__TYPEGPU_VERSION__ = version;
        await expect(requestGPU()).rejects.toThrow(
            `Two copies of typegpu are loaded (first stamped ${version}; the key has been written to 2 times since).`,
        );
        expect(asked).toBe(false);
    } finally {
        globals.__SHALLOT_TYPEGPU_WRITES__ = writes;
    }
});

test("a bundle whose shaders do not resolve says which transform it lacks, and keeps the cause", () => {
    const cause = new Error("no metadata");
    const resolve = spyOn(tgpu, "resolve").mockImplementation(() => {
        throw cause;
    });
    try {
        expect(checkTgsl).toThrow(
            expect.objectContaining({
                message: expect.stringContaining("built without the typegpu transform"),
                cause,
            }),
        );
    } finally {
        resolve.mockRestore();
    }
});
