import { expect, spyOn, test } from "bun:test";
import { expectWarning } from "../../../scripts/test-console";
import { World } from "../ecs";
import { creations, fakeDevice } from "./device.fixture";
import { precompileAll, rawDevice, requestGPU, retire, withPipelineOwner } from "./gpu";

/** A World's own device over a fake one, as a build makes it. */
async function tracked(limit = 8) {
    const { created, calls } = creations();
    const primes: unknown[] = [];
    const fake = fakeDevice({
        ...calls,
        limits: { maxStorageBuffersPerShaderStage: limit },
        queue: {
            submit: () => "submitted",
            onSubmittedWorkDone: () => fences.at(-1)!.promise,
        },
        createRenderBundleEncoder: (descriptor: object) => ({
            setPipeline: ({ label }: GPURenderPipeline) => primes.push({ label, ...descriptor }),
            finish() {},
        }),
    });
    const fences: PromiseWithResolvers<void>[] = [];
    const world = new World();
    expectWarning(/adapter with no identity/);
    let system: string | undefined;
    const gpu = await requestGPU(fake.device, [], undefined, {
        own: world.own.bind(world),
        resource: world.resource.bind(world),
        get currentSystem() {
            return system;
        },
    });
    world.attachGpu(gpu);
    return {
        ...fake,
        native: fake.device,
        gpu,
        world,
        created,
        primes,
        fences,
        during<T>(name: string, run: () => T): T {
            system = name;
            try {
                return run();
            } finally {
                system = undefined;
            }
        },
    };
}

const CODE = "@compute @workgroup_size(1) fn main() {}";

test("a World owns each buffer and texture made through its device, by its label, and no other", async () => {
    const { world, gpu, created, native } = await tracked();
    const made = [
        gpu.device.createBuffer({ label: "buffer", size: 4, usage: 1 }),
        gpu.device.createTexture({ label: "texture", size: [1], format: "r8unorm", usage: 1 }),
    ];
    expect(made.map((resource) => world.owns(resource))).toEqual([true, true]);
    expect(made.map(({ label }) => label)).toEqual(["buffer", "texture"]);
    const foreign = native.createBuffer({ size: 4, usage: 1 });
    expect(world.owns(foreign)).toBe(false);
    made[0]!.destroy();
    expect(world.owns(made[0]!)).toBe(false);
    world.dispose();
    expect(created.map(({ destroyed }) => destroyed)).toEqual([true, true, false]);
});

test("a World's device keeps one wrapper per method, takes overrides for itself and passes its error handler on", async () => {
    const { gpu, native } = await tracked();
    const { device } = gpu;
    expect(rawDevice(device)).toBe(native);
    expect(rawDevice(native)).toBe(native);
    expect(device.createSampler).toBe(device.createSampler);
    expect(device.queue.submit).toBe(device.queue.submit);
    expect(device.queue.submit([]) as unknown).toBe("submitted");
    device.queue.submit = () => "mine" as never;
    expect(device.queue.submit([]) as unknown).toBe("mine");
    expect(native.queue.submit([]) as unknown).toBe("submitted");
    const create = () => ({}) as GPUSampler;
    device.createSampler = create;
    expect(device.createSampler).toBe(create);
    expect(native.createSampler).not.toBe(create);
    const handler = () => {};
    device.onuncapturederror = handler;
    expect([device.onuncapturederror, native.onuncapturederror]).toEqual([handler, handler]);
});

test("fences count what was issued, what is pending and what completed, and a rejected one only stops pending", async () => {
    const { gpu, fences } = await tracked();
    const issue = () => {
        fences.push(Promise.withResolvers<void>());
        return gpu.sync();
    };
    const counts = () => [gpu.fences.issued, gpu.fences.completed, gpu.pending()];
    const [first, second] = [issue(), issue()];
    expect(counts()).toEqual([2, 0, 2]);
    fences[0]!.resolve();
    await first;
    expect(counts()).toEqual([2, 1, 1]);
    fences[1]!.reject(new Error("lost"));
    await expect(second).rejects.toThrow("lost");
    expect(counts()).toEqual([2, 1, 0]);
});

const storage = (count: number, visibility = 4) =>
    Array.from({ length: count }, (_, binding) => ({
        binding,
        visibility,
        buffer: { type: binding % 2 ? "storage" : "read-only-storage" },
    })) as GPUBindGroupLayoutEntry[];
const others = [
    { binding: 90, visibility: 7, buffer: { type: "uniform" } },
    { binding: 91, visibility: 7, buffer: {} },
    { binding: 92, visibility: 7, sampler: {} },
] as GPUBindGroupLayoutEntry[];

/** The groups a pipeline binds, and the stage that exceeds a limit of 2, if one does. */
const LAYOUTS: [string, (GPUBindGroupLayoutEntry[] | null)[], string?][] = [
    ["no groups", []],
    ["storage at the limit beside other kinds", [[...storage(2), ...others]]],
    ["a hole between groups at the limit", [storage(1), null, storage(1)]],
    ["storage over the limit in one group", [storage(3)], "3 compute"],
    ["storage over the limit across groups", [storage(2), storage(1)], "3 compute"],
    ["storage that two stages each see", [storage(2, 3), storage(1, 2)], "3 fragment"],
    ["storage that only the vertex stage has too much of", [storage(3, 1)], "3 vertex"],
];
for (const [name, groups, over] of LAYOUTS)
    test(`${name} ${over ? "is refused by stage, owner and pipeline" : "is accepted"} before the pipeline is made`, async () => {
        const { gpu, created } = await tracked(2);
        const { device } = gpu;
        const module = device.createShaderModule({ code: CODE });
        const layout = device.createPipelineLayout({
            bindGroupLayouts: groups.map(
                (entries) => entries && device.createBindGroupLayout({ entries }),
            ) as GPUBindGroupLayout[],
        });
        const compute = { label: "pass", layout, compute: { module } };
        const render = { label: "pass", layout, vertex: { module } };
        for (const [call, make] of Object.entries({
            createComputePipeline: () => device.createComputePipeline(compute),
            createComputePipelineAsync: () => device.createComputePipelineAsync(compute),
            createRenderPipeline: () => device.createRenderPipeline(render),
            createRenderPipelineAsync: () => device.createRenderPipelineAsync(render),
        })) {
            const before = created.length;
            if (over)
                expect(() => withPipelineOwner<unknown>(device, "Owner", make)).toThrow(
                    `Plugin "Owner" pipeline "pass" uses ${over} storage-buffer bindings; maxStorageBuffersPerShaderStage is 2`,
                );
            else await make();
            expect(created.slice(before).map((made) => made.call)).toEqual(over ? [] : [call]);
        }
    });

const HEAD = `
    @group(0) @binding(0) var<storage, read_write> a: array<u32>;
    @binding(1) @group(0) var<storage> b: array<u32>;
    @group(1) @binding(0)
    var < storage , read > c : array<u32>;
    @group(1) @binding(1) var<uniform> u: u32;
`;
/** What an automatic layout binds: the storage its entry point reaches. \`undefined\` cannot be told. */
const AUTOMATIC: [string, string, number | undefined, string?][] = [
    [
        "one line, with its entry point left out",
        `${HEAD} ${CODE.replace("{}", "{ a[0] = u; }")}`,
        1,
    ],
    [
        "attributes on lines of their own",
        `${HEAD}\n@compute\n@workgroup_size(1)\nfn main() { a[0] = b[0] + c[0]; }`,
        3,
    ],
    [
        "storage reached through calls, each counted once",
        `${HEAD} fn g() {b[0];} fn f() {if (true) { a[0] = b[0]; } g();} @compute @workgroup_size(1) fn main() {f(); g();}`,
        2,
    ],
    [
        "a body that opens with its storage",
        `${HEAD} fn f() {b[0];} @compute @workgroup_size(1) fn main() {f();}`,
        1,
    ],
    [
        "a function that calls itself",
        `${HEAD} fn f() { f(); b[0]; } @compute @workgroup_size(1) fn main() { f(); }`,
        1,
    ],
    [
        "another entry point's storage",
        `${HEAD} @compute @workgroup_size(1) fn other() { a[0] = 1; } @compute @workgroup_size(1) fn main() { b[0]; }`,
        1,
        "main",
    ],
    [
        "comments that name storage, calls and braces",
        `${HEAD} // @compute fn no() {}\n/* fn f() { */ @compute @workgroup_size(1) fn main() { /* a[0] } */ b[0]; // c[0]\n }`,
        1,
    ],
    ["an entry point the shader lacks", `${HEAD} ${CODE}`, undefined, "absent"],
    ["a shader with no such stage", `${HEAD} fn main() {}`, undefined],
];
for (const [name, code, count, entryPoint] of AUTOMATIC)
    test(`an automatic layout counts the storage of ${name}`, async () => {
        const { device } = (await tracked(count === undefined ? 8 : count - 1)).gpu;
        const module = device.createShaderModule({ code });
        expect(() =>
            device.createComputePipeline({
                label: "auto",
                layout: "auto",
                compute: { module, entryPoint },
            }),
        ).toThrow(
            count === undefined
                ? 'Plugin "unattributed" pipeline "auto" cannot be checked against maxStorageBuffersPerShaderStage because its layout is auto-generated or was not created through this World'
                : `Plugin "unattributed" pipeline "auto" uses ${count} compute storage-buffer bindings; maxStorageBuffersPerShaderStage is ${count - 1}`,
        );
    });

test("an automatic render layout counts each stage of its own module", async () => {
    const code = `${HEAD} @vertex fn vs() { a[0] = b[0]; } @fragment fn fs() { b[0]; }`;
    for (const [limit, over] of [
        [1, "2 vertex"],
        [0, "2 vertex"],
        [2, undefined],
    ] as const) {
        const { device } = (await tracked(limit)).gpu;
        const module = device.createShaderModule({ code });
        const make = () =>
            device.createRenderPipeline({
                layout: "auto",
                vertex: { module },
                fragment: { module, targets: [] },
            });
        if (over) expect(make).toThrow(`pipeline "<unnamed>" uses ${over} storage-buffer bindings`);
        else expect(make).not.toThrow();
    }
});

test("a layout or shader made outside the World cannot be checked, so its pipeline is refused", async () => {
    const { gpu, native } = await tracked();
    const { device } = gpu;
    const own = device.createShaderModule({ code: CODE });
    const foreignGroup = native.createBindGroupLayout({ entries: [] });
    for (const [layout, module] of [
        [native.createPipelineLayout({ bindGroupLayouts: [] }), own],
        [device.createPipelineLayout({ bindGroupLayouts: [foreignGroup] }), own],
        ["auto", native.createShaderModule({ code: CODE })],
    ] as const)
        expect(() => device.createComputePipeline({ layout, compute: { module } })).toThrow(
            "was not created through this World",
        );
});

test("before the drain a render pipeline is bound once in a bundle of the formats it was made with; after it none is", async () => {
    const { gpu, world, primes, created } = await tracked();
    const { device } = gpu;
    const module = device.createShaderModule({ code: CODE });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [] });
    const formats = ["rgba8unorm", null, "bgra8unorm"] as const;
    const describe = (label: string, whole = true) =>
        ({
            label,
            layout,
            vertex: { module },
            ...(whole && {
                fragment: {
                    module,
                    // A page may hand its targets over as an iterable that can be read once.
                    targets: (function* () {
                        for (const format of formats) yield format && { format };
                    })(),
                },
                multisample: { count: 4 },
            }),
            depthStencil: { format: "depth24plus" },
        }) as unknown as GPURenderPipelineDescriptor;
    const prime = (label: string, whole = true) => ({
        label,
        colorFormats: whole ? [...formats] : [],
        depthStencilFormat: "depth24plus",
        sampleCount: whole ? 4 : 1,
    });
    device.createRenderPipeline(describe("sync"));
    device.createRenderPipeline(describe("depth", false));
    const changed = describe("async");
    const pending = device.createRenderPipelineAsync(changed);
    changed.depthStencil!.format = "depth32float";
    changed.multisample!.count = 1;
    await pending;
    expect(primes).toEqual([prime("sync"), prime("depth", false), prime("async")]);
    const targets = () =>
        created
            .filter(({ call }) => call.startsWith("createRenderPipeline"))
            .map(({ descriptor }) => [
                ...((descriptor as GPURenderPipelineDescriptor).fragment?.targets ?? []),
            ]);
    const whole = formats.map((format) => format && { format });
    expect(targets()).toEqual([whole, [], whole]);

    const crossing = device.createRenderPipelineAsync(describe("crossing"));
    await precompileAll(world);
    await crossing;
    expectWarning(/Pipeline "late" owned by "unattributed" created after the precompile drain/);
    device.createRenderPipeline(describe("late"));
    await device.createRenderPipelineAsync(describe("late async"));
    expect(primes).toHaveLength(3);
    expect(targets().slice(4)).toEqual([whole, whole]);
});

test("a pipeline made synchronously after the drain warns once, by its system or else its shader's owner", async () => {
    const { gpu, world, during } = await tracked();
    const { device } = gpu;
    const layout = device.createPipelineLayout({ bindGroupLayouts: [] });
    const shader = (owner?: string) =>
        withPipelineOwner(device, owner, () => device.createShaderModule({ code: CODE }));
    const owned = shader("ShaderOwner");
    const warn = spyOn(console, "warn").mockImplementation(() => {});
    const warnings = () => warn.mock.calls.splice(0).map(([message]) => message);
    const text = (name: string, owner: string) =>
        `[shallot] Pipeline "${name}" owned by "${owner}" created after the precompile drain. Create it in initialize or warm and register it with precompile.`;
    const make = (label: string, module: GPUShaderModule) =>
        device.createComputePipeline({ label, layout, compute: { module } });
    try {
        make("early", owned);
        expect(warnings()).toEqual([]);
        await precompileAll(world);
        during("Game/late", () => make("system", owned));
        withPipelineOwner(device, "Another", () => make("shader", owned));
        make("", shader());
        device.createRenderPipeline({ label: "render", layout, vertex: { module: owned } });
        expect(warnings()).toEqual([
            text("system", "Game/late"),
            text("shader", "ShaderOwner"),
            text("<unnamed>", "unattributed"),
            text("render", "ShaderOwner"),
        ]);
        await device.createComputePipelineAsync({ layout, compute: { module: owned } });
        expect(warnings()).toEqual([]);
    } finally {
        warn.mockRestore();
    }
});

test("a device's limits and features are read once, since a native getter builds a new wrapper on each read", async () => {
    let reads = 0;
    const { calls } = creations();
    const { device } = fakeDevice({ ...calls, queue: {} });
    for (const name of ["limits", "features"])
        Object.defineProperty(device, name, {
            get() {
                reads++;
                return new Set();
            },
        });
    expectWarning(/adapter with no identity/);
    const gpu = await requestGPU(device, [], undefined, { own() {} });
    const before = reads;
    const { limits, features } = gpu.device;
    expect([gpu.device.limits === limits, gpu.device.features === features]).toEqual([true, true]);
    expect(reads).toBe(before);
});

test("a replaced resource is destroyed only once the work that may read it has completed", async () => {
    const done = Promise.withResolvers<void>();
    const { device } = fakeDevice({ queue: { onSubmittedWorkDone: () => done.promise } });
    let destroyed = 0;
    retire(device, { destroy: () => void destroyed++ });
    await Promise.resolve();
    expect(destroyed).toBe(0);
    done.resolve();
    await done.promise;
    await Promise.resolve();
    expect(destroyed).toBe(1);
});
