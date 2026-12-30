// One case of dawn.oracle.ts in its own process, since Dawn's mode belongs to the process:
//
//     bun dawn.fixture.ts <addon> <reference | inline | render> <case>
//
// It prints what it observed as JSON after "observed " and then ends on its own, with its device
// alive.
//
// It runs under Bun and, for ThreadSanitizer, under Node.
import { createHash } from "node:crypto";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { setFlagsFromString } from "node:v8";
import { runInNewContext } from "node:vm";
import { parentPort, Worker } from "node:worker_threads";

interface Addon {
    create(flags: string[]): GPU;
    globals: Record<string, unknown>;
    /** Absent from the reference build. */
    testing: {
        loseDevice(device: GPUDevice, message: string): void;
        isNativeDeviceLost(device: GPUDevice): boolean;
    };
}

const [path, mode, name] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const addon: Addon = require(path);
Object.assign(globalThis, addon.globals);
const flags = mode === "reference" ? [] : [`thread=${mode}`];

function report(observed: unknown): void {
    if (parentPort) parentPort.postMessage(observed);
    else console.log(`observed ${JSON.stringify(observed)}`);
}

/** What a finished case leaves reachable, so only the `collect` case tests collection. */
const kept: unknown[] = [];

async function open(): Promise<GPUDevice> {
    const gpu = addon.create(flags);
    const adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error("no adapter");
    const device = await adapter.requestDevice();
    kept.push(gpu, adapter, device);
    // Outlasts the polling that opening started, which would flush for the case.
    await turn(20);
    return device;
}

function gc(): void {
    if (process.versions.bun) {
        Bun.gc(true);
    } else {
        setFlagsFromString("--expose-gc");
        runInNewContext("gc")();
    }
}

/** One pass through the event loop without anything outstanding on the device. */
const turn = (ms = 0) => new Promise<void>((resolve) => setTimeout(resolve, ms));

async function until(condition: () => boolean): Promise<void> {
    while (!condition()) await turn(1);
}

const sha = (bytes: ArrayBuffer | Uint8Array) =>
    createHash("sha256").update(new Uint8Array(bytes)).digest("hex");

/** Words that differ everywhere, so a lost, repeated or shifted range changes the hash. */
function pattern(size: number): Uint32Array<ArrayBuffer> {
    const words = new Uint32Array(size / 4);
    for (let i = 0; i < words.length; i++) words[i] = Math.imul(i + 1, 0x9e3779b1);
    return words;
}

async function read(device: GPUDevice, source: GPUBuffer): Promise<ArrayBuffer> {
    const { size } = source;
    const target = device.createBuffer({
        size,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, target, 0, size);
    device.queue.submit([encoder.finish()]);
    await target.mapAsync(GPUMapMode.READ);
    const bytes = target.getMappedRange().slice(0);
    target.destroy();
    return bytes;
}

async function readTexture(device: GPUDevice, texture: GPUTexture): Promise<ArrayBuffer> {
    const { width, height } = texture;
    const buffer = device.createBuffer({
        size: width * height * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: width * 4 }, [width, height]);
    device.queue.submit([encoder.finish()]);
    return read(device, buffer);
}

const SHADER = /* wgsl */ `
@group(0) @binding(0) var<uniform> tint: vec4f;
struct Vertex { @builtin(position) position: vec4f, @location(0) color: vec3f }
@vertex fn vertex(@builtin(vertex_index) i: u32) -> Vertex {
    let corner = array(vec2f(-0.9, -0.8), vec2f(0.8, -0.6), vec2f(0.1, 0.9))[i];
    return Vertex(vec4f(corner, 0, 1), array(vec3f(1, 0, 0), vec3f(0, 1, 0), vec3f(0, 0, 1))[i]);
}
@fragment fn fragment(in: Vertex) -> @location(0) vec4f { return vec4f(in.color, 1) * tint; }
`;

const compute = (device: GPUDevice, size: number, body = ""): GPUComputePipelineDescriptor => ({
    layout: "auto",
    compute: {
        module: device.createShaderModule({
            code: `@compute @workgroup_size(${size}) fn main() { ${body} }`,
        }),
    },
});

/** A pipeline that takes milliseconds to compile, unlike any earlier run's so no cache answers. */
const salt = Math.floor(Math.random() * 1e9);
const slow = (device: GPUDevice, i: number): GPUComputePipelineDescriptor => ({
    layout: "auto",
    compute: {
        module: device.createShaderModule({
            code: `@group(0) @binding(0) var<storage, read_write> out: array<f32>;
                @compute @workgroup_size(1)
                fn main(@builtin(global_invocation_id) id: vec3u) {
                    var x = f32(id.x) + ${salt + i}.0;
                    for (var i = 0u; i < ${i + 3}u; i++) { x = sin(x) * ${i + 1}.5 + cos(x * f32(i)); }
                    out[id.x] = x;
                }`,
        }),
    },
});

/** Pays what only the first compile and copy of a process cost, such as opening Metal's cache. */
async function warm(device: GPUDevice, ...buffers: GPUBuffer[]): Promise<void> {
    await device.createComputePipelineAsync(slow(device, 1000));
    const encoder = device.createCommandEncoder();
    for (const buffer of buffers) encoder.clearBuffer(buffer);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
}

const cases: Record<string, () => Promise<unknown>> = {
    async capabilities() {
        const gpu = addon.create(flags);
        const adapter = (await gpu.requestAdapter())!;
        const device = await adapter.requestDevice();
        kept.push(gpu, device);
        const limits = (from: GPUSupportedLimits) => {
            const names = Object.keys(
                Object.getOwnPropertyDescriptors(Object.getPrototypeOf(from)),
            );
            return names
                .filter((key) => key !== "constructor")
                .map((key) => [key, from[key as keyof GPUSupportedLimits]])
                .sort();
        };
        return {
            adapter: { features: [...adapter.features].sort(), limits: limits(adapter.limits) },
            device: { features: [...device.features].sort(), limits: limits(device.limits) },
            vendor: adapter.info.vendor,
            language: [...gpu.wgslLanguageFeatures].sort(),
        };
    },

    async draw() {
        const device = await open();
        const texture = device.createTexture({
            size: [256, 256],
            format: "rgba8unorm",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        const module = device.createShaderModule({ code: SHADER });
        const pipeline = device.createRenderPipeline({
            layout: "auto",
            vertex: { module },
            fragment: { module, targets: [{ format: "rgba8unorm" }] },
        });
        const tint = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(tint, 0, new Float32Array([1, 0.5, 0.25, 1]));
        const encoder = device.createCommandEncoder();
        const pass = encoder.beginRenderPass({
            colorAttachments: [
                {
                    view: texture.createView(),
                    clearValue: [0, 0, 0, 1],
                    loadOp: "clear",
                    storeOp: "store",
                },
            ],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(
            0,
            device.createBindGroup({
                layout: pipeline.getBindGroupLayout(0),
                entries: [{ binding: 0, resource: { buffer: tint } }],
            }),
        );
        pass.draw(3);
        pass.end();
        device.queue.submit([encoder.finish()]);
        const pixels = await readTexture(device, texture);
        return { colors: new Set(new Uint32Array(pixels)).size, sha: sha(pixels) };
    },

    /** Around the client's 4 MiB threshold for another path, and far above one block. */
    async writes() {
        const device = await open();
        const arrived: Record<string, boolean> = {};
        for (const size of [4, 4_194_300, 4_194_304, 4_194_308, 16 * 1024 * 1024]) {
            const buffer = device.createBuffer({
                size,
                usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
            const data = pattern(size);
            const expected = sha(data.buffer);
            device.queue.writeBuffer(buffer, 0, data);
            // The write owns its copy from here.
            data.fill(0);
            arrived[size] = sha(await read(device, buffer)) === expected;
        }
        const texture = device.createTexture({
            size: [2048, 1024],
            format: "rgba8unorm",
            usage: GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST,
        });
        const texels = pattern(2048 * 1024 * 4);
        device.queue.writeTexture({ texture }, texels, { bytesPerRow: 2048 * 4 }, [2048, 1024]);
        arrived.texture = sha(await readTexture(device, texture)) === sha(texels.buffer);
        return arrived;
    },

    async mapped() {
        const device = await open();
        const size = 5 * 1024 * 1024;
        const data = pattern(size);
        const fill = (buffer: GPUBuffer) => {
            new Uint32Array(buffer.getMappedRange()).set(data);
            buffer.unmap();
        };
        const created = device.createBuffer({
            size,
            usage: GPUBufferUsage.COPY_SRC,
            mappedAtCreation: true,
        });
        fill(created);
        const written = device.createBuffer({
            size,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.MAP_WRITE,
        });
        await written.mapAsync(GPUMapMode.WRITE);
        fill(written);
        const expected = sha(data.buffer);
        return {
            created: sha(await read(device, created)) === expected,
            written: sha(await read(device, written)) === expected,
        };
    },

    async errors() {
        const device = await open();
        const uncaptured: string[] = [];
        device.addEventListener("uncapturederror", (event) => {
            event.preventDefault();
            uncaptured.push(`${event.error.constructor.name}: ${event.error.message}`);
        });
        // Nothing is submitted or awaited on the device, so only the turn's end can send this.
        device.createBuffer({ label: "no usage", size: 4, usage: 0 });
        await until(() => uncaptured.length > 0);

        device.pushErrorScope("validation");
        device.createTexture({ label: "too large", size: [1 << 20], format: "r8unorm", usage: 1 });
        const scoped = await device.popErrorScope();
        device.pushErrorScope("validation");
        const empty = await device.popErrorScope();
        const failed = await device
            .createComputePipelineAsync(compute(device, 1, "undefined();"))
            .catch((error: GPUPipelineError) => `${error.reason}: ${error.message}`);
        return {
            uncaptured,
            scoped: `${scoped?.constructor.name}: ${scoped?.message}`,
            empty,
            failed,
        };
    },

    /** Errors whose calls destroy() follows in the same turn. */
    async destroyed() {
        const device = await open();
        const uncaptured: string[] = [];
        device.addEventListener("uncapturederror", (event) => {
            event.preventDefault();
            uncaptured.push(event.error.message);
        });
        device.createBuffer({ label: "first", size: 4, usage: 0 });
        device.createBuffer({ label: "second", size: 4, usage: 0 });
        device.destroy();
        // Bounded, so that a lost error is reported rather than waited for.
        for (let i = 0; i < 200 && uncaptured.length < 2; i++) await turn(1);
        return uncaptured;
    },

    /**
     * The order promises settle in. Two waits on one submission share a label: Dawn checks waits
     * one at a time, so the GPU can finish between them and settle the later one first.
     */
    async order() {
        const device = await open();
        const settled: string[] = [];
        const note = (label: string) => () => void settled.push(label);
        const large = () =>
            device.createBuffer({
                size: 1 << 26,
                usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            });
        const readback = () =>
            device.createBuffer({
                size: 16,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
        const [from, to, first, second, idle] = [
            large(),
            large(),
            readback(),
            readback(),
            readback(),
        ];
        // The reference rejects the map of a collected buffer.
        kept.push(first, second, idle);
        const submit = (target: GPUBuffer) => {
            const encoder = device.createCommandEncoder();
            for (let i = 0; i < 32; i++) encoder.copyBufferToBuffer(from, 0, to, 0, 1 << 26);
            encoder.copyBufferToBuffer(to, 0, target, 0, 16);
            device.queue.submit([encoder.finish()]);
        };
        submit(first);
        const waits = [
            first.mapAsync(GPUMapMode.READ).then(note("first")),
            device.queue.onSubmittedWorkDone().then(note("first")),
        ];
        submit(second);
        waits.push(
            device.queue.onSubmittedWorkDone().then(note("second")),
            second.mapAsync(GPUMapMode.READ).then(note("second")),
            idle.mapAsync(GPUMapMode.READ).then(note("idle")),
        );
        await Promise.all(waits);
        // Compiling is on Dawn's worker threads, so only one at a time has an order.
        for (const size of [1, 2]) {
            await device
                .createComputePipelineAsync(compute(device, size))
                .then(note(`pipeline ${size}`));
            await device.queue.onSubmittedWorkDone().then(note(`done ${size}`));
        }
        return settled;
    },

    /** dawn::native loses the device beneath the binding. */
    async lose() {
        const device = await open();
        let info: GPUDeviceLostInfo | undefined;
        void device.lost.then((lost) => {
            info = lost;
        });
        await turn(20);
        const early = info !== undefined;
        addon.testing.loseDevice(device, "lost by the test");
        await until(() => info !== undefined);
        return { early, reason: info!.reason, message: info!.message };
    },

    /** Whether dawn::native itself was destroyed, which `lost` cannot tell. */
    async destroy() {
        const device = await open();
        const before = addon.testing.isNativeDeviceLost(device);
        device.destroy();
        const { reason, message } = await device.lost;
        await until(() => addon.testing.isNativeDeviceLost(device));
        return { before, after: true, reason, message };
    },

    /** Every owner dropped while something it started is still running. */
    async collect() {
        const collect = async () => {
            gc();
            await turn();
        };
        let gpu: GPU | null = addon.create(flags);
        let adapter: GPUAdapter | null = await gpu.requestAdapter();
        gpu = null;
        for (let i = 0; i < 4; i++) await collect();
        const device = await adapter!.requestDevice();
        adapter = null;
        await collect();

        const opening: Promise<GPUDevice>[] = [];
        for (let i = 0; i < 4; i++) {
            const other = (await addon.create(flags).requestAdapter())!;
            opening.push(other.requestDevice());
            await collect();
        }
        const devices = (await Promise.all(opening)).length;

        let mapped = 0;
        let early = 0;
        const pending = new Set<number>();
        const collected = new FinalizationRegistry<number>((i) => {
            if (pending.has(i)) early++;
        });
        const work = device.createBuffer({ size: 1 << 22, usage: GPUBufferUsage.COPY_SRC });
        for (let i = 0; i < 100; i++) {
            const target = device.createBuffer({
                size: 1 << 22,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            const encoder = device.createCommandEncoder();
            for (let j = 0; j < 8; j++) encoder.copyBufferToBuffer(work, 0, target, 0, 1 << 22);
            device.queue.submit([encoder.finish()]);
            pending.add(i);
            collected.register(target, i);
            void target.mapAsync(GPUMapMode.READ).then(() => {
                mapped++;
                pending.delete(i);
            });
            void device.createComputePipelineAsync(compute(device, i + 1));
            if (i % 4 === 0) await collect();
        }
        await until(() => mapped === 100);
        for (let i = 0; i < 4; i++) await collect();
        return { devices, mapped, collectedEarly: early > 0 };
    },

    /** process.exit() with the GPU, both threads and the compilers busy. */
    async exit() {
        const device = await open();
        const buffer = device.createBuffer({
            size: 1 << 22,
            usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        for (let i = 0; i < 20; i++) {
            device.queue.writeBuffer(buffer, 0, new Uint8Array(1 << 20));
            void device.createComputePipelineAsync(compute(device, i + 1));
            void device.queue.onSubmittedWorkDone();
            device.queue.submit([]);
        }
        report("exiting");
        process.exit(0);
    },

    /** Replies that arrive for a device already collected. */
    async forgotten() {
        const collect = async () => {
            for (let i = 0; i < 5; i++) {
                gc();
                await turn(1);
            }
        };
        const open = async () =>
            (await addon.create(flags).requestAdapter())!.requestDevice() as Promise<GPUDevice>;
        // The buffer keeps the device behind the wrapper, and the compiles hold the error back.
        await (async () => {
            const device = await open();
            kept.push(device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST }));
            for (let i = 0; i < 20; i++) device.createComputePipeline(slow(device, i));
            device.createBuffer({ size: 4, usage: 0 });
        })();
        await collect();
        for (let i = 0; i < 20; i++) {
            await (async () => {
                const device = await open();
                for (let j = 0; j < 5; j++)
                    device.createComputePipeline(slow(device, 100 + i * 5 + j));
                device.destroy();
            })();
            await collect();
        }
        const last = await open();
        await last.queue.onSubmittedWorkDone();
        await turn(200);
        return "alive";
    },

    /** A map settled by unmap() alone, on a device whose loss has already been reported. */
    async orphaned() {
        await (async () => {
            const adapter = await addon.create(flags).requestAdapter();
            const device = await adapter!.requestDevice();
            const buffer = device.createBuffer({
                size: 16,
                usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
            });
            device.destroy();
            await turn(20);
            buffer.mapAsync(GPUMapMode.READ).catch(() => {});
            buffer.unmap();
        })();
        for (let i = 0; i < 10; i++) {
            gc();
            await turn(1);
        }
        return "alive";
    },

    /** An invalid pipeline whose device is destroyed before the promise settles. */
    async abandoned() {
        const device = await open();
        const pipeline = device.createComputePipelineAsync(compute(device, 1, "undefined();"));
        // Holds destroy() back, so that the pipeline is answered well before the loss is.
        for (let i = 0; i < 5; i++) device.createComputePipeline(slow(device, i));
        device.destroy();
        return pipeline.then(
            () => "resolved",
            () => "rejected",
        );
    },

    /** process.exit() with seconds of copies queued. Reports when it was called. */
    async submitting() {
        const device = await open();
        const [from, to] = [0, 1].map(() =>
            device.createBuffer({
                size: 1 << 28,
                usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
            }),
        );
        await warm(device, from, to);
        for (let i = 0; i < 400; i++) {
            const encoder = device.createCommandEncoder();
            for (let j = 0; j < 4; j++) encoder.copyBufferToBuffer(from, 0, to, 0, 1 << 28);
            device.queue.submit([encoder.finish()]);
        }
        report(Date.now());
        process.exit(0);
    },

    /** process.exit() with seconds of compiling queued. Reports when it was called. */
    async compiling() {
        const device = await open();
        await warm(device);
        for (let i = 0; i < 400; i++) void device.createComputePipelineAsync(slow(device, i));
        await turn(20);
        report(Date.now());
        process.exit(0);
    },

    /** The same with pipelines the render thread compiles itself. */
    async loading() {
        const device = await open();
        await warm(device);
        for (let i = 0; i < 400; i++) device.createComputePipeline(slow(device, i));
        await turn(20);
        report(Date.now());
        process.exit(0);
    },

    /** The same thread loading the addon again, as a reload does. */
    async reload() {
        kept.push(await open());
        const opened: string[] = [];
        for (let i = 0; i < 2; i++) {
            delete require.cache[require.resolve(path)];
            const again: Addon = require(path);
            Object.assign(globalThis, again.globals);
            const adapter = await again.create(flags).requestAdapter();
            const device = await adapter!.requestDevice();
            await device.queue.onSubmittedWorkDone();
            kept.push(device);
            opened.push("opened");
        }
        return opened;
    },

    /** One worker after another, each ending before the next starts. */
    async workers() {
        const answers: unknown[] = [];
        for (let i = 0; i < 6; i++) {
            const worker = new Worker(fileURLToPath(import.meta.url), {
                argv: [path, mode, "worker"],
            });
            worker.on("message", (answer) => answers.push(answer));
            await new Promise((resolve, reject) => {
                worker.on("exit", resolve);
                worker.on("error", reject);
            });
        }
        return answers;
    },

    async worker() {
        try {
            await open();
            return "opened";
        } catch (error) {
            return (error as Error).message;
        }
    },

    async refuse() {
        const refusal = (asked: string[]) => {
            try {
                addon.create(asked);
                return "accepted";
            } catch (error) {
                return (error as Error).message;
            }
        };
        const unknown = refusal(["thread=other"]);
        kept.push(await open());
        return {
            unknown,
            other: refusal([mode === "render" ? "thread=inline" : "thread=render"]),
            again: refusal(flags),
            toggles: refusal([...flags, "enable-dawn-features=allow_unsafe_apis"]),
        };
    },
};

report(await cases[name]());
