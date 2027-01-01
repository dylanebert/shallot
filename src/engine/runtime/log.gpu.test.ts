import { afterAll, expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { precompile } from "./gpu";
import { drainLog, type GpuLog } from "./log";

setDefaultTimeout(TIMEOUT.gpu);
const globals = globalThis as { __gpuLog?: GpuLog };
// Acquisition installs the capture, before any shader takes the console it will print through.
globals.__gpuLog = { lines: [], errors: [] };
afterAll(() => {
    Reflect.deleteProperty(globals, "__gpuLog");
});
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [] }], {
    warmFrame: false,
});

test("what a shader logs is captured by the mark TypeGPU prints it with", async () => {
    const { world } = subjects()[0]!;
    const { root } = world.gpu;
    const pipeline = root.createComputePipeline({
        compute: tgpu.computeFn({ workgroupSize: [1] })(() => {
            "use gpu";
            console.log("answer", 42);
        }),
    });
    await precompile(world, "log", () => pipeline);
    expect(await drainLog(() => pipeline.dispatchWorkgroups(1))).toEqual(["answer 42"]);
});
