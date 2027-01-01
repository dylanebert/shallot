import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { expectWarning } from "../../../scripts/test-console";
import type { World } from "../ecs";
import { precompile, precompileState } from "./gpu";

setDefaultTimeout(TIMEOUT.gpu);

function pipeline(world: World, label: string) {
    const module = world.gpu.device.createShaderModule({
        code: "@compute @workgroup_size(1) fn main() {}",
    });
    return world.gpu.device.createComputePipeline({
        label,
        layout: world.gpu.device.createPipelineLayout({ bindGroupLayouts: [] }),
        compute: { module },
    });
}

let asyncShader: GPUShaderModule;
const subjects = gpuApps(
    import.meta.path,
    [
        {
            defaults: false,
            plugins: [
                {
                    name: "Control",
                    gpu: {},
                    systems: [
                        {
                            name: "late",
                            group: "draw",
                            update(world) {
                                pipeline(world, "scheduled-control");
                            },
                        },
                    ],
                },
            ],
        },
        {
            defaults: false,
            plugins: [
                {
                    name: "AsyncOwner",
                    gpu: {},
                    async warm(world) {
                        await Promise.resolve();
                        asyncShader = world.gpu.device.createShaderModule({
                            code: "@compute @workgroup_size(1) fn main() {}",
                        });
                    },
                    systems: [
                        {
                            name: "late",
                            group: "draw",
                            update(world) {
                                world.gpu.device.createComputePipeline({
                                    label: "async-owner-control",
                                    layout: world.gpu.device.createPipelineLayout({
                                        bindGroupLayouts: [],
                                    }),
                                    compute: { module: asyncShader },
                                });
                            },
                        },
                    ],
                },
            ],
        },
    ],
    { warmFrame: false },
);

test("async warm shader creation retains the late executing system and plugin as owner", () => {
    const world = subjects()[1].world;
    expectWarning(
        /Pipeline "async-owner-control" owned by "AsyncOwner\/late" created after the precompile drain\./,
    );
    world.step(0);
    expect(world.currentSystem).toBeUndefined();
});

test("a scheduled late pipeline names its system owner without coupling the scheduler to GPU state", () => {
    const world = subjects()[0].world;
    expectWarning(
        /Pipeline "scheduled-control" owned by "Control\/late" created after the precompile drain\./,
    );
    world.step(0);
    expect(world.currentSystem).toBeUndefined();
});

test("late precompile compiles asynchronous render and compute pipelines without warning", async () => {
    const world = subjects()[0].world;
    expect(world.resource(precompileState).drained).toBe(true);
    const vertex = tgpu.vertexFn({ out: { position: d.builtin.position } })(() => {
        "use gpu";
        return { position: d.vec4f(0, 0, 0, 1) };
    });
    const fragment = tgpu.fragmentFn({ out: d.vec4f })(() => {
        "use gpu";
        return d.vec4f(1);
    });
    const compute = tgpu.computeFn({ workgroupSize: [1] })(() => {
        "use gpu";
    });
    const warn = spyOn(console, "warn").mockImplementation(() => {});
    let compiled = false;
    try {
        await precompile(world, "late-async-control", () => {
            compiled = true;
            return [
                world.gpu.root.createRenderPipeline({
                    vertex,
                    fragment,
                    targets: { format: "rgba8unorm" },
                }),
                world.gpu.root.createComputePipeline({ compute }),
            ];
        });
        expect(compiled).toBe(true);
        expect(warn).not.toHaveBeenCalled();
    } finally {
        warn.mockRestore();
    }
});
