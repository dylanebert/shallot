import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { precompile, type World } from "../../engine";
import { FogInput, foggedColor, fogSlot, unfoggedColor } from "./fog";
import { AlphaModeCode } from "./material-type";

setDefaultTimeout(TIMEOUT.gpu);
const MODES = [
    AlphaModeCode.Blend,
    AlphaModeCode.Premultiplied,
    AlphaModeCode.Add,
    AlphaModeCode.Multiply,
];
const layout = tgpu.bindGroupLayout({
    out: { storage: d.arrayOf(d.vec4f, 8), access: "mutable" },
});
const haze = tgpu.fn(
    [FogInput],
    d.vec4f,
)((input) => {
    "use gpu";
    return d.vec4f(input.worldPosition, 0.25);
});
const kernel = tgpu.computeFn({
    workgroupSize: [4],
    in: { gid: d.builtin.globalInvocationId },
})((input) => {
    "use gpu";
    const modes = d.arrayOf(
        d.u32,
        4,
    )([d.u32(MODES[0]), d.u32(MODES[1]), d.u32(MODES[2]), d.u32(MODES[3])]);
    const color = d.vec4f(0.8, 0.4, 0.2, 0.5);
    const at = d.vec3f(0.1, 0.2, 0.3);
    layout.$.out[input.gid.x] = foggedColor(color, at, modes[input.gid.x]);
    layout.$.out[input.gid.x + 4] = unfoggedColor(color, at, modes[input.gid.x]);
});
const probe = {
    create(world: World) {
        const pipeline = world.gpu.root
            .with(fogSlot, haze)
            .createComputePipeline({ compute: kernel });
        precompile(world, "fog-modes", () => [pipeline]);
        return pipeline;
    },
};
const subjects = gpuApps(import.meta.path, [
    {
        defaults: false,
        plugins: [{ name: "FogModes", gpu: {}, initialize: (world) => void world.resource(probe) }],
    },
]);

test("fog dims what a surface shows and adds its own light by how the surface blends", async () => {
    const { world } = subjects()[0]!;
    const { root } = world.gpu;
    const out = root.createBuffer(d.arrayOf(d.vec4f, 8)).$usage("storage");
    world.resource(probe).with(root.createBindGroup(layout, { out })).dispatchWorkgroups(1);
    const rows = (await out.read()).map((row) => [row.x, row.y, row.z, row.w]);
    const lit = [0.8, 0.4, 0.2];
    const glow = [0.1, 0.2, 0.3];
    const want = [
        // The blend that follows scales the fog's light by coverage.
        lit.map((c, i) => c * 0.25 + glow[i]!),
        // A premultiplied color carries its own coverage.
        lit.map((c, i) => c * 0.25 + glow[i]! * 0.5),
        // What is behind already carries the fog's light.
        lit.map((c) => c * 0.25),
        // Full fog multiplies by one.
        lit.map((c) => 1 + (c - 1) * 0.25),
    ];
    for (const [mode, row] of want.entries())
        for (const [i, value] of [...row, 0.5].entries())
            expect(rows[mode]![i]!).toBeCloseTo(value, 5);
    for (const row of rows.slice(4))
        for (const [i, value] of [...lit, 0.5].entries()) expect(row[i]!).toBeCloseTo(value, 5);
});
