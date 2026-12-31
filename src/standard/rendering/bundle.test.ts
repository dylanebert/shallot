import { expect, test } from "bun:test";
import type { World } from "../../engine";
import { qualifiedReplayContexts } from "../../engine/runtime/replay-provider";
import { bundleDraw, newPassBundle, replayPass } from "./bundle";

function fixture(qualified: boolean) {
    const log: unknown[][] = [];
    const commands = (out: unknown[]) => ({
        setPipeline() {},
        setBindGroup() {},
        setIndexBuffer() {},
        drawIndexedIndirect(buffer: GPUBuffer, offset: number) {
            out.push(buffer, offset);
        },
    });
    const device = {
        createRenderBundleEncoder(desc: GPURenderBundleEncoderDescriptor) {
            log.push(["build", desc.sampleCount, ...desc.colorFormats]);
            const recorded: unknown[] = [];
            return { ...commands(recorded), finish: () => recorded };
        },
    };
    const world = { gpu: { device } } as unknown as World;
    if (qualified) qualifiedReplayContexts.add(world.gpu);
    const encoder = {
        ...commands([]),
        drawIndexedIndirect(buffer: GPUBuffer, offset: number) {
            log.push(["direct", buffer, offset]);
        },
        executeBundles(bundles: unknown[][]) {
            log.push(["bundle", ...bundles[0]]);
        },
    } as unknown as GPURenderPassEncoder;
    const program: ReturnType<typeof bundleDraw>[] = [];
    const step = bundleDraw(program, 0);
    step.pipeline = {
        with(into: GPURenderBundleEncoder) {
            if (!into.drawIndexedIndirect) return this;
            return {
                drawIndexedIndirect(buffer: GPUBuffer, offset: number) {
                    into.setBindGroup(0, step.group0!);
                    into.drawIndexedIndirect(buffer, offset);
                },
            };
        },
    } as unknown as typeof step.pipeline;
    step.layout0 = {} as NonNullable<typeof step.layout0>;
    step.layout1 = step.layout0;
    step.indirect = {} as GPUBuffer;
    const pass = newPassBundle();
    const run = (samples?: number, format?: GPUTextureFormat) =>
        replayPass(world, encoder, pass, program, 1, samples, format);
    return { step, log, run };
}

test("only a qualified compatible pass builds a bundle, on first unchanged use", () => {
    const unknown = fixture(false);
    unknown.run(1);
    unknown.run(1);
    expect(unknown.log.map(([op]) => op)).toEqual(["direct", "direct"]);

    const known = fixture(true);
    known.run();
    known.run();
    known.run(1);
    known.run(1);
    known.run(1);
    known.run(4, "rgba16float");
    known.run(4, "rgba16float");
    known.run(4, "rgba8unorm");
    known.run(4, "rgba8unorm");
    expect(known.log.map(([op]) => op)).toEqual([
        "direct",
        "direct",
        "direct",
        "build",
        "bundle",
        "bundle",
        "direct",
        "build",
        "bundle",
        "direct",
        "build",
        "bundle",
    ]);
    expect(known.log.filter(([op]) => op === "build")).toEqual([
        ["build", 1],
        ["build", 4, "rgba16float"],
        ["build", 4, "rgba8unorm"],
    ]);
});

test("bind-group, indirect buffer and offset changes never execute a stale bundle", () => {
    const { step, log, run } = fixture(true);
    run(1);
    run(1);
    step.group0 = {} as GPUBindGroup;
    run(1);
    run(1);
    step.indirect = {} as GPUBuffer;
    run(1);
    step.offset = 20;
    run(1);
    run(1);
    expect(log.map(([op]) => op)).toEqual([
        "direct",
        "build",
        "bundle",
        "direct",
        "build",
        "bundle",
        "direct",
        "direct",
        "build",
        "bundle",
    ]);
    expect(log.at(-1)).toEqual(["bundle", step.indirect, 20]);
});

test("a draw that cannot be recorded throws its own error, with a material or without", () => {
    for (const material of ["Named", null]) {
        const { step, run } = fixture(true);
        const error = new Error("no such draw");
        step.material = material;
        step.pipeline = {
            with() {
                return this;
            },
            drawIndexedIndirect() {
                throw error;
            },
        } as unknown as typeof step.pipeline;
        expect(() => run(1)).toThrow(error);
    }
});
