import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { precompile, probeBuffer } from "../../engine/runtime";
import { CullParams, scanKernel, scanLayout, tileScanKernel, tileSumKernel } from "./pack";
import { DrawIndexedIndirect } from "./registry";

setDefaultTimeout(TIMEOUT.gpu);
const passes: GPUComputePipeline[] = [];
const subjects = gpuApps(
    import.meta.path,
    [
        {
            defaults: false,
            plugins: [
                {
                    name: "Scan",
                    gpu: {},
                    warm(world) {
                        const { root } = world.gpu;
                        for (const [i, compute] of [
                            tileSumKernel(),
                            tileScanKernel(),
                            scanKernel(),
                        ].entries()) {
                            const pipeline = root.createComputePipeline({ compute });
                            passes.push(root.unwrap(pipeline));
                            precompile(world, `scan-${i}`, () => [passes[i]!]);
                        }
                    },
                },
            ],
        },
    ],
    { warmFrame: false },
);

test("each view's draws take consecutive ranges of its list, past the pairs one tile scan holds", async () => {
    const { world } = subjects()[0]!;
    const { root, device } = world.gpu;
    // One workgroup scans 256 tiles of 256 pairs, so this many needs a second round and a partial tile.
    const pairCount = 256 * 256 + 300;
    const views = 2;
    const capacity = 1_000_000;
    const tiles = Math.ceil(pairCount / 256);
    const tallies = new Uint32Array(views * pairCount + views * tiles);
    for (let i = 0; i < views * pairCount; i++) tallies[i] = Math.imul(i, 2654435761) >>> 30;
    const counts = root.createBuffer(d.arrayOf(d.atomic(d.u32), tallies.length)).$usage("storage");
    device.queue.writeBuffer(root.unwrap(counts), 0, tallies);
    const drawArgs = root
        .createBuffer(d.arrayOf(DrawIndexedIndirect, views * pairCount))
        .$usage("storage", "indirect");
    const params = root
        .createBuffer(CullParams, {
            viewCount: views,
            pairCount,
            meshCount: 1,
            instanceCount: 0,
            instanceCapacity: capacity,
            keyCount: 6,
        })
        .$usage("uniform");
    const group = root.unwrap(root.createBindGroup(scanLayout, { counts, drawArgs, params }));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    for (const [i, [x, y]] of [
        [tiles, views],
        [views, 1],
        [tiles, views],
    ].entries()) {
        pass.setPipeline(passes[i]!);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(x!, y);
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
    const records = new Uint32Array((await probeBuffer(world, root.unwrap(drawArgs))).bytes);
    const left = new Uint32Array((await probeBuffer(world, root.unwrap(counts))).bytes);
    let wrong = 0;
    for (let view = 0; view < views; view++) {
        let first = view * capacity;
        for (let pair = 0; pair < pairCount; pair++) {
            const at = view * pairCount + pair;
            if (records[at * 5 + 1] !== tallies[at] || records[at * 5 + 4] !== first) wrong++;
            first += tallies[at]!;
        }
    }
    expect(wrong).toBe(0);
    expect(left.subarray(0, views * pairCount).some(Boolean)).toBe(false);
});
