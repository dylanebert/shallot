import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { Time } from "../../engine";
import { GlobalTransform, Transform } from "../transform";
import { GlobalTransformHistory, RenderTransformHistory } from "./global-transform";
import { Camera, PointLight, RenderingPlugin } from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [
    {
        defaults: false,
        plugins: [RenderingPlugin],
        setup(world) {
            for (let i = 0; i < 1024; i++) world.add(world.create(), Transform);
        },
    },
]);

test("1024 GPU placements without CPU readers or corrections retain no CPU history", () => {
    const world = subjects()[0].world;
    world.step(Time.FIXED_DT * 2.5);
    const runtime = world.resource(GlobalTransformHistory);
    expect(runtime.current!.count).toBe(1024);
    expect(runtime.cpuHistory.size).toBe(0);
    expect(runtime.cpuReaders.length).toBe(0);
});

test("automatic camera and light requests retire independently without a shared marker", () => {
    const world = subjects()[0].world;
    const eid = world.create();
    world.add(eid, Transform);
    world.add(eid, Camera);
    world.tick();
    const runtime = world.resource(GlobalTransformHistory);
    const samples = runtime.cpuHistory.get(eid);
    expect(samples!.captured).toBe(true);
    world.add(eid, PointLight);
    expect(runtime.cpuHistory.get(eid)).toBe(samples);
    expect(samples!.captured).toBe(true);
    expect(world.has(eid, RenderTransformHistory)).toBe(false);
    expect(runtime.cpuHistory.has(eid)).toBe(true);
    world.remove(eid, Camera);
    expect(runtime.cpuHistory.has(eid)).toBe(true);
    world.remove(eid, PointLight);
    expect(runtime.cpuHistory.has(eid)).toBe(false);
    world.add(eid, Camera);
    world.remove(eid, GlobalTransform);
    expect(runtime.cpuHistory.has(eid)).toBe(false);
    expect(runtime.cpuRequests.has(eid)).toBe(false);
    world.add(eid, GlobalTransform);
    expect(runtime.cpuHistory.has(eid)).toBe(true);
    world.destroy(eid);
    expect(runtime.cpuHistory.has(eid)).toBe(false);
    expect(runtime.cpuRequests.has(eid)).toBe(false);
});
