import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { Transform } from "../transform";
import { attachTexture, Camera, CorePipelinePlugin, captureTexture } from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [CorePipelinePlugin] }]);

test("an inactive texture camera keeps its last image until re-enabled", async () => {
    const { world } = subjects()[0];
    const eid = world.create();
    world.add(eid, Transform);
    world.add(eid, Camera, { clearColor: 0xff0000 });
    attachTexture(world, eid, { width: 2, height: 2 });

    world.step(0);
    const first = (await captureTexture(world, eid)).rgba;
    const camera = world.storage(Camera);
    camera.active.set(eid, 0);
    camera.clearColor.set(eid, 0x0000ff);
    world.step(0);
    expect((await captureTexture(world, eid)).rgba).toEqual(first);

    camera.active.set(eid, 1);
    world.step(0);
    const changed = (await captureTexture(world, eid)).rgba;
    expect(changed[2]!).toBeGreaterThan(changed[0]!);
});
