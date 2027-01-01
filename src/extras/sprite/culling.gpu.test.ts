import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { readFromArrayBuffer } from "typegpu";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { expectWarning } from "../../../scripts/test-console";
import { MeshInstance } from "../../core/mesh";
import { Anchor, attachTexture, Billboard, Camera } from "../../core/rendering";
import { Transform } from "../../core/transform";
import type { World } from "../../engine";
import { probeBuffer } from "../../engine/runtime";
import {
    AlphaPipelineKey,
    Draws,
    materialTypeId,
    StandardRenderer,
} from "../../standard/rendering";
import { MeshInstanceInput } from "../../standard/rendering/material-data";
import { meshInstanceTable } from "../../standard/rendering/preprocess";
import { Sprite, SpriteMaterialType, SpritePlugin } from "./index";
import { SpriteSource } from "./material";

async function boundRadius(world: World, eid: number): Promise<number> {
    const table = meshInstanceTable(world);
    const snapshot = await probeBuffer(world, table.buffer, {
        offset: table.rowIndex(eid) * d.sizeOf(MeshInstanceInput),
        size: d.sizeOf(MeshInstanceInput),
    });
    return readFromArrayBuffer(snapshot.bytes, MeshInstanceInput).cullBounds.w;
}

setDefaultTimeout(TIMEOUT.gpu);
const subjects = gpuApps(import.meta.path, [
    { defaults: false, plugins: [SpritePlugin] },
    { defaults: false, plugins: [SpritePlugin] },
]);

test("a large anchored world Sprite stays in the camera draw when its quad reaches the frustum", async () => {
    expectWarning(/color image 0 has no native texture/);
    const { world } = subjects()[0];
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 0, 5, 0] });
    world.add(camera, Camera);
    world.add(camera, StandardRenderer);
    attachTexture(world, camera, { width: 32, height: 32 });

    const sprite = world.create();
    world.add(sprite, Transform, { translation: [4, 0, 0, 0] });
    world.add(sprite, Sprite, {
        size: [10, 10],
        billboard: Billboard.World,
    });

    world.step(0);
    world.step(0);
    expect(await boundRadius(world, sprite)).toBeGreaterThan(7);
    const type = materialTypeId(world, SpriteMaterialType);
    const mesh = world.storage(MeshInstance).mesh.get(sprite);
    const draw = [...world.resource(Draws)].find(
        (entry) =>
            entry.material.type === type &&
            entry.alphaPipelineKey === AlphaPipelineKey.Mask &&
            entry.mesh === mesh,
    );
    expect(draw).toBeDefined();
    const offset = draw!.args.offset ?? 0;
    const snapshot = await probeBuffer(world, world.gpu.root.unwrap(draw!.args.indirect), {
        offset,
        size: 20,
    });
    expect(new Uint32Array(snapshot.bytes)[1]).toBe(1);
});

test("a Sprite spawned before a frame draws in that frame", async () => {
    expectWarning(/color image 0 has no native texture/);
    const { world } = subjects()[1];
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 0, 5, 0] });
    world.add(camera, Camera);
    world.add(camera, StandardRenderer);
    attachTexture(world, camera, { width: 32, height: 32 });

    const sprite = world.create();
    world.add(sprite, Transform, { translation: [0, 0, 0, 0] });
    world.add(sprite, Sprite, { size: [1, 1] });

    world.step(0);
    const type = materialTypeId(world, SpriteMaterialType);
    const mesh = world.storage(MeshInstance).mesh.get(sprite);
    const draw = [...world.resource(Draws)].find(
        (entry) =>
            entry.material.type === type &&
            entry.alphaPipelineKey === AlphaPipelineKey.Mask &&
            entry.mesh === mesh,
    );
    expect(draw).toBeDefined();
    const snapshot = await probeBuffer(world, world.gpu.root.unwrap(draw!.args.indirect), {
        offset: draw!.args.offset ?? 0,
        size: 20,
    });
    expect(new Uint32Array(snapshot.bytes)[1]).toBe(1);
});

test("a terminal simulation system's Sprite size change reaches that frame's cull bounds", async () => {
    const { world } = subjects()[0];
    const sprite = world.create();
    world.add(sprite, Transform);
    world.add(sprite, Sprite, { size: [1, 1] });
    world.step(0);

    world.addSystem({
        name: "sprite-size-terminal",
        group: "simulation",
        terminal: true,
        update: (world) => world.storage(Sprite).size.x.set(sprite, 10),
    });
    world.step(0);
    expect(await boundRadius(world, sprite)).toBeGreaterThan(5);
});

test("an anchored Sprite's GPU bounds reach its farthest corner from the anchor", async () => {
    const { world } = subjects()[0];
    const sprite = world.create();
    world.add(sprite, Transform);
    world.add(sprite, Sprite, { size: [2, 4] });
    world.step(0);
    expect(await boundRadius(world, sprite)).toBeCloseTo(Math.hypot(1, 2), 5);
    world.add(sprite, Anchor);
    const source = world.resource(SpriteSource);
    const bounds = new Float32Array(4);
    for (const x of [-0.5, 0, 0.5])
        for (const y of [-0.5, 0.25, 0.5]) {
            world.storage(Anchor).offset.set(sprite, x, y);
            world.step(0);
            const farthest = Math.hypot(2 * (0.5 + Math.abs(x)), 4 * (0.5 + Math.abs(y)));
            expect(await boundRadius(world, sprite), `${x}, ${y}`).toBeCloseTo(farthest, 5);
            // Blend sprites sort and cull by the copy the CPU works out.
            source.cullBounds(source.table.rowIndex(sprite), bounds);
            expect(bounds[3], `${x}, ${y}`).toBeCloseTo(farthest, 5);
        }
    world.destroy(sprite);
});
