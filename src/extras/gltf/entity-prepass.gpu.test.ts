import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { attachTexture, Camera, CameraMode, EntityPrepass } from "../../core/rendering";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import { type App, probeTexture, type World } from "../../engine";
import { openGpuApp } from "../../project/testing-gpu";
import {
    MeshRenderPlugin,
    StandardRenderer,
    StandardRenderingPlugin,
} from "../../standard/rendering";
import { morphFixture, morphFixtureUrl } from "./morph.fixture";
import { type GltfSceneInstance, loadGltfScene, poseGltfScene, spawnGltfScene } from "./scene";
import { GltfPlugin } from "./skinning";
import { skinningFixtureUrl } from "./skinning.fixture";

setDefaultTimeout(TIMEOUT.gpu);
const Side = 64;
const NO_ENTITY = 0xffffffff;
let app: App;
const cameras = { skinned: 0, morphed: 0 };
const scenes = {} as Record<keyof typeof cameras, GltfSceneInstance>;
function camera(world: World, x: number, values: Parameters<World["add"]>[2] = {}) {
    const eid = world.create();
    world.add(eid, Transform, { translation: [x, 0, 6] });
    world.add(eid, Camera, { antialias: 0, ...values });
    world.add(eid, StandardRenderer);
    world.add(eid, EntityPrepass);
    attachTexture(world, eid, { width: Side, height: Side });
    return eid;
}
beforeAll(async () => {
    app = await openGpuApp({
        defaults: false,
        plugins: [
            {
                name: "EntityDeformation",
                dependencies: [StandardRenderingPlugin, MeshRenderPlugin, GltfPlugin],
                async initialize(world) {
                    // The skinned triangle's bind pose is far outside this camera; only its joint brings it in.
                    cameras.skinned = camera(world, 0);
                    scenes.skinned = spawnGltfScene(
                        world,
                        await loadGltfScene(world, skinningFixtureUrl()),
                    );
                    const { json } = morphFixture();
                    delete json.nodes![0].skin;
                    cameras.morphed = camera(world, 100, {
                        mode: CameraMode.Orthographic,
                        size: 3,
                    });
                    scenes.morphed = spawnGltfScene(
                        world,
                        await loadGltfScene(world, morphFixtureUrl(json)),
                        { translation: [100, 0, 0] },
                    );
                },
            },
        ],
    });
}, TIMEOUT.startup);
afterAll(() => app?.dispose());

async function texels(key: keyof typeof cameras, time: number) {
    const world = app.world;
    const scene = scenes[key];
    poseGltfScene(world, scene, scene.gltf.animations[0], time);
    world.tick();
    world.step(1 / 60);
    const target = world.resource(viewTargetsKey).entities.get(cameras[key])!;
    return new Uint32Array((await probeTexture(world, target.texture)).bytes);
}
const covered = (values: Uint32Array, eid: number) => values.filter((v) => v === eid).length;

test("a skinned mesh writes its eid where its joints place it, not its bind pose", async () => {
    const eid = scenes.skinned.entities[0]!;
    const bind = await texels("skinned", 0);
    expect(new Set(bind)).toEqual(new Set([NO_ENTITY]));
    const posed = await texels("skinned", 1);
    expect(new Set(posed)).toEqual(new Set([eid, NO_ENTITY]));
    expect(covered(posed, eid)).toBeGreaterThan(50);
    expect(posed[(Side / 2) * Side + Side / 2]).toBe(eid);
});

test("a morphed mesh's entity footprint follows its morph weights", async () => {
    const eid = scenes.morphed.entities[0]!;
    const rest = await texels("morphed", 0);
    const morphed = await texels("morphed", 0.5);
    for (const values of [rest, morphed]) {
        expect(new Set(values)).toEqual(new Set([eid, NO_ENTITY]));
        expect(covered(values, eid)).toBeGreaterThan(50);
    }
    const changed = rest.filter((v, i) => v !== morphed[i]).length;
    console.info("morph entity footprint", {
        rest: covered(rest, eid),
        morphed: covered(morphed, eid),
        changed,
    });
    expect(changed).toBeGreaterThan(20);
});
