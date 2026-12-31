import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuScene } from "../../../scripts/gpu.fixture";
import { expectWarning } from "../../../scripts/test-console";
import { Meshes, MeshInstance } from "../../core/mesh";
import { attachTexture, Camera, TransparentPhases } from "../../core/rendering";
import { GlobalTransformHistory } from "../../core/rendering/global-transform";
import { GlobalTransform, Transform } from "../../core/transform";
import {
    AlphaMode,
    Materials,
    MeshMaterial,
    MeshRenderPlugin,
    StandardMaterial,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";
import { TransparentMeshes } from "./material-type";

setDefaultTimeout(TIMEOUT.gpu);
const subject = gpuScene(
    import.meta.path,
    { defaults: false, plugins: [MeshRenderPlugin, StandardRenderingPlugin] },
    (world) => {
        const materials = world.resource(Materials);
        const opaque = materials.add(StandardMaterial());
        const glass = materials.add(StandardMaterial(), { alphaMode: AlphaMode.Blend });
        const mesh = world.resource(Meshes).entries().next().value![0];
        const eids: number[] = [];
        for (let i = 0; i < 128; i++) {
            const eid = world.create();
            eids.push(eid);
            world.add(eid, Transform);
            world.add(eid, MeshInstance, { mesh });
            world.add(eid, MeshMaterial, i < 2 ? glass : opaque);
        }
        const cameras: number[] = [];
        for (let i = 0; i < 2; i++) {
            const camera = world.create();
            world.add(camera, Transform, { translation: [0, 0, 5, 0] });
            world.add(camera, Camera);
            world.add(camera, StandardRenderer);
            cameras.push(camera);
            attachTexture(world, camera, { width: 16, height: 16 });
        }
        return { materials, opaque, glass, mesh, eids, cameras };
    },
);

test("each view visits only transparent candidates through reassignment, row changes, removal and reuse", () => {
    const {
        world,
        scene: { materials, opaque, glass, mesh, eids, cameras },
    } = subject();
    world.step(0);
    const storage = world.storage(MeshMaterial);
    const { candidates } = world.resource(TransparentMeshes);
    const frame = (expected: number[]) => {
        world.step(0);
        expect([...candidates].sort((a, b) => a - b)).toEqual(expected);
        for (const camera of cameras)
            expect(world.resource(TransparentPhases).get(camera)!.metrics.items).toBe(
                expected.length,
            );
    };
    frame(eids.slice(0, 2));
    storage.material.set(eids[2], glass.material);
    frame(eids.slice(0, 3));
    storage.material.set(eids[0], opaque.material);
    frame(eids.slice(1, 3));
    world.remove(eids[1], MeshInstance);
    frame([eids[2]]);
    world.add(eids[1], MeshInstance, { mesh });
    frame(eids.slice(1, 3));
    world.remove(eids[1], GlobalTransform);
    frame([eids[2]]);
    world.add(eids[1], GlobalTransform);
    frame(eids.slice(1, 3));
    world.remove(eids[1], MeshMaterial);
    frame([eids[2]]);
    world.add(eids[1], MeshMaterial, glass);
    frame(eids.slice(1, 3));
    world.destroy(eids[2]);
    const reused = world.create();
    expect(reused).toBe(eids[2]);
    world.add(reused, Transform);
    world.add(reused, MeshInstance, { mesh });
    world.add(reused, MeshMaterial, opaque);
    frame([eids[1]]);
    materials.update(glass, {}, { alphaMode: AlphaMode.Opaque });
    frame([]);
    expectWarning(
        /Pipeline "standard-StandardMaterial-3" owned by "CorePipeline\/1" created after the precompile drain\./,
    );
    materials.update(glass, {}, { alphaMode: AlphaMode.Add });
    frame([eids[1]]);

    // A blended instance is sorted on the CPU, so it keeps a placement history from its first tick.
    const { cpuHistory } = world.resource(GlobalTransformHistory);
    for (const alphaMode of [
        AlphaMode.Blend,
        AlphaMode.Premultiplied,
        AlphaMode.Add,
        AlphaMode.Multiply,
        AlphaMode.Mask(),
    ]) {
        materials.update(glass, {}, { alphaMode: AlphaMode.Opaque });
        world.tick();
        expect(cpuHistory.has(eids[1])).toBe(false);
        materials.update(glass, {}, { alphaMode });
        world.tick();
        expect(cpuHistory.has(eids[1]), alphaMode.kind).toBe(alphaMode.kind !== "mask");
    }
});
