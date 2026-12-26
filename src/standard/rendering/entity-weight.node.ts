import { heapStats } from "bun:jsc";
import { expect, setDefaultTimeout, test } from "bun:test";
import {
    Camera,
    DirectionalLight,
    Materials,
    Meshes,
    type MeshHandle,
    MeshInstance,
    MeshMaterial,
    type Plugin,
    StandardMaterial,
    StandardRenderer,
    StandardRenderingPlugin,
    sphere,
    Transform,
    type World,
} from "@dylanebert/shallot";
import { attachTexture } from "@dylanebert/shallot/rendering";
import type { MaterialHandle } from "@dylanebert/shallot/standard/rendering";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import * as d from "typegpu/data";
import { GlobalTransformHistory } from "../../core/rendering/global-transform";
import { component, vec4 } from "../../engine";
import {
    applyPbrLighting,
    extendedMaterial,
    MaterialPlugin,
    pbrInputFromStandardMaterial,
} from "./index";
import { instanceData, instanceDataTable } from "./instance-data";
import { meshInstanceTable } from "./preprocess";

setDefaultTimeout(TIMEOUT.node);

// At a power-of-two population, late camera/light eids double eid-indexed columns and tables;
// 3 × 2^n sits midway, measuring entity weight rather than that doubling slack.
const POPULATION = 3 * 2 ** 16;
const FEW = 3 * 2 ** 12;

// What one more entity retains, in bytes.
// Columns and table rows: 426 bytes a slot at this population's 4/3 capacity, including the late
// camera's and light's one-holder columns, which span their highest eid (CONTRIBUTING: World and device).
const COLUMNS = 426 * (4 / 3);
// Mesh preprocessing's record of the entity's draw pair.
const MESH_PAIR = 80;
// Fifteen eight-byte entries: entity, component, query and mesh-pair lists, with JavaScriptCore's growth slack.
const LISTS = 129;
// Collection and code-tiering noise; under the 5.5 bytes one more scalar column costs.
const NOISE = 4.5;
const LIMIT = COLUMNS + MESH_PAIR + LISTS + NOISE;
const Tint = component("EntityWeightTint", { color: vec4 });
const Color = d.struct({ color: d.vec4f });
const colors = instanceData(Tint, Color);
const Surface = extendedMaterial(Materials, {
    name: "EntityWeightSurface",
    instanceData: [colors],
    fragment: (ctx) => {
        "use gpu";
        const input = pbrInputFromStandardMaterial(ctx);
        input.baseColor = colors.read(ctx, Color({ color: input.baseColor })).color;
        return applyPbrLighting(input);
    },
});
const SurfacePlugin = MaterialPlugin(Surface);

type Part = { mesh: MeshHandle; material: MaterialHandle };

function spawn(world: World, part: Part): number {
    const eid = world.create();
    world.add(eid, Transform, { translation: [0, 0, -10] });
    world.add(eid, MeshInstance, { mesh: part.mesh });
    world.add(eid, MeshMaterial, part.material);
    return eid;
}

function retainedHeap(): number {
    Bun.gc(true);
    Bun.gc(true);
    return heapStats().heapSize;
}

async function openScene(population: number) {
    const scene: Plugin = {
        name: "EntityWeight",
        dependencies: [StandardRenderingPlugin, SurfacePlugin],
        initialize(world) {
            const meshes = world.resource(Meshes);
            const materials = world.resource(Surface);
            const parts: Part[] = [
                {
                    mesh: meshes.add({ name: "sphere", ...sphere(0.5, 8, 4) }),
                    material: materials.add(StandardMaterial()),
                },
                {
                    mesh: meshes.add({ name: "small sphere", ...sphere(0.25, 8, 4) }),
                    material: materials.add(StandardMaterial({ baseColor: [1, 0, 0, 1] })),
                },
            ];
            for (let i = 0; i < population; i++) spawn(world, parts[i % parts.length]!);
            const camera = world.create();
            world.add(camera, Camera);
            world.add(camera, StandardRenderer);
            world.add(camera, Transform);
            attachTexture(world, camera, { width: 4, height: 4 });
            const sun = world.create();
            world.add(sun, Transform);
            world.add(sun, DirectionalLight);
        },
    };
    const app = await openGpuApp({ plugins: [scene] });
    app.world.step();
    await app.world.gpu.device.queue.onSubmittedWorkDone();
    return app;
}

test("each of 196608 rendered entities adds bounded retained bytes after its first standard-rendered step", async () => {
    const apps: Awaited<ReturnType<typeof openScene>>[] = [];
    try {
        // The process's first scene also retains the renderer's compiled code, about 7 MB. After it, scenes
        // differ only in population, and every scene stays open so no reading includes another's release.
        apps.push(await openScene(FEW));
        let retained = retainedHeap();
        const open = async (population: number) => {
            const app = await openScene(population);
            apps.push(app);
            const before = retained;
            retained = retainedHeap();
            return { app, added: retained - before };
        };
        // Code that tiers up during a reading adds to that one alone, while a heavier entity adds to all three.
        let bytes = Number.POSITIVE_INFINITY;
        let app = apps[0]!;
        for (let reading = 0; reading < 3 && bytes > LIMIT; reading++) {
            const few = await open(FEW);
            const many = await open(POPULATION);
            app = many.app;
            bytes = Math.min(bytes, (many.added - few.added) / (POPULATION - FEW));
            console.info(`retained bytes/rendered entity: ${bytes.toFixed(3)}`);
        }
        const instanceBytes = instanceDataTable(app.world, meshInstanceTable(app.world)).buffer
            .size;
        console.info(
            `instance data GPU bytes/rendered entity with no holders: ${(instanceBytes / POPULATION).toFixed(3)}`,
        );
        expect(instanceBytes / POPULATION).toBeLessThan(8);
        expect(bytes).toBeLessThanOrEqual(LIMIT);
        const cpuHistory = app.world.resource(GlobalTransformHistory).cpuHistory;
        expect(cpuHistory.size).toBe(2);
        for (const eid of cpuHistory.keys())
            expect(app.world.has(eid, Camera) || app.world.has(eid, DirectionalLight)).toBe(true);
    } finally {
        for (const app of apps) app.dispose();
    }
});
