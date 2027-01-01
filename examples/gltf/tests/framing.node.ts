import { afterAll, beforeAll, expect, setDefaultTimeout, spyOn, test } from "bun:test";
import {
    type App,
    Camera,
    composeMat4,
    createApp,
    GlobalTransform,
    MeshPlugin,
    multiplyMat4,
    Transform,
    TransformPlugin,
} from "@dylanebert/shallot";
import { Orbit } from "@dylanebert/shallot/extras";
import { GltfPlugin, loadGltf, loadGltfScene } from "@dylanebert/shallot/gltf";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { selectScene, Viewer } from "../src/app";
import { modelPath, type Scene, scenes } from "../src/scenes";
import { assets, fileFetch, syncAssets } from "./setup";

setDefaultTimeout(TIMEOUT.node);
const frameShare = 1 / 1.3;
let app: App;
const decoded = new Map<Scene, Awaited<ReturnType<typeof loadGltf>>>();
beforeAll(async () => {
    await syncAssets();
    await setupGlobals();
    const fetch = spyOn(globalThis, "fetch").mockImplementation(fileFetch);
    try {
        app = await createApp({
            defaults: false,
            plugins: [
                MeshPlugin,
                TransformPlugin,
                {
                    name: "Framing",
                    dependencies: [GltfPlugin],
                    async initialize(world) {
                        const viewer = world.resource(Viewer);
                        viewer.camera = world.create();
                        world.add(viewer.camera, Camera, { fov: 60 });
                        world.add(viewer.camera, Transform);
                        world.add(viewer.camera, Orbit);
                        for (const scene of Object.keys(scenes) as Scene[]) {
                            const url = new URL(modelPath(scene), new URL("../", assets));
                            decoded.set(scene, await loadGltf(url, fileFetch));
                            viewer.models.set(scene, await loadGltfScene(world, url));
                        }
                    },
                },
            ],
        });
        console.log("glTF framing", app.world.gpu.adapter);
    } finally {
        fetch.mockRestore();
    }
});
afterAll(() => app?.dispose());

for (const [width, height] of [
    [1280, 720],
    [1512, 982],
    [390, 844],
]) {
    for (const scene of (Object.keys(scenes) as Scene[]).filter(
        (scene) => scene !== "CesiumManCrowd",
    )) {
        test(`${scene} at ${width}x${height}: centered bounds fit with margin and sphere fills limiting axis`, () => {
            const world = app.world;
            selectScene(world, scene, width / height);
            world.tick();
            const viewer = world.resource(Viewer);
            const global = world.storage(GlobalTransform);
            const points: number[][] = [];
            const model = decoded.get(scene)!;
            const restGlobals: Float32Array[] = [];
            for (const node of model.nodes) {
                const [x, y, z] = node.translation;
                const [qx, qy, qz, qw] = node.rotation;
                const [sx, sy, sz] = node.scale;
                const local = composeMat4(x, y, z, qx, qy, qz, qw, sx, sy, sz);
                restGlobals.push(
                    node.parent < 0 ? local : multiplyMat4(restGlobals[node.parent], local),
                );
            }
            // Observe placements and independently blend decoded rest-pose skin influences.
            for (const [index, instance] of model.instances.entries()) {
                const eid = viewer.entities[index];
                const matrix = composeMat4(
                    global.translation.x.get(eid),
                    global.translation.y.get(eid),
                    global.translation.z.get(eid),
                    global.rotation.x.get(eid),
                    global.rotation.y.get(eid),
                    global.rotation.z.get(eid),
                    global.rotation.w.get(eid),
                    global.scale.x.get(eid),
                    global.scale.y.get(eid),
                    global.scale.z.get(eid),
                );
                const mesh = model.meshes[instance.mesh];
                const vertices = mesh.vertices;
                const weights = model.nodes.find(
                    (node) => node.index === instance.nodeIndex,
                )!.weights;
                for (let i = 0; i < vertices.length; i += 8) {
                    const p = [vertices[i], vertices[i + 1], vertices[i + 2]];
                    for (const [m, target] of (mesh.morphTargets ?? []).entries())
                        for (let axis = 0; axis < 3; axis++)
                            p[axis] += weights[m] * (target.position?.[(i / 8) * 3 + axis] ?? 0);
                    if (instance.skin >= 0) {
                        const skin = model.skins[instance.skin];
                        const position = [0, 0, 0];
                        for (let influence = 0; influence < 4; influence++) {
                            const offset = (i / 8) * 4 + influence;
                            const joint = mesh.joints![offset];
                            const transform = multiplyMat4(
                                restGlobals[skin.joints[joint]],
                                skin.inverseBindMatrices.subarray(joint * 16, joint * 16 + 16),
                            );
                            for (let axis = 0; axis < 3; axis++)
                                position[axis] +=
                                    mesh.weights![offset] *
                                    (transform[axis] * p[0] +
                                        transform[axis + 4] * p[1] +
                                        transform[axis + 8] * p[2] +
                                        transform[axis + 12]);
                        }
                        points.push(
                            [0, 1, 2].map(
                                (axis) =>
                                    matrix[axis] * position[0] +
                                    matrix[axis + 4] * position[1] +
                                    matrix[axis + 8] * position[2] +
                                    matrix[axis + 12],
                            ),
                        );
                        continue;
                    }
                    points.push(
                        [0, 1, 2].map(
                            (axis) =>
                                matrix[axis] * p[0] +
                                matrix[axis + 4] * p[1] +
                                matrix[axis + 8] * p[2] +
                                matrix[axis + 12],
                        ),
                    );
                }
            }
            const min = [0, 1, 2].map((axis) => Math.min(...points.map((point) => point[axis])));
            const max = [0, 1, 2].map((axis) => Math.max(...points.map((point) => point[axis])));
            const center = min.map((value, axis) => (value + max[axis]) / 2);
            const radius = Math.hypot(...max.map((value, axis) => value - center[axis]));
            const orbit = world.storage(Orbit);
            const pan = [
                orbit.pan.x.get(viewer.camera),
                orbit.pan.y.get(viewer.camera),
                orbit.pan.z.get(viewer.camera),
            ];
            for (let axis = 0; axis < 3; axis++) expect(pan[axis]).toBeCloseTo(center[axis], 4);
            const distance = orbit.distance.get(viewer.camera);
            const yaw = orbit.yaw.get(viewer.camera),
                pitch = orbit.pitch.get(viewer.camera);
            const cy = Math.cos(yaw),
                sy = Math.sin(yaw),
                cp = Math.cos(pitch),
                sp = Math.sin(pitch);
            const tangent = Math.tan(
                (world.storage(Camera).fov.get(viewer.camera) * Math.PI) / 360,
            );
            const dot = (a: number[], b: number[]) =>
                a.reduce((sum, value, axis) => sum + value * b[axis], 0);
            for (const x of [min[0], max[0]])
                for (const y of [min[1], max[1]])
                    for (const z of [min[2], max[2]]) {
                        const relative = [x - pan[0], y - pan[1], z - pan[2]];
                        const depth = distance - dot(relative, [sy * cp, sp, cy * cp]);
                        expect(depth).toBeGreaterThan(
                            world.storage(Camera).near.get(viewer.camera),
                        );
                        expect(depth).toBeLessThan(world.storage(Camera).far.get(viewer.camera));
                        expect(
                            Math.abs(
                                dot(relative, [cy, 0, -sy]) / ((depth * tangent * width) / height),
                            ),
                        ).toBeLessThanOrEqual(frameShare + 1e-5);
                        expect(
                            Math.abs(dot(relative, [-sy * sp, cp, -cy * sp]) / (depth * tangent)),
                        ).toBeLessThanOrEqual(frameShare + 1e-5);
                    }
            // Exact perspective silhouette of the enclosing sphere, not a small-angle approximation.
            const coverage =
                radius /
                Math.sqrt(distance ** 2 - radius ** 2) /
                (tangent * Math.min(1, width / height));
            expect(coverage).toBeCloseTo(frameShare, 5);
        });
    }
}

test("a model whose load failed loads when it is selected again", async () => {
    const { world } = app;
    const viewer = world.resource(Viewer);
    viewer.models.delete("TwoSidedPlane");
    const page = Object.getOwnPropertyDescriptor(globalThis, "document");
    Object.defineProperty(globalThis, "document", {
        configurable: true,
        value: { baseURI: new URL("../", assets).href },
    });
    const fetch = spyOn(globalThis, "fetch").mockImplementation((() =>
        Promise.reject(new TypeError("Failed to fetch"))) as unknown as typeof globalThis.fetch);
    try {
        const failed = await selectScene(world, "TwoSidedPlane").then(
            () => "",
            (error) => error.message,
        );
        expect(failed).toBe("Failed to fetch");
        expect(viewer.active).toBeNull();
        fetch.mockImplementation(fileFetch);
        await selectScene(world, "TwoSidedPlane");
        expect(viewer.active).toBe("TwoSidedPlane");
    } finally {
        fetch.mockRestore();
        if (page) Object.defineProperty(globalThis, "document", page);
        else Reflect.deleteProperty(globalThis, "document");
    }
});

test("a model that loads late does not replace the one selected after it", async () => {
    const { world } = app;
    const viewer = world.resource(Viewer);
    const model = viewer.models.get("CesiumMan")!;
    viewer.models.delete("CesiumMan");
    let arrive!: () => void;
    viewer.loads.set(
        "CesiumMan",
        new Promise<void>((resolve) => {
            arrive = () => {
                viewer.models.set("CesiumMan", model);
                resolve();
            };
        }),
    );
    const late = selectScene(world, "CesiumMan");
    await selectScene(world, "TwoSidedPlane");
    const shown = [...viewer.entities];
    arrive();
    await late;
    viewer.loads.delete("CesiumMan");
    expect(viewer.active).toBe("TwoSidedPlane");
    expect(viewer.entities).toEqual(shown);
});
