import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { MeshInstance } from "../../core/mesh";
import { Transform } from "../../core/transform";
import type { App, Component, World } from "../../engine";
import { composeMat4, multiplyMat4 } from "../../engine/utils";
import { openGpuApp } from "../../project/testing-gpu";
import { seededRandom } from "../multiplayer/link";
import { evaluateGltfAnimation, type GltfAnimation } from "./animation";
import { bakeGltfAnimation, type GltfBake, releaseGltfBake, setGltfBakedFrame } from "./bake";
import { type GltfScene, parseGltf } from "./gltf";
import { morphFixture, morphFixtureUrl } from "./morph.fixture";
import {
    clearGltfLeaderPose,
    type Gltf,
    type GltfSceneInstance,
    loadGltfScene,
    poseGltfScene,
    setGltfLeaderPose,
    spawnGltfScene,
} from "./scene";
import {
    BakedFrame,
    GltfPlugin,
    LeaderPose,
    MorphedMesh,
    SkinnedMesh,
    SkinPalette,
} from "./skinning";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = 100;
const STEPS = 60;
const REST: GltfAnimation = { name: "rest", samplers: [], channels: [] };
const TIMES = [0, 0.25, 0.5, 1];

/** Two assets: a skinned and morphed mesh beside a morphed one and a rigid one on an animated node,
 * and two skins of two joints and one. */
function sources() {
    const mixed = morphFixture();
    const mesh = mixed.json.meshes![0];
    delete mixed.json.materials;
    delete mesh.primitives[0].material;
    const { JOINTS_0: _, WEIGHTS_0: __, ...unskinned } = mesh.primitives[0].attributes;
    mesh.primitives.push({ ...mesh.primitives[0], attributes: unskinned });
    mixed.json.meshes!.push({ primitives: [{ attributes: unskinned }] });
    mixed.json.nodes!.push({ mesh: 1 });
    mixed.json.nodes![1].children = [2];
    const skins = morphFixture();
    delete skins.json.materials;
    const plain = skins.json.meshes![0].primitives[0];
    delete plain.material;
    delete plain.targets;
    delete skins.json.meshes![0].weights;
    delete skins.json.nodes![0].weights;
    skins.json.nodes!.push({ mesh: 0, skin: 1 }, { translation: [0, 1, 0] });
    skins.json.nodes![1].children = [3];
    skins.json.skins = [{ joints: [1, 3] }, { joints: [3] }];
    skins.json.scenes = [{ nodes: [0, 1, 2] }];
    skins.json.animations![0].channels.pop();
    return [mixed, skins];
}

interface Asset {
    gltf: Gltf;
    decoded: GltfScene;
    clips: GltfAnimation[];
}
/** What one entity's vertices are deformed by; a row absent leaves that deformation out. */
interface Rows {
    palette?: Float32Array;
    weights?: Float32Array;
}

const apps: App[] = [];
const assets: Asset[] = [];
const peers: Asset[] = [];
/** What each texture holds, by the writes the device was given. */
const images = new Map<GPUTexture, Float32Array | Uint32Array>();
let empty: ReturnType<World["snapshot"]>;
beforeAll(async () => {
    for (const into of [assets, peers]) {
        const app = await openGpuApp({ defaults: false, plugins: [GltfPlugin] });
        apps.push(app);
        for (const { json, buffers } of sources()) {
            const gltf = await loadGltfScene(app.world, morphFixtureUrl(json));
            into.push({
                gltf,
                decoded: parseGltf(json, buffers),
                clips: [REST, gltf.animations[0]],
            });
        }
    }
    // A spawn registers every component a snapshot must know.
    const { world } = apps[0];
    for (const { gltf } of assets)
        for (const eid of spawnGltfScene(world, gltf).entities) world.destroy(eid);
    empty = world.snapshot();
    const queue = world.gpu.device.queue;
    const write = queue.writeTexture.bind(queue);
    queue.writeTexture = ((
        target: GPUTexelCopyTextureInfo,
        data: Float32Array | Uint32Array,
        layout: GPUTexelCopyBufferLayout,
        size: GPUExtent3DDict,
    ) => {
        const row = layout.bytesPerRow! / 4;
        let image = images.get(target.texture as GPUTexture);
        if (!image) {
            const length = row * (target.texture as GPUTexture).height;
            image =
                data instanceof Uint32Array ? new Uint32Array(length) : new Float32Array(length);
            images.set(target.texture as GPUTexture, image);
        }
        image.set(data.subarray(0, row * size.height!));
        write(target, data as Float32Array<ArrayBuffer>, layout, size);
    }) as GPUQueue["writeTexture"];
}, TIMEOUT.startup);
afterAll(() => {
    for (const app of apps) app.dispose();
});

const sphere = (world: World, eid: number) => {
    const { x, y, z, w } = world.storage(MeshInstance).cullBounds;
    return [x.get(eid), y.get(eid), z.get(eid), w.get(eid)];
};
/** The rows the vertex function reads for an entity: its offsets, then the textures at them. */
function drawn(world: World, eid: number, joints: number, targets: number): Rows {
    const { jointPalette, deformationOffsets, morphWeights } = world.resource(SkinPalette).bindings;
    const [joint, weight, count] = images.get(deformationOffsets)!.subarray(eid * 4, eid * 4 + 3);
    return {
        ...(joint && {
            palette: images
                .get(jointPalette)!
                .slice((joint - 1) * 16, (joint - 1 + joints) * 16) as Float32Array,
        }),
        ...(weight && {
            weights: images
                .get(morphWeights)!
                .slice(weight - 1, weight - 1 + Math.min(count, targets)) as Float32Array,
        }),
    };
}
const joints = ({ gltf }: Asset, p: number) =>
    gltf.primitives[p].skin < 0 ? 0 : gltf.skins[gltf.primitives[p].skin].joints.length;
const targets = ({ gltf }: Asset, p: number) => gltf.primitives[p].morphReach?.length ?? 0;

test("a pose's rows are the joints' globals over their inverse binds and the node's weights, and its sphere encloses every vertex drawn, whichever of skin and morph is attached", () => {
    const { world } = apps[0];
    for (const asset of assets)
        for (const clip of asset.clips)
            for (const time of TIMES)
                for (const detached of [[], [SkinnedMesh], [MorphedMesh]] as Component[][]) {
                    const { gltf, decoded } = asset;
                    const instance = spawnGltfScene(world, gltf);
                    for (const eid of instance.entities)
                        for (const component of detached) world.remove(eid, component);
                    poseGltfScene(world, instance, clip, time);
                    world.step(0);
                    const poses = evaluateGltfAnimation(gltf.nodes, clip, time);
                    const globals: Float32Array[] = [];
                    for (const [n, { translation: t, rotation: r, scale: s }] of poses.entries()) {
                        const local = composeMat4(...t, ...r, ...s);
                        const { parent } = gltf.nodes[n];
                        globals.push(parent < 0 ? local : multiplyMat4(globals[parent], local));
                    }
                    for (const [p, primitive] of gltf.primitives.entries()) {
                        const eid = instance.entities[p];
                        const skinned = primitive.skin >= 0 && !detached.includes(SkinnedMesh);
                        const morphed = !!primitive.morphReach && !detached.includes(MorphedMesh);
                        const rows = drawn(world, eid, joints(asset, p), targets(asset, p));
                        const skin = gltf.skins[primitive.skin];
                        const palette = skin?.joints.map((node, j) =>
                            multiplyMat4(
                                globals[node],
                                skin.inverseBindMatrices.subarray(j * 16, j * 16 + 16),
                            ),
                        );
                        expect(rows.palette !== undefined).toBe(skinned);
                        for (const [i, value] of (rows.palette ?? []).entries())
                            expect(value).toBeCloseTo(palette[i >> 4][i & 15], 5);
                        const { weights } = poses[primitive.nodeIndex];
                        expect(rows.weights).toEqual(
                            morphed ? new Float32Array(weights) : undefined,
                        );
                        const [x, y, z, radius] = sphere(world, eid);
                        if (!skinned && !morphed) {
                            expect(radius).toBe(-1);
                            continue;
                        }
                        const mesh = decoded.meshes[decoded.instances[p].mesh];
                        for (let v = 0; v < mesh.vertices.length / 8; v++) {
                            const local = [0, 1, 2].map(
                                (a) =>
                                    mesh.vertices[v * 8 + a] +
                                    (morphed
                                        ? mesh.morphTargets!.reduce(
                                              (sum, target, m) =>
                                                  sum +
                                                  weights[m] * (target.position?.[v * 3 + a] ?? 0),
                                              0,
                                          )
                                        : 0),
                            );
                            const world = [0, 1, 2].map((a) =>
                                skinned
                                    ? [0, 1, 2, 3].reduce((sum, k) => {
                                          const m = palette[mesh.joints![v * 4 + k]];
                                          return (
                                              sum +
                                              mesh.weights![v * 4 + k] *
                                                  (m[a] * local[0] +
                                                      m[a + 4] * local[1] +
                                                      m[a + 8] * local[2] +
                                                      m[a + 12])
                                          );
                                      }, 0)
                                    : local[a],
                            );
                            expect(
                                Math.hypot(world[0] - x, world[1] - y, world[2] - z),
                            ).toBeLessThanOrEqual(radius + 1e-4);
                        }
                    }
                    for (const eid of instance.entities) world.destroy(eid);
                }
});

/** A clip and time, as `clip:time`. */
type Pose = string;
interface Primitive {
    /** The pose whose rows the entity owns; undefined while the membership is absent. */
    skin?: Pose;
    morph?: Pose;
    /** The pose its cull override encloses, and with which deformations. */
    bounds?: { pose: Pose; skin: boolean; morph: boolean };
}
interface Instance {
    asset: number;
    primitives: Primitive[];
    /** The pose that placed its rigid parts. */
    placed: Pose;
    leader?: number;
    baked?: { bake: number; frame: number };
}
interface Bake {
    asset: number;
    clip: number;
    bake: GltfBake;
    released: boolean;
}

const solos = new Map<string, { rows: Rows; bounds: number[]; transform: number[] }>();
/** One primitive under one pose in a world that does nothing else. */
function solo(asset: number, p: number, pose: Pose, skin: boolean, morph: boolean) {
    const key = [asset, p, pose, skin, morph].join();
    const known = solos.get(key);
    if (known) return known;
    const { world } = apps[1];
    const { gltf, clips } = peers[asset];
    const instance = spawnGltfScene(world, gltf);
    const eid = instance.entities[p];
    if (!skin) world.remove(eid, SkinnedMesh);
    if (!morph) world.remove(eid, MorphedMesh);
    const [clip, time] = pose.split(":").map(Number);
    poseGltfScene(world, instance, clips[clip], time);
    const palette = world.resource(SkinPalette);
    const joint =
        world.has(eid, SkinnedMesh) && world.storage(SkinnedMesh).firstJoint.get(eid) * 16;
    const weight = world.has(eid, MorphedMesh) && world.storage(MorphedMesh).firstWeight.get(eid);
    const t = world.get(eid, Transform)!;
    const result = {
        rows: {
            ...(joint !== false && {
                palette: palette.matrices.slice(joint, joint + joints(peers[asset], p) * 16),
            }),
            ...(weight !== false && {
                weights: palette.morph.weights.slice(weight, weight + targets(peers[asset], p)),
            }),
        },
        bounds: sphere(world, eid),
        transform: [...t.translation, ...t.rotation, ...t.scale],
    };
    for (const each of instance.entities) world.destroy(each);
    solos.set(key, result);
    return result;
}

const ORDER = [
    ...[
        "spawn",
        "spawn",
        "spawn",
        "spawn",
        "spawn",
        "destroy",
        "destroy",
        "pose",
        "pose",
        "pose",
        "pose",
        "pose",
    ],
    ...["lead", "lead", "lead", "lead", "lead", "lead", "clear", "clear", "clear"],
    ...["bake", "bake", "release", "frame", "frame", "frame", "frame", "frame"],
    ...["detach", "detach", "attach", "attach", "reserve", "free"],
    ...["snapshot", "snapshot", "restore", "restore", "draw", "draw", "draw", "draw"],
];
const reached: Record<string, number> = {};
const reach = (name: string) => {
    reached[name] = (reached[name] ?? 0) + 1;
};

/** Plays instances of two assets through posing, sharing, baking, detachment and recovery, comparing what
 * each draw reads with what a lone entity in the same state would. */
function play(world: World, seed: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const pick = <T>(list: T[]): T | undefined => list[draw(list.length)];
    const note = (...what: unknown[]) => log.push(`${log.pop()} ${what.join(" ")}`);
    const palette = world.resource(SkinPalette);
    const log: string[] = [];
    const handles: GltfSceneInstance[] = [];
    let live = new Map<number, Instance>();
    /** Bare entities whose ranges hold no pose, by joints or weights. */
    let reserved = new Map<number, { joints: number; weights: number }>();
    const bakes: Bake[] = [];
    const images: {
        world: ReturnType<World["snapshot"]>;
        live: typeof live;
        reserved: typeof reserved;
    }[] = [];
    const deforms = (instance: Instance, p: number) => {
        const { skin, morphReach } = assets[instance.asset].gltf.primitives[p];
        return { skin: skin >= 0, morph: !!morphReach };
    };
    const own = (instance: Instance, pose: Pose) => {
        instance.primitives = instance.primitives.map((primitive, p) => {
            const { skin, morph } = deforms(instance, p);
            return {
                ...primitive,
                ...(skin && { skin: pose }),
                ...(morph && { morph: pose }),
                ...((skin || morph) && { bounds: { pose, skin, morph } }),
            };
        });
    };
    const disown = (instance: Instance) => {
        instance.primitives = instance.primitives.map(() => ({}));
    };
    const followers = (id: number) => [...live.values()].some((instance) => instance.leader === id);
    const refuses = (act: () => void, why: string | undefined) => {
        if (why === undefined) act();
        else {
            expect(act).toThrow(why);
            reach(`refused: ${why}`);
        }
    };

    const events: Record<string, () => void> = {
        spawn() {
            const asset = draw(2);
            const id = handles.push(spawnGltfScene(world, assets[asset].gltf)) - 1;
            note(id, "asset", asset);
            const instance: Instance = {
                asset,
                primitives: assets[asset].gltf.primitives.map(() => ({})),
                placed: "0:0",
            };
            own(instance, "0:0");
            live.set(id, instance);
        },
        destroy() {
            const id = pick([...live.keys()]);
            if (id === undefined) return;
            note(id);
            if (followers(id)) reach("a leader ends");
            for (const eid of handles[id].entities) world.destroy(eid);
            live.delete(id);
        },
        pose() {
            const id = pick([...live.keys()]);
            if (id === undefined) return;
            const instance = live.get(id)!;
            const clip = draw(2);
            const time = TIMES[draw(TIMES.length)];
            poseGltfScene(world, handles[id], assets[instance.asset].clips[clip], time);
            const pose = `${clip}:${time}`;
            note(id, pose);
            instance.placed = pose;
            for (const primitive of instance.primitives) {
                const { skin, morph } = primitive;
                if (skin !== undefined) primitive.skin = pose;
                if (morph !== undefined) primitive.morph = pose;
                if (skin !== undefined || morph !== undefined)
                    primitive.bounds = {
                        pose,
                        skin: skin !== undefined,
                        morph: morph !== undefined,
                    };
            }
            if (instance.leader !== undefined || instance.baked) reach("a sharer is posed");
        },
        lead() {
            const f = pick([...live.keys()]);
            const l = pick(
                [...live.keys()].filter(
                    (id) =>
                        draw(8) === 0 || (id !== f && live.get(id)!.asset === live.get(f!)!.asset),
                ),
            );
            if (f === undefined || l === undefined) return;
            note(f, "behind", l);
            const follower = live.get(f)!;
            const leader = live.get(l)!;
            refuses(
                () => setGltfLeaderPose(world, handles[f], handles[l]),
                follower.asset !== leader.asset
                    ? "same Gltf"
                    : f === l
                      ? "cannot follow itself"
                      : leader.leader !== undefined || leader.baked
                        ? "leader owning its pose"
                        : followers(f)
                          ? "has followers"
                          : undefined,
            );
            if (
                follower.asset !== leader.asset ||
                f === l ||
                leader.leader !== undefined ||
                leader.baked ||
                followers(f)
            )
                return;
            if (follower.baked) reach("a baked instance follows");
            if (follower.leader !== undefined) reach("a follower changes leader");
            disown(follower);
            follower.leader = l;
            follower.baked = undefined;
        },
        clear() {
            const orphans = [...live.keys()].filter((id) => {
                const { leader } = live.get(id)!;
                return leader !== undefined && !live.has(leader);
            });
            const id = pick(orphans.length && draw(2) ? orphans : [...live.keys()]);
            if (id === undefined) return;
            const instance = live.get(id)!;
            note(id);
            clearGltfLeaderPose(world, handles[id]);
            if (instance.leader === undefined) {
                reach("an instance without a leader is cleared");
                return;
            }
            if (!live.has(instance.leader)) reach("an orphan is cleared");
            instance.leader = undefined;
            own(instance, "0:0");
        },
        bake() {
            if (bakes.filter(({ released }) => !released).length > 2) return;
            const asset = draw(2);
            const clip = draw(2);
            note(bakes.length, "of", asset);
            const { gltf, clips } = assets[asset];
            bakes.push({
                asset,
                clip,
                bake: bakeGltfAnimation(world, gltf, clips[clip], 4),
                released: false,
            });
        },
        release() {
            const bake = pick(bakes);
            if (!bake) return;
            note(bakes.indexOf(bake));
            if (bake.released) reach("a bake is released twice");
            releaseGltfBake(world, bake.bake);
            bake.released = true;
        },
        frame() {
            const id = pick([...live.keys()]);
            if (id === undefined) return;
            const b = pick(
                [...bakes.keys()].filter(
                    (b) =>
                        draw(8) === 0 ||
                        (bakes[b].asset === live.get(id)!.asset && !bakes[b].released),
                ),
            );
            if (b === undefined) return;
            const instance = live.get(id)!;
            const { asset, bake, released } = bakes[b];
            const frame = draw(bake.frameCount + 2) - 1;
            note(id, "at", b, frame);
            const why =
                instance.asset !== asset
                    ? "same Gltf"
                    : released
                      ? "is released"
                      : frame < 0 || frame === bake.frameCount
                        ? "out of range"
                        : instance.leader !== undefined
                          ? "refuses a Leader Pose follower"
                          : followers(id)
                            ? "instance with followers"
                            : undefined;
            refuses(() => setGltfBakedFrame(world, handles[id], bake, frame), why);
            if (why) return;
            if (instance.baked && instance.baked.bake !== b) reach("a baked instance changes bake");
            disown(instance);
            instance.baked = { bake: b, frame };
        },
        detach() {
            const id = pick([...live.keys()]);
            if (id === undefined) return;
            const p = draw(live.get(id)!.primitives.length);
            const primitive = live.get(id)!.primitives[p];
            note(id, p);
            if (draw(2)) {
                if (primitive.skin === undefined) return;
                world.remove(handles[id].entities[p], SkinnedMesh);
                if (primitive.morph !== undefined) reach("a morph loses its skin");
                primitive.skin = undefined;
                primitive.bounds = undefined;
            } else {
                if (primitive.morph === undefined) return;
                world.remove(handles[id].entities[p], MorphedMesh);
                if (primitive.skin !== undefined) reach("a skin loses its morph");
                else primitive.bounds = undefined;
                primitive.morph = undefined;
            }
            if (followers(id)) reach("a leader loses a deformation");
        },
        /** Memberships a game takes back read nothing until the next pose. */
        attach() {
            const id = pick(
                [...live].filter(([, i]) => i.leader === undefined && !i.baked).map(([id]) => id),
            );
            if (id === undefined) return;
            const instance = live.get(id)!;
            for (const [p, primitive] of instance.primitives.entries()) {
                const { skin, morph } = deforms(instance, p);
                const eid = handles[id].entities[p];
                const asset = assets[instance.asset];
                if (skin && primitive.skin === undefined)
                    world.add(eid, SkinnedMesh, { jointCount: joints(asset, p) });
                if (morph && primitive.morph === undefined)
                    world.add(eid, MorphedMesh, { weightCount: targets(asset, p) });
            }
            poseGltfScene(world, handles[id], REST, 0);
            instance.placed = "0:0";
            own(instance, "0:0");
        },
        reserve() {
            const count = 1 + draw(70);
            const eid = world.create();
            const skin = draw(2) === 0;
            if (skin) world.add(eid, SkinnedMesh, { jointCount: count });
            else world.add(eid, MorphedMesh, { weightCount: count });
            reserved.set(eid, { joints: skin ? count : 0, weights: skin ? 0 : count });
        },
        free() {
            const eid = pick([...reserved.keys()]);
            if (eid === undefined) return;
            world.destroy(eid);
            reserved.delete(eid);
        },
        snapshot() {
            images.push({
                world: world.snapshot(),
                live: structuredClone(live),
                reserved: structuredClone(reserved),
            });
            if (images.length > 2) images.shift();
        },
        restore() {
            const image = pick(images);
            if (!image) return;
            note(images.indexOf(image));
            world.restore(image.world);
            for (const { baked } of image.live.values())
                if (baked && bakes[baked.bake].released) reach("a released bake is restored");
            for (const id of image.live.keys()) if (!live.has(id)) reach("an instance comes back");
            live = structuredClone(image.live);
            reserved = structuredClone(image.reserved);
        },
        draw() {
            world.step(0);
            for (const [id, instance] of live) {
                const asset = assets[instance.asset];
                for (const [p, primitive] of instance.primitives.entries()) {
                    const eid = handles[id].entities[p];
                    const { skin, morph } = deforms(instance, p);
                    let source: Primitive | undefined = primitive;
                    if (skin || morph) {
                        if (instance.leader !== undefined)
                            source = live.get(instance.leader)?.primitives[p];
                        if (instance.baked) {
                            const { bake, clip, released } = bakes[instance.baked.bake];
                            const pose = `${clip}:${instance.baked.frame / bake.rate}`;
                            source = released
                                ? undefined
                                : {
                                      ...(skin && { skin: pose }),
                                      ...(morph && { morph: pose }),
                                      bounds: { pose, skin, morph },
                                  };
                            reach(released ? "a released bake is drawn" : "a bake is drawn");
                        }
                        if (instance.leader !== undefined)
                            reach(source ? "a follower is drawn" : "an orphan is drawn");
                    }
                    const rows: Rows = {
                        ...(source?.skin !== undefined && {
                            palette: solo(instance.asset, p, source.skin, true, true).rows.palette,
                        }),
                        ...(source?.morph !== undefined && {
                            weights: solo(instance.asset, p, source.morph, true, true).rows.weights,
                        }),
                    };
                    const where = `seed: ${seed} instance ${id} primitive ${p}\n${log.join("\n")}`;
                    expect(drawn(world, eid, joints(asset, p), targets(asset, p)), where).toEqual(
                        rows,
                    );
                    const b = source?.bounds;
                    expect(sphere(world, eid), where).toEqual(
                        b ? solo(instance.asset, p, b.pose, b.skin, b.morph).bounds : [0, 0, 0, -1],
                    );
                    const t = world.get(eid, Transform)!;
                    expect([...t.translation, ...t.rotation, ...t.scale], where).toEqual(
                        solo(instance.asset, p, instance.placed, true, true).transform,
                    );
                }
            }
        },
    };

    /** Every range has one owner, none overlap, and the extent ends at the last. */
    const ranges = (where: string) => {
        for (const [component, first, count, extent] of [
            [SkinnedMesh, "firstJoint", "jointCount", palette.extent],
            [MorphedMesh, "firstWeight", "weightCount", palette.morph.ranges.extent],
        ] as const) {
            const held: [number, number][] = [];
            const firsts = world.fieldStorage(component, first).column;
            const counts = world.fieldStorage(component, count).column;
            for (const eid of world.query([component])) held.push([firsts[eid], counts[eid]]);
            for (const rows of palette.bakes.values()) {
                const n = rows.frameCount * rows[count];
                if (n) held.push([rows[first], n]);
            }
            held.sort((a, b) => a[0] - b[0]);
            let end = 0;
            for (const [start, n] of held) {
                expect(start, `${where} ${first}`).toBeGreaterThanOrEqual(end);
                end = start + n;
            }
            expect(extent, `${where} ${first} extent`).toBe(end);
        }
    };
    const members = (where: string) => {
        for (const [id, instance] of live)
            for (const [p, primitive] of instance.primitives.entries()) {
                const eid = handles[id].entities[p];
                const { skin, morph } = deforms(instance, p);
                expect(
                    [SkinnedMesh, MorphedMesh, LeaderPose, BakedFrame].map((c) =>
                        world.has(eid, c),
                    ),
                    where,
                ).toEqual([
                    primitive.skin !== undefined,
                    primitive.morph !== undefined,
                    (skin || morph) && instance.leader !== undefined,
                    (skin || morph) && instance.baked !== undefined,
                ]);
            }
    };

    for (let step = 0; step < STEPS; step++) {
        const event = step === STEPS - 1 ? "draw" : ORDER[draw(ORDER.length)];
        log.push(event);
        try {
            events[event]();
        } catch (error) {
            if (error instanceof Error && !error.message.includes("seed:"))
                error.message = `seed: ${seed} ${event} after ${log.join(", ")}\n${error.message}`;
            throw error;
        }
        const where = `seed: ${seed} after ${log.join(", ")}`;
        ranges(where);
        members(where);
    }
    for (const { bake } of bakes) releaseGltfBake(world, bake);
}

test("primitives of one source material share one deforming material, so their instances batch", () => {
    const [skinned, morphed, rigid] = assets[0].gltf.primitives.map(({ material }) => material);
    expect(morphed).toBe(skinned);
    expect(rigid).not.toEqual(skinned);
});

test("a morph target that moves no vertex adds nothing to its scene's bounds", async () => {
    const [{ json }] = sources();
    delete json.nodes![0].skin;
    json.nodes![0].weights = [0, 5];
    const { targets } = json.meshes![0].primitives[0];
    targets![1] = { NORMAL: targets![1].NORMAL };
    const { bounds, primitives } = await loadGltfScene(apps[0].world, morphFixtureUrl(json));
    expect(bounds).toEqual({ min: [0, -1, 0], max: [1.5, 1, 0] });
    expect(primitives[0].morphReach![1]).toBe(0);
});

test("a bake of an asset nothing has spawned holds the rows a posed asset's does", async () => {
    const { world } = apps[0];
    world.restore(empty);
    const palette = world.resource(SkinPalette);
    const fresh = await loadGltfScene(world, morphFixtureUrl(sources()[0].json));
    const [before, after] = [fresh, assets[0].gltf].map((gltf) => {
        const bake = bakeGltfAnimation(world, gltf, gltf.animations[0], 4);
        const { firstJoint, firstWeight, ...rows } = [...palette.bakes.values()][0];
        const held = {
            bounds: rows.bounds,
            palette: palette.matrices.slice(
                firstJoint * 16,
                (firstJoint + rows.jointCount * rows.frameCount) * 16,
            ),
            weights: palette.morph.weights.slice(
                firstWeight,
                firstWeight + rows.weightCount * rows.frameCount,
            ),
        };
        releaseGltfBake(world, bake);
        // The next bake takes these ranges, so stale rows would pass for its own.
        palette.matrices.fill(0);
        palette.morph.weights.fill(0);
        return held;
    });
    expect(before).toEqual(after);
});

test("over generated orders of posing, Leader Pose, baking, detachment and recovery, each draw reads the rows and bounds of the state each entity is in", () => {
    const { world } = apps[0];
    world.restore(empty);
    for (let seed = 1; seed <= SEEDS; seed++) {
        play(world, seed);
        world.restore(empty);
        const palette = world.resource(SkinPalette);
        expect(
            [palette.extent, palette.morph.ranges.extent, palette.bakes.size],
            `seed: ${seed}`,
        ).toEqual([0, 0, 0]);
    }
    // Every order named by `reach` was played.
    expect(Object.keys(reached)).toHaveLength(25);
});
