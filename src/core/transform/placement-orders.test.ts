import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { World } from "../../engine/ecs/world";
import {
    claimTransformPose,
    composeGlobalTransform,
    deriveTransforms,
    GlobalTransform,
    releaseTransformPose,
    resetInterpolation,
    Transform,
    TransformPlugin,
    TransformRuntime,
} from "./index";

const FIELDS = ["translation", "rotation", "scale"] as const;
type Pose = Record<(typeof FIELDS)[number], number[]>;
const identity = (): Pose => ({
    translation: [0, 0, 0, 0],
    rotation: [0, 0, 0, 1],
    scale: [1, 1, 1, 0],
});
interface Placed {
    /** What the game wrote, or null once Transform is removed. */
    authored: Pose | null;
    global: Pose;
    /** What a domain publishes in place of derivation. */
    claim: "none" | "pose" | "all";
}

test("over generated orders, each placement is what its author or its claimant last wrote, and a restore brings both back", () => {
    for (let seed = 1; seed <= 40; seed++) {
        const draw = randomFrom(seed);
        const log: string[] = [];
        const world = new World();
        for (const entry of TransformPlugin.components!) world.registry.register(entry);
        world.registerRecovery(
            TransformPlugin.name,
            (TransformPlugin.recovery as (world: World) => { snapshot(): unknown })(world) as never,
        );
        // Marks and claims are words of 32 entities, so those to come span several, in any order.
        const pool = Array.from({ length: 100 }, () => world.create());
        for (let i = 0; i < 24; i++) world.destroy(pool.splice(draw(pool.length), 1)[0]!);
        let model = new Map<number, Placed>();
        let jumped = new Set<number>();
        let image: { world: ReturnType<World["snapshot"]>; model: typeof model } | undefined;
        const source = world.storage(Transform);
        const global = world.storage(GlobalTransform);
        const write = (storage: typeof source | typeof global, eid: number, pose: Pose) => {
            const field = FIELDS[draw(3)]!;
            const value = Array.from({ length: 4 }, () => draw(9) - 4);
            const [x, y, z, w] = value as [number, number, number, number];
            storage[field].set(eid, x, y, z, w);
            pose[field] = value;
            return field;
        };
        const derive = () => {
            deriveTransforms(world);
            for (const { authored, global, claim } of model.values()) {
                if (!authored) continue;
                if (claim === "none") {
                    global.translation = authored.translation;
                    global.rotation = authored.rotation;
                }
                if (claim !== "all") global.scale = authored.scale;
            }
        };
        const release = (eid: number, placed: Placed) => {
            releaseTransformPose(world, eid);
            placed.claim = "none";
        };
        for (let step = 0; step < 80; step++) {
            const action = draw(20);
            const live = [...model];
            const [eid, placed] = live[draw(Math.max(1, live.length))] ?? [0, undefined];
            if (action < 3) {
                const added = world.create();
                log.push(`create ${added}`);
                world.add(added, Transform);
                model.set(added, { authored: identity(), global: identity(), claim: "none" });
            } else if (action < 8 && placed?.authored) {
                log.push(`write ${eid} ${write(source, eid, placed.authored)}`);
            } else if (action < 10 && placed && placed.claim !== "none") {
                const pose = structuredClone(placed.global);
                const field = write(global, eid, pose);
                // A claim on the pose alone leaves scale to derivation.
                if (field === "scale" && placed.claim === "pose")
                    global.scale.set(eid, ...(placed.global.scale as [number, number, number]));
                else placed.global = pose;
                log.push(`publish ${eid} ${field}`);
            } else if (action === 10 && placed?.authored) {
                const scale = draw(2) === 1;
                log.push(`claim ${eid}${scale ? " scale" : ""}`);
                claimTransformPose(world, eid, { scale });
                placed.claim = scale || placed.claim === "all" ? "all" : "pose";
            } else if (action === 11 && placed) {
                log.push(`release ${eid}`);
                release(eid, placed);
            } else if (action === 12 && placed) {
                const all = draw(2) === 1;
                log.push(`${all ? "destroy" : "remove from"} ${eid}`);
                derive();
                release(eid, placed);
                if (all) {
                    world.destroy(eid);
                    model.delete(eid);
                } else {
                    world.remove(eid, Transform);
                    placed.authored = null;
                }
            } else if (action === 13 && placed) {
                log.push(`jump ${eid}`);
                resetInterpolation(world, eid);
                jumped.add(eid);
            } else if (action === 14) {
                log.push("snapshot");
                image = { world: world.snapshot(), model: structuredClone(model) };
            } else if (action === 15 && image) {
                log.push("restore");
                const claimed = live.filter(([, { claim }]) => claim !== "none");
                world.restore(image.world);
                model = structuredClone(image.model);
                // The domain that claimed them lets go, as physics does, and claims its own again.
                for (const [each] of claimed) releaseTransformPose(world, each);
                for (const [each, then] of model) {
                    if (then.claim !== "none")
                        claimTransformPose(world, each, { scale: then.claim === "all" });
                }
                jumped = new Set();
            } else {
                log.push("frame");
                derive();
                world.clearChanges();
            }
            derive();
            const marks = world.resource(TransformRuntime).discontinuities;
            for (const [each, { global: want }] of model) {
                const got = Object.fromEntries(
                    FIELDS.map((field) => [
                        field,
                        [...global[field].column.subarray(each * 4, each * 4 + 4)],
                    ]),
                );
                if (!Bun.deepEquals(got, want))
                    expect(
                        got,
                        `${each}, seed ${seed}, after ${log.slice(-14).join(", ")}`,
                    ).toEqual(want);
            }
            const held = Array.from(marks).flatMap((word, i) =>
                Array.from({ length: 32 }, (_, bit) => bit)
                    .filter((bit) => word & (1 << bit))
                    .map((bit) => i * 32 + bit),
            );
            expect(held, `seed ${seed}, after ${log.slice(-14).join(", ")}`).toEqual(
                [...jumped].sort((a, b) => a - b),
            );
        }
        world.dispose();
    }
});

test("an entity without placement has no interpolation to reset", () => {
    const world = new World();
    world.registry.register(GlobalTransform);
    resetInterpolation(world, world.create());
    expect([...world.resource(TransformRuntime).discontinuities]).toEqual([0]);
    world.dispose();
});

test("a composed placement scales, then turns, then moves, in column order, into the caller's array", () => {
    const world = new World();
    const eid = world.create();
    world.add(eid, GlobalTransform, {
        translation: [5, 6, 7],
        rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2],
        scale: [2, 3, 4],
    });
    const out = new Float32Array(16);
    expect(composeGlobalTransform(world, eid, out)).toBe(out);
    const want = [0, 2, 0, 0, -3, 0, 0, 0, 0, 0, 4, 0, 5, 6, 7, 1];
    for (const [i, value] of want.entries()) expect(out[i]).toBeCloseTo(value, 6);
    world.dispose();
});
