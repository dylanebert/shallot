import { expect, setDefaultTimeout, test } from "bun:test";
import { createApp, hashPhysics, StandardPhysicsPlugin } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { BenchmarkSamplePlugin, benchmarkScenes } from "../src/benchmarks";
import { createScene } from "../src/scenes";
import { VillagePlugin } from "../src/village";
import { eventRecord, recordDigest } from "./digest";
import { advanceIteration } from "./iteration";

setDefaultTimeout(TIMEOUT.node);

const STEPS = 30;
// diagnostics/box3d-parity holds every recorded step, and the three absent here: Height Field and Hull
// record only queries, and Large World takes a million bodies.
const scenes = Object.keys(benchmarkScenes).filter(
    (scene) => !["heightField", "hull", "largeWorld"].includes(scene),
) as (keyof typeof benchmarkScenes)[];
for (const scene of [...scenes, "village"] as const)
    test(`${scene} equals its first ${STEPS} native steps`, async () => {
        const gold = (await Bun.file(new URL(`./${scene}.gold.txt`, import.meta.url)).text())
            .split("\n")
            .slice(0, STEPS);
        const app = await createApp({
            defaults: false,
            plugins: [StandardPhysicsPlugin, BenchmarkSamplePlugin, VillagePlugin],
            setup: (world) => void createScene(world, scene),
        });
        try {
            for (const [step, expected] of gold.entries()) {
                advanceIteration(app.world, scene);
                const hash = hashPhysics(app.world);
                // Sensor's record digests its events too, none this early.
                const record =
                    scene === "benchmarkSensor"
                        ? recordDigest(eventRecord(hash, [[], [], [], [], [], []]))
                        : hash.toString(16).padStart(16, "0");
                expect(record, `step ${step}`).toBe(expected.split(" ")[0]!);
            }
        } finally {
            app.dispose();
        }
    });
