import { expect, setDefaultTimeout, test } from "bun:test";
import { createApp, hashPhysics } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { DeterminismPlugin, DeterminismState, determinismScenes } from "../src/determinism";
import { sceneSwitcher } from "../src/sample";
import { sampleGold } from "./gold";

setDefaultTimeout(TIMEOUT.node);
for (const scene of Object.keys(determinismScenes) as (keyof typeof determinismScenes)[]) {
    test(`${scene} equals native steps and sample readouts`, async () => {
        const gold = sampleGold(
            await Bun.file(new URL(`./${scene}.gold.txt`, import.meta.url)).text(),
        );
        const rows = (
            await Bun.file(new URL(`./${scene}.readouts.gold.txt`, import.meta.url)).text()
        )
            .trim()
            .split("\n");
        const app = await createApp({ defaults: false, plugins: [DeterminismPlugin] });
        try {
            sceneSwitcher(app.world)(scene);
            for (const [step, expected] of gold.entries()) {
                app.world.tick();
                expect(hashPhysics(app.world), `step ${step}`).toBe(expected.hash);
                const s = app.world.resource(DeterminismState);
                const hex = (v: number) => v.toString(16).toUpperCase().padStart(8, "0");
                const row = `${s.sleepStep} ${hex(s.hash)}${scene === "querySpawn" ? ` ${s.spawnCount} ${s.hits} ${hex(s.queryHash)}` : ""}`;
                expect(row, `readouts ${step}`).toBe(rows[step]!);
            }
            if (scene === "querySpawn") {
                for (let step = 600; step < 681; step++) app.world.tick();
                const s = app.world.resource(DeterminismState),
                    hex = (v: number) => v.toString(16).toUpperCase().padStart(8, "0");
                expect(
                    `${s.sleepStep} ${hex(s.hash)} ${s.spawnCount} ${s.hits} ${hex(s.queryHash)}\n`,
                ).toBe(
                    await Bun.file(new URL("./querySpawn.sleep.gold.txt", import.meta.url)).text(),
                );
            }
        } finally {
            app.dispose();
        }
    });
}
