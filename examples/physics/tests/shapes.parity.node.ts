import { expect, setDefaultTimeout, test } from "bun:test";
import { createApp, hashPhysics } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import {
    type Controls,
    changeControl,
    controlValues,
    createScene,
    type Scene,
    scenes,
} from "../src/scenes";
import { ShapesSamplePlugin, shapeScenes } from "../src/shapes";
import { sampleGold } from "./gold";

setDefaultTimeout(TIMEOUT.node);
for (const scene of Object.keys(shapeScenes) as Scene[]) {
    if (scenes[scene].controls)
        test(`${scene} equals every native step through every control`, async () => {
            const gold = sampleGold(
                await Bun.file(new URL(`./${scene}.controls.gold.txt`, import.meta.url)).text(),
            );
            const sequence = (
                await Bun.file(new URL(`./${scene}.controls.txt`, import.meta.url)).text()
            )
                .trim()
                .split("\n")
                .map((line) => {
                    const [step, name, value] = line.split("\t");
                    return { step: Number(step), name: name!, value: Number(value) };
                });
            const values = controlValues(scene);
            const used = new Set<string>();
            let bodies: number[] = [];
            const app = await createApp({
                defaults: false,
                plugins: [ShapesSamplePlugin],
                setup(world) {
                    bodies = createScene(world, scene);
                },
            });
            try {
                expect(gold).toHaveLength(600);
                for (let step = 0; step < gold.length; step++) {
                    for (const change of sequence.filter((change) => change.step === step)) {
                        const controls = scenes[scene].controls as Controls;
                        const row = Object.entries(controls).find(([, row]) =>
                            row.options?.some((option) => option.label === change.name),
                        );
                        const name = row?.[0] ?? change.name;
                        const value =
                            row?.[1].options?.find((option) => option.label === change.name)
                                ?.value ?? change.value;
                        changeControl(app.world, scene, bodies, values, name, value);
                        used.add(name);
                    }
                    app.world.tick();
                    expect(hashPhysics(app.world), `step ${step} hash`).toBe(gold[step]!.hash);
                }
                expect([...used].sort()).toEqual(Object.keys(scenes[scene].controls!).sort());
            } finally {
                app.dispose();
            }
        });
    test(`${scene} equals every native step`, async () => {
        const gold = sampleGold(
            await Bun.file(new URL(`./${scene}.gold.txt`, import.meta.url)).text(),
        );
        expect(gold).toHaveLength(600);
        let _bodies: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [ShapesSamplePlugin],
            setup(world) {
                _bodies = createScene(world, scene);
            },
        });
        try {
            for (const [step, expected] of gold.entries()) {
                app.world.tick();
                expect(hashPhysics(app.world), `step ${step} hash`).toBe(expected.hash);
            }
        } finally {
            app.dispose();
        }
    });
}
