import { expect, test } from "bun:test";
import { expectError } from "../../../scripts/test-console";
import type { World } from "../ecs";
import { fakeDevice, fakeGpuWorld } from "../runtime/device.fixture";
import { runApp } from "./index";

test("runApp logs a system error once, pauses the failed system, and keeps healthy frames running", async () => {
    const cause = new Error("broken");
    let attempts = 0;
    let frames = 0;
    const broken = {
        name: "spawn",
        update() {
            attempts++;
            throw cause;
        },
    };
    const healthy = {
        after: [broken],
        update() {
            frames++;
        },
    };
    expectError(/System "Game\/spawn" threw and is paused until its next reload:/);
    const app = await runApp({
        defaults: false,
        plugins: [{ name: "Game", systems: [broken, healthy] }],
    });
    try {
        const waitFor = async (ready: () => boolean) => {
            while (!ready()) await new Promise((resolve) => setTimeout(resolve, 0));
        };
        await waitFor(() => frames >= 3);
        expect(attempts).toBe(1);
        const before = frames;
        await waitFor(() => frames >= before + 3);
        expect(attempts).toBe(1);
    } finally {
        app.dispose();
    }
});

test("a draw system that throws is logged and paused, and the frame still submits what later ones record", () => {
    const recorded: string[] = [];
    const submitted: string[][] = [];
    const world = fakeGpuWorld(
        fakeDevice({
            createCommandEncoder: () => ({
                insertDebugMarker: (label: string) => recorded.push(label),
                finish: () => recorded.splice(0),
            }),
            queue: { submit: ([commands]: string[][]) => submitted.push(commands!) },
        }).device,
    );
    let attempts = 0;
    const record = (world: World, label: string) => world.frameEncoder()!.insertDebugMarker(label);
    const broken = {
        name: "broken",
        group: "draw" as const,
        update(world: World) {
            attempts++;
            record(world, "broken");
            throw new Error("broken draw");
        },
    };
    world.addSystem(broken, "Game");
    world.addSystem(
        { group: "draw", after: [broken], update: (world) => record(world, "healthy") },
        "Game",
    );
    world.logAndPauseSystemErrors();
    expectError(/System "Game\/broken" threw and is paused until its next reload:/);
    world.step(0);
    world.step(0);
    expect(attempts).toBe(1);
    expect(submitted).toEqual([["broken", "healthy"], ["healthy"]]);
    world.dispose();
});
