import { expect, test } from "bun:test";
import { createApp } from "@dylanebert/shallot";
import { Turn, TurntablePlugin } from "./index";

test("a set speed changes only how far the next steps turn", async () => {
    const app = await createApp({ defaults: false, plugins: [TurntablePlugin] });
    try {
        const turn = app.world.resource(Turn);
        for (let i = 0; i < 10; i++) app.world.step(1 / 60);
        const before = turn.angle;
        turn.speed = 2.4;
        app.world.step(1 / 60);
        expect(turn.angle - before).toBeCloseTo(2.4 / 60, 8);
    } finally {
        app.dispose();
    }
});

test("the turntable's angle advances when the world steps", async () => {
    const app = await createApp({ defaults: false, plugins: [TurntablePlugin] });
    try {
        const turn = app.world.resource(Turn);
        const before = turn.angle;
        app.world.step(1 / 60);
        expect(turn.angle).toBeGreaterThan(before);
    } finally {
        app.dispose();
    }
});
