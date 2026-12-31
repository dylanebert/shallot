import { expect, test } from "bun:test";
import { createApp } from "../../engine";
import { RenderTransformHistoryPlugin } from "./global-transform";
import { HistoryOwner, type Paths, playHistory } from "./history-orders.fixture";
import { VisualCorrection } from "./visual-correction";

test("a rendered pose blends the last tick's two samples from enrollment on, and is the placement itself after a cut, a frame's write, a restore or a jump", async () => {
    const paths: Paths = {};
    for (let seed = 0; seed < 300; seed++) {
        const app = await createApp({
            defaults: false,
            plugins: [
                RenderTransformHistoryPlugin,
                {
                    name: "HistoryOrders",
                    components: [HistoryOwner, VisualCorrection],
                    recovery: "stateless",
                },
            ],
        });
        await playHistory(app, seed, 60, paths);
        app.dispose();
    }
    for (const path of ["read a blend", "restore", "jump", "release again"])
        expect(paths[path], path).toBeGreaterThan(200);
});
