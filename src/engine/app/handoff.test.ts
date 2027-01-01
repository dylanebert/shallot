import { expect, test } from "bun:test";
import { runApp } from "./index";

test("a HUD system mounts after the loading screen is removed and before the first draw", async () => {
    const events: string[] = [];
    const drawn = Promise.withResolvers<void>();
    const app = await runApp({
        defaults: false,
        plugins: [
            {
                name: "Hud",
                warm() {
                    events.push("warm");
                },
                dispose() {
                    events.push("plugin dispose");
                },
                systems: [
                    {
                        group: "setup",
                        setup(world) {
                            events.push("mount");
                            world.onDispose(() => events.push("HUD cleanup"));
                        },
                    },
                    {
                        group: "draw",
                        update() {
                            events.push("draw");
                            drawn.resolve();
                        },
                    },
                ],
            },
        ],
        loading: {
            show() {
                events.push("show");
                return () => events.push("remove screen");
            },
            update() {},
            complete() {
                events.push("complete");
            },
        },
    });
    await drawn.promise;
    app.dispose();
    app.dispose();
    expect(events).toEqual([
        "show",
        "warm",
        "complete",
        "remove screen",
        "mount",
        "draw",
        "plugin dispose",
        "HUD cleanup",
    ]);
});
