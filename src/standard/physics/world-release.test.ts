import { expect, test } from "bun:test";
import { createApp } from "../../engine";
import { StandardPhysicsPlugin } from "./index";
import { kernel } from "./kernel/kernel";
import { physicsState } from "./runtime";
import { worldProfile } from "./world/world";

test("nothing keeps a disposed World, its solver world or its kernel memory", async () => {
    const refs = await (async () => {
        const app = await createApp({
            defaults: false,
            plugins: [StandardPhysicsPlugin],
        });
        app.world.tick();
        const state = physicsState(app.world)!;
        // Reads that keep views of their own.
        worldProfile(state);
        const refs = {
            world: new WeakRef<object>(app.world),
            state: new WeakRef<object>(state),
            memory: new WeakRef<object>(kernel(app.world).memory.buffer),
        };
        await app.dispose();
        return refs;
    })();
    for (let i = 0; i < 20 && Object.values(refs).some((ref) => ref.deref()); i++) {
        await Bun.sleep(0);
        Bun.gc(true);
    }
    expect(
        Object.entries(refs)
            .filter(([, ref]) => ref.deref())
            .map(([name]) => name),
    ).toEqual([]);
});
