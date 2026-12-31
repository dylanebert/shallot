import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { disposeGpuApps, gpuApps } from "../../../scripts/gpu.fixture";
import { probeBuffer, Time } from "../../engine";
import { GlobalTransform } from "../transform";
import { HistoryOwner, type Paths, playHistory } from "./history-orders.fixture";
import {
    attachView,
    BeginFrameSystem,
    Camera,
    globalTransformTable,
    PrepareViewsSystem,
    RenderingPlugin,
    VisualCorrection,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = 20;
const subjects = gpuApps(
    import.meta.path,
    Array.from({ length: SEEDS }, () => ({
        defaults: false,
        plugins: [
            RenderingPlugin,
            {
                name: "HistoryOrders",
                components: [HistoryOwner, VisualCorrection],
                recovery: "stateless" as const,
            },
        ],
    })),
);

const started = gpuApps(import.meta.path, [
    {
        defaults: false,
        plugins: [RenderingPlugin],
        setup(world) {
            for (let eid = world.create(); eid <= 32; eid = world.create())
                if (eid > 30) world.add(eid, GlobalTransform, { translation: [eid, 0, 0] });
        },
    },
]);

const moved = gpuApps(import.meta.path, [
    {
        defaults: false,
        plugins: [
            RenderingPlugin,
            { name: "HistoryOrders", dependencies: [RenderingPlugin], recovery: "stateless" },
        ],
    },
]);

const paths: Paths = {};
// A few seeds a test, so a busy host has the tier's time for each.
test.each([0, 4, 8, 12, 16])(
    "GPU rows and CPU reads draw one pose through every order of ticks, frames, dropped draws, cuts, restores and jumps, from seed %d",
    async (from) => {
        for (let seed = from; seed < from + 4; seed++) {
            const app = subjects()[seed]!;
            const { world } = app;
            const camera = world.create();
            world.add(camera, Camera);
            attachView(world, camera);
            world.gpu.device.pushErrorScope("validation");
            await playHistory(app, seed, 200, paths);
            expect(await world.gpu.device.popErrorScope()).toBeNull();
        }
    },
);

test("those orders reach the rare paths", () => {
    for (const path of ["read a blend", "abort", "restore", "late cut", "spawn a crowd"])
        expect(paths[path], path).toBeGreaterThan(20);
});

test("placements made before the renderer starts are drawn where they stand", async () => {
    const { world } = started()[0];
    const table = globalTransformTable(world);
    const camera = world.create();
    world.add(camera, Camera);
    attachView(world, camera);
    world.step(0);
    const { bytes } = await probeBuffer(world, table.buffer, { size: table.buffer.size });
    const rows = new Float32Array(bytes);
    // Far enough apart that their marks fall in two words.
    for (const eid of [31, 32]) expect(rows[table.rowIndex(eid) * 12]).toBe(eid);
});

test("a dropped draw that also moved placements on either side keeps the tick a moving one is drawn from, and a restore cuts it", async () => {
    const { world } = moved()[0]!;
    const table = globalTransformTable(world);
    const camera = world.create();
    world.add(camera, Camera);
    attachView(world, camera);
    const [before, mover, after] = [0, 0, 0].map(() => {
        const eid = world.create();
        world.add(eid, GlobalTransform);
        return eid;
    }) as [number, number, number];
    const { translation } = world.storage(GlobalTransform);
    world.addSystem(
        {
            group: "fixed",
            update: () => translation.x.set(mover, translation.x.get(mover) + 1),
        },
        "HistoryOrders",
    );
    // Shadow cameras move here, once the frame's samples are staged; one upload spans their rows.
    let dropped = false;
    world.addSystem({
        group: "draw",
        first: true,
        after: [PrepareViewsSystem],
        before: [BeginFrameSystem],
        update() {
            if (dropped) for (const eid of [before, after]) translation.x.set(eid, 1);
        },
    });
    world.addSystem({
        group: "draw",
        last: true,
        update() {
            if (dropped) throw new Error("dropped");
        },
    });
    world.step(1.5 * Time.FIXED_DT);
    world.tick();
    // With nothing staged, this frame would upload no rows either.
    translation.x.set(before, 5);
    dropped = true;
    expect(() => world.step(0)).toThrow("dropped");
    dropped = false;
    world.step(0);
    const { bytes } = await probeBuffer(world, table.buffer, { size: table.buffer.size });
    expect(new Float32Array(bytes)[table.rowIndex(mover) * 12]).toBeCloseTo(1.5, 5);

    // A restore cuts interpolation even where it leaves the placement as it was.
    world.restore(world.snapshot());
    world.step(0);
    const restored = await probeBuffer(world, table.buffer, { size: table.buffer.size });
    expect(new Float32Array(restored.bytes)[table.rowIndex(mover) * 12]).toBe(2);
});

test("cleanup", () => disposeGpuApps(subjects()));
