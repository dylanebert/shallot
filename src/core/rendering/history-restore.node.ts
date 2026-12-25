import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { createApp, Time } from "../../engine";
import { Transform } from "../transform";
import {
    RenderTransformHistory,
    RenderTransformHistoryPlugin,
    readRenderGlobalTransform,
    retainRenderTransformHistory,
} from "./global-transform";

setDefaultTimeout(TIMEOUT.node);

test("restoring placement discards render samples, not presentation enrollment", async () => {
    const eids: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [
            RenderTransformHistoryPlugin,
            {
                name: "HistoryRestoreMotion",
                recovery: () => ({ snapshot: () => undefined, restore() {} }),
                systems: [
                    {
                        group: "fixed",
                        update(w) {
                            const x = w.storage(Transform).translation.x;
                            for (const eid of eids) x.set(eid, (w.time.fixedTick - 1) * 10);
                        },
                    },
                ],
            },
        ],
    });
    const w = app.world;
    try {
        const marked = w.create();
        const leased = w.create();
        eids.push(marked, leased);
        for (const eid of eids) w.add(eid, Transform);
        w.tick();
        const snapshot = w.snapshot();
        const release = retainRenderTransformHistory(w, leased);
        w.add(marked, RenderTransformHistory);
        const pose = new Float32Array(12);
        const drawn = (eid: number) => {
            readRenderGlobalTransform(w, eid, pose);
            return pose[0];
        };
        w.step(Time.FIXED_DT * 2.5);
        for (const eid of eids) expect(drawn(eid)).toBeCloseTo(15);
        w.restore(snapshot);
        expect(drawn(marked)).toBe(0);
        expect(w.has(marked, RenderTransformHistory)).toBe(true);
        w.step(Time.FIXED_DT * 2);
        // Read the leased pose only after capture so the read cannot re-enroll it in time.
        for (const eid of eids) expect(drawn(eid)).toBeCloseTo(15);
        release();
    } finally {
        app.dispose();
    }
});
