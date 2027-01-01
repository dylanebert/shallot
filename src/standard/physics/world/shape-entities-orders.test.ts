import { expect, test } from "bun:test";
import { randomFrom } from "../../../../scripts/random.fixture";
import type { EntityRef } from "../../../engine";
import {
    bindShapeEntity,
    clearShapeEntities,
    createShapeEntities,
    liveShapeEntity,
    liveShapeGeneration,
    pruneShapeEntities,
    retireShapeEntity,
    type ShapeEntity,
    shapeEntityAt,
} from "./shape-entities";

type Binding = ShapeEntity & { generation: number };

test("over generated orders, a slot names its live binding, and each retired one until its events are read", () => {
    const slots = [0, 1, 63, 64, 300];
    const seen = { rebound: 0, displaced: 0, retired: 0, ignored: 0, foundRetired: 0 };
    for (let seed = 0; seed < 60; seed++) {
        const random = randomFrom(seed);
        const entities = createShapeEntities();
        const live = new Map<number, Binding>();
        let retired: (Binding & { slot: number })[] = [];
        let next = 1;
        for (let step = 0; step < 40; step++) {
            const slot = slots[random(slots.length)]!;
            const generation = random(3);
            const current = live.get(slot);
            const op = random(20);
            if (op < 10) {
                const shape = next++ as EntityRef;
                const body = next++ as EntityRef;
                bindShapeEntity(entities, slot, generation, shape, body);
                if (current?.generation === generation) seen.rebound++;
                else if (current) {
                    retired.push({ slot, ...current });
                    seen.displaced++;
                }
                live.set(slot, { generation, shape, body });
            } else if (op < 17) {
                retireShapeEntity(entities, slot, generation);
                if (current?.generation === generation) {
                    retired.push({ slot, ...current });
                    live.delete(slot);
                    seen.retired++;
                } else seen.ignored++;
            } else if (op < 19) {
                pruneShapeEntities(entities);
                retired = [];
            } else {
                clearShapeEntities(entities);
                live.clear();
                retired = [];
            }
            for (const at of [-1, ...slots, 5000]) {
                const out: ShapeEntity = { shape: 0 as EntityRef, body: 0 as EntityRef };
                const expected = live.get(at);
                expect(liveShapeGeneration(entities, at)).toBe(expected?.generation ?? -1);
                expect(liveShapeEntity(entities, at, out)).toBe(expected !== undefined);
                if (expected) expect(out).toEqual({ shape: expected.shape, body: expected.body });
                for (let g = 0; g < 3; g++) {
                    const old = retired.findLast((r) => r.slot === at && r.generation === g);
                    const named = expected?.generation === g ? expected : old;
                    if (named === old && old) seen.foundRetired++;
                    expect(shapeEntityAt(entities, at, g, out)).toBe(named !== undefined);
                    if (named) expect(out).toEqual({ shape: named.shape, body: named.body });
                }
            }
        }
    }
    for (const [path, count] of Object.entries(seen)) expect(count, path).toBeGreaterThan(50);
});
