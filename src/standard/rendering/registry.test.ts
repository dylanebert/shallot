import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import type { MeshHandle } from "../../core/mesh";
import { World } from "../../engine";
import { type Draw, DrawIndexedIndirect, type DrawIndirectBuffer, Draws } from "./registry";

setDefaultTimeout(TIMEOUT.cheap);

const buffer = (dataType: d.AnyWgslData, usableAsIndirect: boolean) =>
    ({ dataType, usableAsIndirect }) as unknown as DrawIndirectBuffer;
const indirect = buffer(DrawIndexedIndirect, true);
const recipe = (name: string, args = { indirect }): Draw => ({
    name,
    material: { type: 0, material: 0 },
    alphaPipelineKey: 0,
    mesh: 0 as MeshHandle,
    args,
});

const NAMES = ["a", "b", "c", "d", "e", "f"];

test("over generated orders draws are read in registration order, a deleted one returns last under its first id", () => {
    let restored = 0;
    for (let seed = 1; seed <= 20; seed++) {
        let state = seed;
        const draw = (n: number) => {
            state = (Math.imul(state, 1103515245) + 12345) & 0x7fffffff;
            return (state >>> 8) % n;
        };
        const draws = new World().resource(Draws);
        let live = new Map<string, Draw>();
        let ids: string[] = [];
        let image: [ReturnType<typeof draws.snapshot>, Map<string, Draw>, string[]] | undefined;
        for (let step = 0; step < 60; step++) {
            const name = NAMES[draw(NAMES.length)]!;
            const kind = draw(12);
            if (kind < 6) {
                const spec = recipe(name);
                if (!ids.includes(name)) ids.push(name);
                live.set(name, spec);
                expect(draws.register(spec)).toBe(ids.indexOf(name));
            } else if (kind < 10) expect(draws.delete(name)).toBe(live.delete(name));
            else if (kind === 10) image = [draws.snapshot(), new Map(live), [...ids]];
            else if (image && draw(3)) {
                draws.restore(image[0]);
                live = new Map(image[1]);
                ids = [...image[2]];
                restored++;
            } else if (!draw(4)) {
                draws.clear();
                live.clear();
                ids = [];
            }
            const want = [...live.values()];
            const visited: Draw[] = [];
            draws.forEach((spec) => void visited.push(spec));
            const same = (got: Draw[]) =>
                got.length === want.length && got.every((spec, i) => spec === want[i]);
            const right =
                [visited, [...draws], [...draws.values()]].every(same) &&
                draws.size === live.size &&
                NAMES.every(
                    (each) =>
                        draws.get(each) === live.get(each) &&
                        draws.has(each) === live.has(each) &&
                        draws.id(each) === (ids.includes(each) ? ids.indexOf(each) : undefined),
                );
            if (!right) expect([...draws], `seed: ${seed}, step ${step}`).toEqual(want);
            if (!right) throw new Error(`draws are read wrong; seed: ${seed}, step ${step}`);
        }
    }
    expect(restored).toBeGreaterThan(0);
});

test("a draw's buffer must hold indirect records and be usable as one", () => {
    const draws = new World().resource(Draws);
    expect(draws.register(recipe("record"))).toBe(0);
    draws.register(recipe("array", { indirect: buffer(d.arrayOf(DrawIndexedIndirect, 2), true) }));
    for (const wrong of [d.vec4u, d.arrayOf(d.vec4u, 2)])
        expect(() => draws.register(recipe("wrong", { indirect: buffer(wrong, true) }))).toThrow(
            "draw indirect buffer has the wrong DrawIndexedIndirect schema",
        );
    expect(() =>
        draws.register(recipe("wrong", { indirect: buffer(DrawIndexedIndirect, false) })),
    ).toThrow("draw indirect buffer is missing indirect usage");
    expect(draws.size).toBe(2);
});
