import { expect, test } from "bun:test";
import { World } from "../../engine";
import { type Hull, Hulls } from "./hull";

test("a hull is taken at its limits and refused past them by name, without taking a handle", () => {
    const world = new World();
    const hulls = world.resource(Hulls);
    const cylinder = { height: 1, radius: 0.4, yOffset: -1, sides: 12 };
    const place = { position: [1, 2, 3], rotation: [0, 0, 0, 1] } as const;
    const box = (transform: object) => ({ halfExtents: [1, 2, 3], transform }) as unknown as Hull;
    const accepted = [
        { cylinder },
        { cylinder: { ...cylinder, sides: 3, yOffset: 0 } },
        { cylinder: { ...cylinder, sides: 32 } },
        { halfExtents: [1, 2, 3] },
        box(place),
        box({ ...place, rotation: [0.5, -0.5, 0.5, -0.5] }),
        { points: new Float32Array(12) },
    ] as Hull[];
    for (const hull of accepted) {
        const handle = hulls.add(Object.assign(hull, { name: "hull" }));
        expect(hulls.get(handle)).toBe(hull);
    }
    const size = hulls.size;
    const bad = 'physics: hull "bad" requires ';
    for (const invalid of [
        ...[0, -1, Number.POSITIVE_INFINITY, Number.NaN].flatMap((value) => [
            { height: value },
            { radius: value },
        ]),
        { yOffset: Number.POSITIVE_INFINITY },
        { sides: 2 },
        { sides: 33 },
        { sides: 3.5 },
    ])
        expect(
            () => hulls.add({ name: "bad", cylinder: { ...cylinder, ...invalid } }),
            JSON.stringify(invalid),
        ).toThrow(
            new Error(
                `${bad}positive finite cylinder height and radius, finite yOffset and integer sides in [3, 32]`,
            ),
        );
    for (const invalid of [
        { position: [Number.POSITIVE_INFINITY, 0, 0] },
        { position: [0, 0, Number.NaN] },
        { rotation: [0, 0, 0, 0] },
        { rotation: [0, 0, 0, 1.001] },
        { rotation: [Number.NaN, 0, 0, 1] },
    ])
        expect(
            () => hulls.add({ ...box({ ...place, ...invalid }), name: "bad" }),
            JSON.stringify(invalid),
        ).toThrow(new Error(`${bad}a finite box transform and normalized rotation`));
    expect(hulls.size).toBe(size);
    world.dispose();
});
