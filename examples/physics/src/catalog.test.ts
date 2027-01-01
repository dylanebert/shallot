import { expect, test } from "bun:test";
import { categories, scenes } from "./scenes";

test("the picker lists every scene exactly once", () => {
    const listed = categories.flatMap(({ scenes }) => scenes.map(({ id }): string => id));
    expect(listed.sort()).toEqual(Object.keys(scenes).sort());
});

test("each category lists its scenes alphabetically, as Box3D's samples app sorts them", () => {
    for (const category of categories) {
        const names = category.scenes.map((scene) => scene.name);
        expect(names, category.name).toEqual([...names].sort((a, b) => a.localeCompare(b)));
    }
});
