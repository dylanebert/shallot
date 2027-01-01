import { expect, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { HANDLE_INDEX_MASK, HandleAllocator } from "./handles";
import { Registry } from "./registry";

const checker = (seed: number, log: string[]) => (what: string, got: unknown, want: unknown) => {
    if (!Bun.deepEquals(got, want))
        expect(got, `${what}; seed ${seed}, after ${log.slice(-16).join(", ")}`).toEqual(want);
};

test("over generated orders, a live handle keeps its own index, a released or cleared one is refused, and a restore replays what followed", () => {
    for (let seed = 1; seed <= 100; seed++) {
        const draw = randomFrom(seed);
        const log: string[] = [];
        const check = checker(seed, log);
        const allocator = new HandleAllocator();
        /** Live handles to their indices; freed indices, the last first to return; generations by index. */
        let model = { live: new Map<number, number>(), free: [] as number[], uses: [] as number[] };
        const images: { image: ReturnType<HandleAllocator["snapshot"]>; model: typeof model }[] =
            [];
        const seen = new Set<number>();
        const free = (handle: number, index: number) => {
            model.live.delete(handle);
            model.free.push(index);
            model.uses[index]!++;
        };
        for (let step = 0; step < 60; step++) {
            const action = draw(12);
            const live = [...model.live];
            if (action < 5) {
                const index = model.free.pop() ?? model.uses.push(0) - 1;
                const handle = allocator.allocate();
                log.push(`allocate ${handle}`);
                check(
                    "a handle is its index and generation",
                    handle,
                    model.uses[index]! * 2 ** 20 + index,
                );
                check("the index is its low bits", handle & HANDLE_INDEX_MASK, index);
                model.live.set(handle, index);
                seen.add(handle);
            } else if (action < 9 && seen.size > 0) {
                const handle = [...seen][draw(seen.size)]!;
                const index = model.live.get(handle);
                log.push(`release ${handle}`);
                check(
                    "only a live handle releases",
                    allocator.release(handle),
                    index !== undefined,
                );
                if (index !== undefined) free(handle, index);
            } else if (action === 9 && draw(3) === 0) {
                log.push("clear");
                allocator.clear();
                // Indices free in their own order.
                for (const [handle, index] of live.sort((a, b) => a[1] - b[1])) free(handle, index);
            } else if (action === 10) {
                log.push("snapshot");
                images.push({ image: allocator.snapshot(), model: structuredClone(model) });
            } else if (action === 11 && images.length > 0) {
                log.push("restore");
                const { image, model: then } = images[draw(images.length)]!;
                allocator.restore(image);
                model = structuredClone(then);
            }
            for (const handle of seen)
                check(
                    `${handle} reads its index while live`,
                    allocator.index(handle),
                    model.live.get(handle),
                );
        }
    }
});

test("over generated orders, a registry keeps each name's first id past overwriting and deletion, and restores both", () => {
    for (let seed = 1; seed <= 100; seed++) {
        const draw = randomFrom(seed);
        const log: string[] = [];
        const check = checker(seed, log);
        const registry = new Registry<{ name: string; version: number }>();
        let names: string[] = [];
        let values = new Map<string, { name: string; version: number }>();
        const images: {
            image: ReturnType<typeof registry.snapshot>;
            names: string[];
            values: typeof values;
        }[] = [];
        for (let step = 0; step < 60; step++) {
            const action = draw(12);
            const name = `n${draw(6)}`;
            if (action < 6) {
                log.push(`register ${name}`);
                if (!names.includes(name)) names.push(name);
                const entry = { name, version: step };
                values.set(name, entry);
                check(
                    "a name registers under its id",
                    registry.register(entry),
                    names.indexOf(name),
                );
            } else if (action < 9) {
                log.push(`delete ${name}`);
                check("only a live entry is deleted", registry.delete(name), values.delete(name));
            } else if (action === 9 && draw(3) === 0) {
                log.push("clear");
                registry.clear();
                names = [];
                values.clear();
            } else if (action === 10) {
                log.push("snapshot");
                images.push({
                    image: registry.snapshot(),
                    names: [...names],
                    values: new Map(values),
                });
            } else if (action === 11 && images.length > 0) {
                log.push("restore");
                const then = images[draw(images.length)]!;
                registry.restore(then.image);
                names = [...then.names];
                values = new Map(then.values);
            }
            for (let i = 0; i < 6; i++) {
                const id = names.indexOf(`n${i}`);
                check("a name has its id", registry.id(`n${i}`), id < 0 ? undefined : id);
                check("and its entry", registry.get(`n${i}`), values.get(`n${i}`));
                check("or none", registry.has(`n${i}`), values.has(`n${i}`));
                check("an id has its name", registry.name(i), names[i]);
            }
            const visited: unknown[] = [];
            registry.forEach((value) => void visited.push(value));
            for (const entries of [visited, [...registry], [...registry.values()]])
                check("live entries are visited as inserted", entries, [...values.values()]);
            check("and counted", registry.size, values.size);
        }
    }
});
