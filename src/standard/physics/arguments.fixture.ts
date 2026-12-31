import { expect } from "bun:test";

type Path = readonly (string | number)[];

/** The path of each number, boolean and bigint in `value`. */
function leaves(value: unknown, path: Path = []): Path[] {
    if (typeof value === "number" || typeof value === "boolean" || typeof value === "bigint")
        return [path];
    if (value === null || typeof value !== "object" || ArrayBuffer.isView(value)) return [];
    return Object.entries(value).flatMap(([key, item]) => leaves(item, [...path, key]));
}
function at(value: unknown, path: Path): unknown {
    return path.reduce((item, key) => (item as Record<string, unknown>)[key], value);
}
function withLeaf<T>(value: T, path: Path, leaf: unknown): T {
    const out = structuredClone(value);
    (at(out, path.slice(0, -1)) as Record<string, unknown>)[path.at(-1)!] = leaf;
    return out;
}
/** Another value for each leaf. Each number moves by its own amount, so no two leaves cancel out, and a large
 * one, such as a color, stays whole. */
function another<T>(value: T): T {
    let out = structuredClone(value);
    for (const [i, path] of leaves(value).entries()) {
        const leaf = at(value, path);
        out = withLeaf(
            out,
            path,
            typeof leaf === "number"
                ? leaf + (leaf >= 256 ? 1 : 0.125) * (1 + (i % 7))
                : typeof leaf === "bigint"
                  ? leaf ^ (0x100000001n << BigInt(i % 8))
                  : !leaf,
        );
    }
    return out;
}

/**
 * Holds that `run` reads each of its arguments and nothing an earlier call left behind: its result is the same
 * after a call with other arguments, and changes when any one leaf does. `other` gives the values the
 * leaves change to, where the default would be refused. `unread` names the leaves the result may ignore.
 */
export function expectEveryArgument<A extends unknown[]>(
    run: (...args: A) => unknown,
    args: A,
    { other = another(args), unread = [] }: { other?: A; unread?: string[] } = {},
): void {
    const call = (values: A) => structuredClone(run(...structuredClone(values)));
    const expected = call(args);
    call(other);
    expect(call(args), run.name).toEqual(expected);
    const ignored = leaves(args)
        .filter((path) => Bun.deepEquals(call(withLeaf(args, path, at(other, path))), expected))
        .map((path) => path.join("."));
    expect(ignored, run.name).toEqual(unread);
}
