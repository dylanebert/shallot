import { expect, test } from "bun:test";
import { resolvePlugins } from "./compose";

test("a composition lists each dependency it lacks, by who needs it, and still orders the rest", () => {
    const absent = { name: "absent" };
    const base = { name: "base" };
    const first = { name: "first", dependencies: [absent, base] };
    const second = { name: "second", dependencies: [absent] };
    expect(resolvePlugins([first, second, base, first])).toEqual({
        plugins: [second, base, first],
        missing: [
            { plugin: first, dependency: absent },
            { plugin: second, dependency: absent },
        ],
    });
});
