import { afterEach, expect, spyOn, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { component, f32, type World } from "../ecs";
import { type App, createApp, type Plugin, setDefaultPlugins } from "./index";

afterEach(() => setDefaultPlugins([]));

/** Where a build is made to fail. The first three are found before any plugin runs. */
const FAULTS = ["cycle", "name", "key", "setup", "initialize", "warm", "complete"];

/** Plays one build of a random composition between two others, against the order, progress and cleanup it owes. */
async function play(seed: number, logged: () => number, paths: Record<string, number>) {
    const draw = randomFrom(seed);
    const fault = draw(3) ? undefined : FAULTS[draw(FAULTS.length)]!;
    paths[fault ?? "built"] = (paths[fault ?? "built"] ?? 0) + 1;
    const events: string[] = [];
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed ${seed}, after ${events.join(", ")}`).toEqual(want);
    };
    const wait = async () => {
        for (let i = draw(4); i > 0; i--) await Promise.resolve();
    };
    const updates: number[] = [];
    /** Progress reported by work that outlived its hook. */
    const stragglers: (() => void)[] = [];

    const count = 1 + draw(5);
    const guilty = draw(count);
    const plugins: Plugin[] = [];
    const broken: string[] = [];
    for (let i = 0; i < count; i++) {
        const name = `p${i}`;
        const hook = (kind: string) => {
            const fails = fault === kind && (i === guilty || (kind === "warm" && draw(3) === 0));
            if (!fails && draw(3) === 0) return undefined;
            return async (_world: World, onProgress?: (progress: number) => void) => {
                const report = () => {
                    for (let i = draw(3); i > 0; i--)
                        onProgress!([0, 0.25, 0.5, 1, 7, -1, Number.NaN][draw(7)]!);
                };
                events.push(`${name} ${kind}`);
                if (draw(3) === 0) stragglers.push(() => onProgress!(draw(2)));
                report();
                await wait();
                report();
                if (fails) throw draw(2) ? new Error(`${name} broke`) : `${name} broke`;
            };
        };
        const disposes = draw(4) > 0;
        if (!disposes) broken.push(name);
        plugins.push({
            name,
            dependencies: plugins.filter(() => draw(4) === 0),
            initialize: hook("initialize"),
            warm: hook("warm"),
            dispose() {
                events.push(`${name} dispose`);
                if (!disposes) throw new Error(`${name} dispose broke`);
            },
        });
    }
    const faulty: Plugin[] = [];
    if (fault === "cycle") {
        const back = { name: "back", dependencies: [] as Plugin[] };
        faulty.push({ name: "loop", dependencies: [back] });
        back.dependencies.push(faulty[0]!);
    }
    if (fault === "name") faulty.push({ name: `p${guilty}` });
    if (fault === "key")
        for (const name of ["left", "right"])
            faulty.push({ name, components: [component("same", { value: f32 })] });

    // A plugin can be a default, chosen, both, or found only as a dependency.
    const defaults = plugins.filter(() => draw(3) === 0);
    const exclude = defaults.filter(() => draw(3) === 0);
    const chosen = plugins.filter((_, i) => i === guilty || draw(2));
    for (let i = chosen.length - 1; i > 0; i--) {
        const other = draw(i + 1);
        [chosen[i], chosen[other]] = [chosen[other]!, chosen[i]!];
    }
    chosen.push(...faulty);
    const skipsDefaults = draw(3) === 0;
    const given = new Set([
        ...(skipsDefaults ? [] : defaults.filter((plugin) => !exclude.includes(plugin))),
        ...chosen,
    ]);
    for (const plugin of given) for (const needed of plugin.dependencies ?? []) given.add(needed);

    const hasError = draw(4) > 0;
    const hasCleanup = draw(4) > 0;
    const screenBreaks = draw(4) === 0;
    const shown: unknown[] = [];
    let world: World | undefined;
    const sibling = (name: string) =>
        createApp({
            defaults: false,
            plugins: [
                {
                    name,
                    async initialize() {
                        events.push(`${name} starts`);
                        await wait();
                        events.push(`${name} ends`);
                    },
                },
            ],
        });
    setDefaultPlugins(defaults);
    const first = sibling("first");
    const building = createApp({
        plugins: chosen,
        defaults: skipsDefaults ? false : undefined,
        exclude,
        setup(built) {
            world = built;
            events.push("setup");
            built.onDispose(() => events.push("world dispose"));
            if (fault === "setup") throw new Error("setup broke");
        },
        loading: {
            show() {
                events.push("show");
                return hasCleanup ? () => void events.push("cleanup") : undefined;
            },
            update: (progress) => void updates.push(progress),
            async complete() {
                events.push("complete");
                await wait();
                if (fault === "complete") throw new Error("outro broke");
            },
            error: hasError
                ? (error) => {
                      events.push("error");
                      shown.push(error);
                      if (screenBreaks) throw new Error("screen broke");
                  }
                : undefined,
        },
    });
    const last = sibling("last");
    const built: App | { failure: unknown } = await building.catch((failure) => ({ failure }));
    const siblings = await Promise.all([first, last]);
    for (const app of siblings) app.dispose();

    const ran = (kind: string) =>
        events
            .filter((name) => /^p\d/.test(name) && name.endsWith(` ${kind}`))
            .map((name) => name.split(" ")[0]!);
    const initialized = ran("initialize");
    const warmed = ran("warm");
    const ready = !["cycle", "name", "key"].includes(fault!);
    const fails = fault !== undefined;
    /** The plugins whose turn came, which disposal undoes: all of them, unless one's setup failed. */
    const disposed = ran("dispose");

    if (!fails) {
        check("a build that succeeds has an app", "world" in built, true);
        check("it is not disposed on its own", disposed, []);
        const app = built as App;
        check("its World is live", [app.world, app.world.disposed], [world, false]);
        check("its last progress is whole", updates.at(-1), 1);
        const seen = updates.length;
        for (const straggler of stragglers) straggler();
        check("nothing moves a screen that is gone", updates.length, seen);
        app.dispose();
        app.dispose();
        disposed.push(...ran("dispose"));
    }
    const order = [...disposed].reverse();
    if (ready && fault !== "setup" && fault !== "initialize")
        check("every plugin chosen or needed is built", [...order].sort(), [
            ...[...given].map(({ name }) => name).sort(),
        ]);
    for (const [i, name] of order.entries())
        for (const needed of plugins.find((plugin) => plugin.name === name)!.dependencies!)
            check(
                `${needed.name} comes before ${name}`,
                order.slice(0, i).includes(needed.name),
                true,
            );
    const has = (kind: "initialize" | "warm") =>
        order.filter((name) => plugins.find((plugin) => plugin.name === name)![kind]);
    check("each initializes in turn", initialized, has("initialize"));
    check(
        "then each warms",
        warmed,
        fault === "setup" || fault === "initialize" ? [] : has("warm"),
    );
    if (given.size === order.length && ![...given].some(({ dependencies }) => dependencies?.length))
        check(
            "free of needs, they keep the order given",
            order,
            [...given].map(({ name }) => name),
        );

    const culprits = [...(fault === "initialize" ? initialized.slice(-1) : warmed)].filter(
        (name) => fault === "initialize" || failures(built).includes(`"${name}" warm`),
    );
    const message =
        fault === "cycle"
            ? "Circular plugin dependency: loop, back"
            : fault === "name"
              ? `plugin "p${guilty}" is listed more than once; give one of them its own name`
              : fault === "key"
                ? 'component "same" is declared by plugin "left" and by another record in plugin "right"; give one of them its own key'
                : fault === "initialize" || fault === "warm"
                  ? culprits
                        .map((name) => `Plugin "${name}" ${fault} threw: ${name} broke`)
                        .join(", ")
                  : `${fault === "setup" ? "setup" : "outro"} broke`;
    if (fails) {
        check("the build fails by what broke", failures(built), message);
        if (fault === "warm" || fault === "initialize")
            check("the guilty plugin is named", culprits.includes(`p${guilty}`), true);
        check(
            "the screen shows that error",
            shown,
            hasError ? [(built as { failure: unknown }).failure] : [],
        );
        check("a World that was made is disposed", world?.disposed ?? true, true);
        const seen = updates.length;
        for (const straggler of stragglers) straggler();
        check("nothing moves a failed screen", updates.length, seen);
    }
    check(
        "the build's own stages run in order",
        events.filter((name) => !name.includes(" ")),
        [
            "show",
            ...(ready ? ["setup"] : []),
            ...(!fails || fault === "complete" ? ["complete"] : []),
            ...(hasCleanup && (!fails || !hasError) ? ["cleanup"] : []),
            ...(fails && hasError ? ["error"] : []),
        ],
    );
    check(
        "disposal ends with the World",
        events.filter((name) => name.endsWith("dispose")),
        [...disposed.map((name) => `${name} dispose`), ...(world ? ["world dispose"] : [])],
    );
    check(
        "a disposal or a screen that throws is logged and skips nothing",
        logged(),
        disposed.filter((name) => broken.includes(name)).length + (screenBreaks ? shown.length : 0),
    );
    check(
        "progress only grows",
        updates,
        [...updates].sort((a, b) => a - b),
    );
    check(
        "within its range",
        updates.every((value) => value >= 0 && value <= 1),
        true,
    );
    // The siblings were queued on either side, so neither overlaps this build.
    check("builds run one at a time", events.slice(0, 2), ["first starts", "first ends"]);
    const end = events.indexOf("last starts");
    check(
        "and the next waits for the end",
        [end > events.indexOf("show"), events[end + 1]],
        [true, "last ends"],
    );
}

const failures = (built: App | { failure: unknown }): string =>
    "failure" in built ? (built.failure as Error).message : "";

test("over generated compositions, a build runs each plugin after what it needs, reports rising progress, and undoes what it started when it fails", async () => {
    const errors = spyOn(console, "error").mockImplementation(() => {});
    const paths: Record<string, number> = {};
    try {
        for (let seed = 1; seed <= 200; seed++) {
            errors.mockClear();
            await play(seed, () => errors.mock.calls.length, paths);
        }
    } finally {
        errors.mockRestore();
    }
    for (const path of ["built", ...FAULTS]) expect(paths[path], path).toBeGreaterThan(3);
});
