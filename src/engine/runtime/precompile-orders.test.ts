import { expect, spyOn, test } from "bun:test";
import { randomFrom } from "../../../scripts/random.fixture";
import { fakeDevice, fakeGpuWorld } from "./device.fixture";
import { PIPELINE_COMPILE_MEASURE_PREFIX, precompile, precompileAll, precompileScope } from "./gpu";

/** What a forcer's compile does: the first three succeed, the next fails only inside a shared batch. */
const KINDS = [
    ...["pipeline", "pipeline", "array", "raw", "flaky"],
    ...["throws", "nothing", "neither", "rejects", "invalid"],
] as const;
type Kind = (typeof KINDS)[number];

/** How each failure reads, by the forcer it must name. */
const FAILURES: Partial<Record<Kind, (label: string) => string>> = {
    throws: (label) =>
        `GPU "${label}" Error: precompile "${label}" failed — its pipeline did not compile`,
    nothing: (label) =>
        `GPU "${label}" Error: precompile "${label}" returned nothing — its pipeline would compile on the first frame instead`,
    neither: (label) =>
        `GPU "${label}" Error: precompile "${label}" returned a value that is neither a pipeline with initAsync nor an array of raw pipelines`,
    rejects: (label) => `GPU "${label}" Error: ${label} rejected`,
    invalid: (label) => `GPU "${label}" GPUValidationError: ${label} is invalid`,
};

interface Forcer {
    label: string;
    kind: Kind;
    after: string[];
    tries: number;
    /** Those of `after` queued before this one's level ran. */
    waits: Set<string>;
    /** Registered from inside this one's first compile. */
    child?: Forcer;
}

class GPUValidationError {
    readonly message: string;
    constructor(message: string) {
        this.message = message;
    }
}

/** Why a forcer's next compile fails, if it does. */
const refusal = ({ kind, label, tries }: Forcer) =>
    kind === "flaky"
        ? tries === 0
            ? FAILURES.rejects!(label)
            : undefined
        : FAILURES[kind]?.(label);

/** What one drain of `queue` should compile and report, in order, what stops it and what it leaves. */
function drain(queue: Forcer[]) {
    let left = queue;
    const reports: string[] = [];
    while (left.length > 0) {
        const level = left.filter(({ after, waits }) => {
            const queued = after.filter((name) => left.some(({ label }) => label === name));
            for (const name of queued) waits.add(name);
            return queued.length === 0;
        });
        // Every member of a level starts, so each registers its child even when another fails.
        const children = level.flatMap((forcer) => (forcer.tries === 0 && forcer.child) || []);
        const batch = level.length > 1;
        const retried = batch && level.some(refusal);
        if (retried) for (const forcer of level) forcer.tries++;
        const ran: Forcer[] = [];
        let failure: string | undefined;
        for (const forcer of level) {
            failure = refusal(forcer);
            forcer.tries++;
            ran.push(forcer);
            if (failure) break;
            if (forcer.kind !== "raw") reports.push(forcer.label);
        }
        left = [...left.filter((forcer) => !ran.includes(forcer)), ...children];
        if (failure) return { left, reports, failure, retried };
    }
    return { left, reports, failure: undefined, retried: false };
}

/** Plays one World's registrations, drains and late compiles against what each should compile, report and refuse. */
async function play(seed: number, paths: Record<string, number>) {
    const draw = randomFrom(seed);
    const log: string[] = [];
    const did = (path: string, detail = "") => {
        paths[path] = (paths[path] ?? 0) + 1;
        log.push(`${path} ${detail}`);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed ${seed}, after ${log.slice(-16).join(", ")}`).toEqual(want);
    };
    const fake = fakeDevice();
    const world = fakeGpuWorld(fake.device);
    const reported: string[] = [];
    world.gpu.precompiled = (label, start, end) => {
        check(`${label} ends no earlier than it starts`, end >= start, true);
        reported.push(label);
    };
    const labels: string[] = [];
    /** Registered and not yet compiled. */
    const pending = new Set<string>();
    const late: { forcer: Forcer; outcome: Promise<string | undefined> }[] = [];
    /** Compiles that ran before what they wait for or, late, beside another. */
    const clashes: string[] = [];
    let drained = false;
    let compiling = 0;

    const make = (nested = false): Forcer => {
        const label = `f${labels.length}`;
        // A label that has compiled, has failed or never was is ignored.
        const after = [...labels.filter(() => draw(4) === 0), ...(draw(4) ? [] : ["absent"])];
        labels.push(label);
        return {
            label,
            kind: KINDS[draw(draw(3) ? 4 : KINDS.length)]!,
            after: draw(6) ? after : [...after, ...after],
            tries: 0,
            waits: new Set(),
            child: !nested && draw(5) === 0 ? make(true) : undefined,
        };
    };
    const register = ({ label, kind, after, child, waits }: Forcer): Promise<void> => {
        let tries = 0;
        pending.add(label);
        const settle = async (error?: Error) => {
            compiling++;
            for (let i = draw(4); i > 0; i--) await Promise.resolve();
            compiling--;
            if (error) throw error;
            pending.delete(label);
        };
        return precompile(
            world,
            label,
            () => {
                const first = tries++ === 0;
                if (drained) clashes.push(...Array(compiling).fill(label));
                else
                    clashes.push(
                        ...[...waits]
                            .filter((name) => pending.has(name))
                            .map((name) => `${label} before ${name}`),
                    );
                if (child && first) {
                    did("registered in a compile");
                    start(child);
                }
                if (kind === "throws") throw new Error("factory");
                if (kind === "nothing") return undefined;
                if (kind === "neither") return {};
                if (kind === "raw") {
                    pending.delete(label);
                    return draw(2) ? [] : [{}, null];
                }
                if (kind === "invalid") fake.raise(new GPUValidationError(`${label} is invalid`));
                const fails = kind === "rejects" || (kind === "flaky" && first);
                const initAsync = () => settle(fails ? new Error(`${label} rejected`) : undefined);
                return kind === "array" ? [{}, { initAsync }] : { initAsync };
            },
            { after },
        );
    };
    const outcome = (work: Promise<void>) =>
        work.then(
            () => undefined,
            (error: Error) => error.message,
        );
    const start = (forcer: Forcer) => {
        const work = outcome(register(forcer));
        if (drained) late.push({ forcer, outcome: work });
    };

    let queue: Forcer[] = [];
    for (let step = 0; step < 14; step++) {
        const action = draw(10);
        if (action === 0 && labels.length > 0) {
            did("duplicate");
            const label = labels[draw(labels.length)]!;
            // A child's label is not taken until its parent compiles.
            const taken = () => precompile(world, label, () => []);
            if (pending.has(label)) expect(taken).toThrow(`duplicate precompile label "${label}"`);
        } else if (drained || action < 7) {
            const forcer = make();
            did(drained ? "late" : "register", `${forcer.label} ${forcer.kind}`);
            start(forcer);
            if (!drained) queue.push(forcer);
        } else {
            reported.length = 0;
            const want = drain(queue);
            did(want.failure ? "refused drain" : "drain");
            if (want.retried) did("batch retried");
            const work = outcome(precompileAll(world));
            // A second call while one runs leaves it to finish.
            if (draw(2)) await precompileAll(world);
            const failure = await work;
            check("each compile runs after what it waits for", clashes, []);
            check("the drain names what failed", failure, want.failure);
            await new Promise((resolve) => setImmediate(resolve));
            check("each asynchronous pipeline is reported once", reported, want.reports);
            check("every error scope is closed", fake.openScopes(), 0);
            queue = want.left;
            pending.clear();
            for (const { label } of queue) pending.add(label);
            drained = !want.failure;
            reported.length = 0;
        }
    }
    const reports: string[] = [];
    // A compile's own registrations join `late` as it runs.
    for (let i = 0; i < late.length; i++) {
        const { forcer, outcome } = late[i]!;
        const failure = refusal(forcer);
        check(`late ${forcer.label} settles as its own compile does`, await outcome, failure);
        if (!failure && forcer.kind !== "raw") reports.push(forcer.label);
        if (failure) did("late failure");
    }
    check("late compiles run one at a time", clashes, []);
    check("late compiles report in order", reported, reports);
    check("every error scope is closed", fake.openScopes(), 0);
    world.dispose();
}

test("over generated orders, each pipeline compiles after what it waits for, reports once and fails by its own name", async () => {
    const paths: Record<string, number> = {};
    for (let seed = 1; seed <= 100; seed++) await play(seed, paths);
    for (const path of [
        ...["registered in a compile", "duplicate", "refused drain", "batch retried", "drain"],
        ...["late", "late failure"],
    ])
        expect(paths[path], path).toBeGreaterThan(20);
});

test("a cycle of pipelines that wait for each other is refused by name", async () => {
    const world = fakeGpuWorld(fakeDevice().device);
    void precompile(world, "free", () => []);
    void precompile(world, "a", () => [], { after: ["b"] });
    void precompile(world, "b", () => [], { after: ["a"] });
    await expect(precompileAll(world)).rejects.toThrow("precompile cycle: a -> b");
    world.dispose();
});

test("labels for factories made more than once are numbered within their World and prefix", () => {
    const worlds = [0, 1].map(() => fakeGpuWorld(fakeDevice().device));
    const take = (world: number, prefix: string) => precompileScope(worlds[world]!, prefix);
    expect([take(0, "a"), take(0, "a"), take(0, "b"), take(1, "a"), take(0, "a")]).toEqual([
        "a",
        "a-2",
        "b",
        "a",
        "a-3",
    ]);
    for (const world of worlds) world.dispose();
});

test("a compiled pipeline is measured under its label, and timing that throws changes nothing", async () => {
    const world = fakeGpuWorld(fakeDevice().device);
    const name = `${PIPELINE_COMPILE_MEASURE_PREFIX}timed`;
    performance.clearMeasures(name);
    void precompile(world, "timed", () => ({ initAsync: async () => {} }));
    void precompile(world, "raw", () => [{}]);
    await precompileAll(world);
    expect(performance.getEntriesByName(name)).toHaveLength(1);
    expect(performance.getEntriesByName(`${PIPELINE_COMPILE_MEASURE_PREFIX}raw`)).toEqual([]);
    const measure = spyOn(performance, "measure").mockImplementation(() => {
        throw new Error("no timing");
    });
    try {
        await precompile(world, "untimed", () => ({ initAsync: async () => {} }));
        expect(measure).toHaveBeenCalledTimes(1);
    } finally {
        measure.mockRestore();
        performance.clearMeasures(name);
        world.dispose();
    }
});
