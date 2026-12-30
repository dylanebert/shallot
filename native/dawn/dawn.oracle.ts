// Whether the addon in this directory behaves as `webgpu` 0.6.2 does, inline and with a render
// thread. Each case of dawn.fixture.ts runs in a fresh process per implementation.
//
//     bun test ./native/dawn/dawn.oracle.ts
//     SHALLOT_DAWN_TSAN=1 bun test ./native/dawn/dawn.oracle.ts
//
// The second builds with ThreadSanitizer and runs the cases under Node: macOS refuses the
// sanitizer's runtime in a hardened process, and Bun is one.
import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { join } from "node:path";
import { bunChild } from "../../scripts/bun-child";
import { addonPath, buildAddon } from "./build";

const TSAN = process.env.SHALLOT_DAWN_TSAN === "1";
const FIXTURE = join(import.meta.dir, "dawn.fixture.ts");
const REFERENCE = join(
    import.meta.dir,
    "../../node_modules/webgpu/dist",
    `${process.platform}-${process.platform === "darwin" ? "universal" : process.arch}`,
    "dawn.node",
);

// A hung case is killed first, so its own output reaches the failure.
const CASE_TIMEOUT = TSAN ? 100_000 : 10_000;
setDefaultTimeout(0);

/** How many cases run at once. They share one GPU, so more only makes each slower. */
const SLOTS = 6;
let free = SLOTS;
const waiting: (() => void)[] = [];

async function slot<T>(run: () => Promise<T>): Promise<T> {
    if (free > 0) free--;
    else await new Promise<void>((resolve) => waiting.push(resolve));
    try {
        return await run();
    } finally {
        const next = waiting.shift();
        if (next) next();
        else free++;
    }
}

type Implementation = "reference" | "inline" | "render";

async function sanitizerRuntime(): Promise<string> {
    if (process.platform !== "darwin") throw new Error("Preloading the sanitizer is Mac-only here");
    const query = Bun.spawn(["clang", "-print-file-name=libclang_rt.tsan_osx_dynamic.dylib"]);
    return (await new Response(query.stdout).text()).trim();
}

/** What a case printed, once its process has ended by itself with exit code 0. */
function observe(
    implementation: Implementation,
    name: string,
    host: "bun" | "node" = TSAN && implementation !== "reference" ? "node" : "bun",
): Promise<any> {
    return slot(() => runCase(implementation, name, host));
}

async function runCase(
    implementation: Implementation,
    name: string,
    host: "bun" | "node",
): Promise<any> {
    const addon = implementation === "reference" ? REFERENCE : addonPath(TSAN);
    const args = [FIXTURE, addon, implementation, name];
    const sanitized = TSAN && implementation !== "reference";
    const child = Bun.spawn({
        ...(host === "node" ? { cmd: ["node", ...args] } : bunChild(args)),
        env: {
            ...process.env,
            ...(sanitized ? { DYLD_INSERT_LIBRARIES: await sanitizerRuntime() } : {}),
        },
        stdout: "pipe",
        stderr: "pipe",
        timeout: CASE_TIMEOUT,
    });
    const [out, err, code] = await Promise.all([
        new Response(child.stdout).text(),
        new Response(child.stderr).text(),
        child.exited,
    ]);
    if (code !== 0)
        throw new Error(`${name}, ${implementation}: ${child.signalCode ?? code}\n${out}${err}`);
    const line = out.split("\n").find((each) => each.startsWith("observed "));
    if (!line) throw new Error(`${name}, ${implementation}: observed nothing\n${out}${err}`);
    return JSON.parse(line.slice("observed ".length));
}

/** The observation both modes share, and the reference with them unless it cannot make it. */
async function agreed(name: string, reference = true): Promise<any> {
    const [inline, render, expected] = await Promise.all([
        observe("inline", name),
        observe("render", name),
        reference ? observe("reference", name) : undefined,
    ]);
    if (reference) expect(inline).toEqual(expected);
    expect(render).toEqual(inline);
    return inline;
}

beforeAll(async () => {
    await buildAddon(TSAN);
});

test.concurrent("features, limits and WGSL features are the reference's", async () => {
    const { adapter, device } = await agreed("capabilities");
    expect(adapter.features).toContain("core-features-and-limits");
    expect(device.limits).toContainEqual(["maxStorageBuffersPerShaderStage", 8]);
});

test.concurrent("a drawn texture reads back equal", async () => {
    // A blank or flat image would agree too.
    expect((await agreed("draw")).colors).toBeGreaterThan(1000);
});

test.concurrent("writes below, at and above 4 MiB arrive whole", async () => {
    expect(await agreed("writes")).toEqual({
        4: true,
        4194300: true,
        4194304: true,
        4194308: true,
        16777216: true,
        texture: true,
    });
});

test.concurrent("mapped uploads arrive whole", async () => {
    expect(await agreed("mapped")).toEqual({ created: true, written: true });
});

test.concurrent("errors reach the event, the scope and the pipeline promise with the same message", async () => {
    const { uncaptured, scoped, empty, failed } = await agreed("errors");
    expect(uncaptured[0]).toStartWith("GPUValidationError: Buffer usages must not be 0.");
    expect(scoped).toStartWith("GPUValidationError: Texture size");
    expect(empty).toBeNull();
    expect(failed).toStartWith("validation: [Invalid ShaderModule");
});

test.concurrent("errors reach the event when destroy follows in the same turn", async () => {
    const uncaptured = await agreed("destroyed");
    expect(uncaptured).toHaveLength(2);
    expect(uncaptured[0]).toContain("first");
});

// Alone, because a map that needs no GPU work comes first only while JavaScript turns faster than the
// GPU copies. Beside other cases it once did not.
test.serial("maps, submitted work and pipelines settle in the same order", async () => {
    expect(await agreed("order")).toEqual([
        "idle",
        "first",
        "first",
        "second",
        "second",
        "pipeline 1",
        "done 1",
        "pipeline 2",
        "done 2",
    ]);
});

test.concurrent("a loss dawn::native raises reaches `lost`", async () => {
    const { early, reason, message } = await agreed("lose", false);
    expect({ early, reason }).toEqual({ early: false, reason: "unknown" });
    expect(message).toStartWith("lost by the test");
});

test.concurrent("destroy reaches dawn::native", async () => {
    expect(await agreed("destroy", false)).toEqual({
        before: false,
        after: true,
        reason: "destroyed",
        message: "device was destroyed",
    });
});

// The reference reads a freed instance here and crashes.
test.concurrent("owners collected with work outstanding do not crash", async () => {
    expect(await agreed("collect", false)).toEqual({
        devices: 4,
        mapped: 100,
        collectedEarly: true,
    });
});

test.concurrent("a map answered after its instance is dropped does not crash", async () => {
    expect(await agreed("orphaned", false)).toBe("alive");
});

test.concurrent("an invalid pipeline resolves once its device is destroyed", async () => {
    expect(await agreed("abandoned", false)).toBe("resolved");
});

test.concurrent("replies for a collected device do not crash", async () => {
    expect(await agreed("forgotten", false)).toBe("alive");
});

test.concurrent("process.exit() with every thread busy exits 0", async () => {
    const runs = Array.from({ length: TSAN ? 3 : 10 }, () => agreed("exit", false));
    for (const run of await Promise.all(runs)) expect(run).toBe("exiting");
});

// Alone, because they time an exit. Waiting for either takes 2 s on an M4 Max, and longer on a busy host.
for (const work of ["compiling", "loading", "submitting"]) {
    test.serial(`process.exit() does not wait for ${work}`, async () => {
        const delay = async (implementation: Implementation) => {
            const called = await observe(implementation, work);
            return Date.now() - called;
        };
        const inline = await delay("inline");
        expect(await delay("render")).toBeLessThan(inline + 1000);
    });
}

test.concurrent("a thread that loads the addon again keeps its render thread", async () => {
    expect(await agreed("reload")).toEqual(["opened", "opened"]);
});

// Node reuses a finished worker's napi_env address; Bun does not.
for (const host of TSAN ? (["node"] as const) : (["bun", "node"] as const)) {
    test.concurrent(`a worker after the render thread's own is refused under ${host}`, async () => {
        expect(await observe("inline", "workers", host)).toEqual(Array(6).fill("opened"));
        const stopped = "The render thread stopped with the JavaScript thread it served.";
        expect(await observe("render", "workers", host)).toEqual([
            "opened",
            ...Array(5).fill(stopped),
        ]);
    });
}

test.concurrent("a second GPU cannot ask for the other mode, nor the wire for toggles", async () => {
    const unknown = "Unknown flag thread=other; use thread=inline or thread=render.";
    const other = (has: string, asks: string) =>
        `This process already runs Dawn with thread=${has}, so it cannot create a GPU with thread=${asks}.`;
    expect(await observe("inline", "refuse")).toEqual({
        unknown,
        other: other("inline", "render"),
        again: "accepted",
        toggles: "accepted",
    });
    expect(await observe("render", "refuse")).toEqual({
        unknown,
        other: other("render", "inline"),
        again: "accepted",
        toggles: "enable-dawn-features needs thread=inline.",
    });
});
