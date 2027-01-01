import { afterEach, expect, test } from "bun:test";
import type { GpuLog } from "./log";

const globals = globalThis as { __gpuLog?: GpuLog };
const { log, warn, error } = console;
afterEach(() => {
    Object.assign(console, { log, warn, error });
    Reflect.deleteProperty(globals, "__gpuLog");
});

let copies = 0;
/** A module of its own, as a fresh page has, over a console that keeps what reaches it. */
async function page(capture = true) {
    const module: typeof import("./log") = await import(`./log.ts?${copies++}`);
    const printed: unknown[][] = [];
    for (const level of ["log", "warn", "error"] as const)
        console[level] = (...args: unknown[]) => void printed.push([level, ...args]);
    const captured: GpuLog = { lines: [], errors: [] };
    if (capture) globals.__gpuLog = captured;
    module.captureGpuLog();
    return { ...module, captured, printed };
}
/** A line as TypeGPU prints it: a marked head, two styles, then the values. */
const gpu = (level: "log" | "warn" | "error", head: string, ...values: unknown[]) =>
    console[level](`%c GPU %c ${head}`, "style", "style", ...values);

test("a captured console keeps each GPU line, errors apart, and still prints everything", async () => {
    const { captured, printed, captureGpuLog } = await page();
    captureGpuLog();
    gpu("log", "plain");
    gpu("warn", "value", 3, "text", [1, 2]);
    gpu("error", "broken", { x: 1 });
    console.log("the page's own");
    console.error(new Error("the page's own"));
    expect(captured).toEqual({
        lines: ["plain", "value 3 text [1,2]", 'broken {"x":1}'],
        errors: ['broken {"x":1}'],
    });
    expect(printed.map(([level]) => level)).toEqual(["log", "warn", "error", "log", "error"]);
});

test("without a capture the console is untouched and a drain runs its trigger and finds nothing", async () => {
    const { captured, drainLog } = await page(false);
    const own = console.log;
    let ran = 0;
    expect(await drainLog(() => void ran++)).toEqual([]);
    expect([ran, console.log === own, captured.lines]).toEqual([1, true, []]);
});

test("overlapping drains each trigger after the last one's lines land and get only their own, past one whose trigger throws", async () => {
    const { drainLog } = await page();
    gpu("log", "before");
    const events: string[] = [];
    const drain = (name: string) =>
        drainLog(() => {
            events.push(name);
            setTimeout(() => {
                gpu("log", `${name} 1`);
                gpu("log", `${name} 2`);
            }, 2);
        }).then((lines) => void events.push(...lines));
    const first = drain("a");
    const thrown = drainLog(() => {
        throw new Error("trigger");
    });
    const last = drain("b");
    await expect(thrown).rejects.toThrow("trigger");
    await Promise.all([first, last]);
    expect(events).toEqual(["a", "a 1", "a 2", "b", "b 1", "b 2"]);
});

test("a drain that times out refuses every later one, so its late lines are never taken for theirs", async () => {
    const { drainLog } = await page();
    let ran = 0;
    const silent = drainLog(() => void ran++, 5);
    const queued = drainLog(() => void ran++);
    for (const drain of [silent, queued])
        await expect(drain).rejects.toThrow(
            "drainLog timed out after 5ms; this capture session is poisoned",
        );
    gpu("log", "late");
    await expect(drainLog(() => void ran++)).rejects.toThrow("poisoned");
    expect(ran).toBe(1);
});
