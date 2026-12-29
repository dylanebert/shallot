import { runtime } from "#platform";

export type Runtime = "web" | "headless";
/** The execution environment: headless under Bun, web otherwise (including Node). */
export const Runtime: Runtime = runtime;

/** Monotonic high-resolution timestamp in milliseconds (`performance.now`). */
export const now = (): number => performance.now();

export { readBinary, readFile, requestFrame } from "#platform";
