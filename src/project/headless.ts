import { plugin } from "bun";
import { shallot } from "./bun";

await plugin(shallot({ root: process.cwd() }));
const { setupGlobals } = await import("@dylanebert/shallot/webgpu");
await setupGlobals();
