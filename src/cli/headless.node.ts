import { expect, setDefaultTimeout, test } from "bun:test";
import { cpSync, mkdtempSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { bunChild } from "../../scripts/bun-child";
import { removeTestDirectory } from "../../scripts/test-directory";

setDefaultTimeout(TIMEOUT.node);
const root = resolve(import.meta.dir, "../..");
const expiry = TIMEOUT.node - 1000;

// World is imported only once the game has loaded its engine through the CLI's TypeGPU transform.
// The game expires on its own, so a CLI that loses it leaves no process behind.
const observer = (stop: string) => `
setTimeout(() => process.exit(1), ${expiry});
globalThis.window = new EventTarget();
window.addEventListener("shallot:startup", async ({ detail }) => {
    if (detail.kind !== "app") return;
    const { World } = await import("../src/engine/ecs/world");
    const step = World.prototype.step;
    World.prototype.step = function (delta) {
        World.prototype.step = step;
        const before = this.time.elapsed;
        step.call(this, delta);
        const { adapter } = detail;
        console.log("stepped", JSON.stringify({ pid: process.pid, before, after: this.time.elapsed, adapter }));
        ${stop === "exit" ? "process.exit(42);" : ""}
    };
});
`;

const stops = { exit: 42, SIGINT: 130, SIGTERM: 143 } as const;
for (const stop of ["exit", "SIGINT", "SIGTERM"] as const) {
    // On Windows, kill ends the CLI outright, so it never receives a signal to forward.
    if (stop !== "exit" && process.platform === "win32") continue;
    test(`headless minimal steps unchanged and the CLI forwards ${stop}`, async () => {
        const project = mkdtempSync(join(root, ".headless-"));
        try {
            cpSync(join(root, "examples/minimal/src"), join(project, "src"), { recursive: true });
            writeFileSync(join(project, "bunfig.toml"), 'preload = ["./observe.ts"]\n');
            writeFileSync(join(project, "observe.ts"), observer(stop));
            const cli = Bun.spawn({
                ...bunChild([join(root, "bin/shallot.ts"), "dev", "--target", "headless", project]),
                stdout: "pipe",
                stderr: "inherit",
                timeout: expiry,
                killSignal: "SIGKILL",
            });
            let output = "";
            let stepped: string | undefined;
            for await (const chunk of cli.stdout.pipeThrough(new TextDecoderStream())) {
                output += chunk;
                stepped = /^stepped (.+)\r?\n/m.exec(output)?.[1];
                if (stepped) break;
            }
            if (stop !== "exit") cli.kill(stop);
            const status = await cli.exited;
            if (!stepped) throw new Error(`The game exited ${status} before a step`);
            const { pid, before, after, adapter } = JSON.parse(stepped);
            console.info(`Headless minimal ${stop}: ${JSON.stringify(adapter)}`);
            expect(after).toBeGreaterThan(before);
            expect(() => process.kill(pid, 0)).toThrow(/ESRCH|no such process/i);
            expect(status).toBe(stops[stop]);
        } finally {
            removeTestDirectory(project);
        }
    });
}
