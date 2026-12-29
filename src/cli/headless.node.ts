import { expect, setDefaultTimeout, test } from "bun:test";
import { cpSync, mkdtempSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { bunChild } from "../../scripts/bun-child";
import { removeTestDirectory } from "../../scripts/test-directory";

setDefaultTimeout(TIMEOUT.node);
const root = resolve(import.meta.dir, "../..");

function killGame(pid: number | undefined): void {
    if (!pid) return;
    try {
        process.kill(pid, "SIGKILL");
    } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== "ESRCH") throw error;
    }
}

for (const stop of process.platform === "win32" ? ["exit"] : ["exit", "SIGINT", "SIGTERM"]) {
    test(`headless minimal steps unchanged and the CLI forwards ${stop}`, async () => {
        const project = mkdtempSync(join(root, ".headless-"));
        try {
            cpSync(join(root, "examples/minimal/src"), join(project, "src"), { recursive: true });
            writeFileSync(join(project, "bunfig.toml"), 'preload = ["./observe.ts"]\n');
            // Wait for the game to load its engine with the CLI's TypeGPU transform before
            // importing World. Measure the next step without changing the entry or its scheduler.
            writeFileSync(
                join(project, "observe.ts"),
                `
                console.log("game-pid", process.pid);
                globalThis.window = new EventTarget();
                window.addEventListener("shallot:startup", async ({ detail }) => {
                    if (detail.kind !== "app") return;
                    const { World } = await import("../src/engine/ecs/world");
                    const step = World.prototype.step;
                    World.prototype.step = function (delta) {
                        World.prototype.step = step;
                        const before = this.time.elapsed;
                        step.call(this, delta);
                        console.log("stepped", JSON.stringify({
                            before, after: this.time.elapsed, adapter: detail.adapter,
                        }));
                        ${stop === "exit" ? "process.exit(42);" : ""}
                    };
                });
            `,
            );
            const cli = Bun.spawn({
                ...bunChild([join(root, "bin/shallot.ts"), "dev", "--target", "headless", project]),
                stdout: "pipe",
                stderr: "pipe",
            });
            const stderr = new Response(cli.stderr).text();
            let pid: number | undefined;
            let stepped = "";
            let output = "";
            const deadline = setTimeout(() => {
                try {
                    killGame(pid);
                } finally {
                    cli.kill("SIGKILL");
                }
            }, TIMEOUT.node - 1000);
            try {
                for await (const chunk of cli.stdout.pipeThrough(new TextDecoderStream())) {
                    output += chunk;
                    const match = /^game-pid (\d+)$/m.exec(output);
                    if (match) pid = Number(match[1]);
                    const frame = /^stepped (.+)\r?\n/m.exec(output);
                    if (frame) {
                        stepped = frame[1]!;
                        if (stop === "SIGINT" || stop === "SIGTERM") cli.kill(stop);
                        break;
                    }
                }
                const status = await cli.exited;
                if (!stepped) throw new Error(`No step observed: ${await stderr}`);
                const { before, after, adapter } = JSON.parse(stepped);
                expect(after).toBeGreaterThan(before);
                console.info(`Headless minimal ${stop}: ${JSON.stringify(adapter)}`);
                expect(pid).toBeGreaterThan(0);
                expect(() => process.kill(pid!, 0)).toThrow(/ESRCH|no such process/i);
                pid = undefined;
                expect(status).toBe(stop === "exit" ? 42 : stop === "SIGINT" ? 130 : 143);
            } finally {
                clearTimeout(deadline);
                killGame(pid);
                if (cli.exitCode === null && cli.signalCode === null) cli.kill("SIGKILL");
                await cli.exited;
                await stderr;
            }
        } finally {
            removeTestDirectory(project);
        }
    });
}
