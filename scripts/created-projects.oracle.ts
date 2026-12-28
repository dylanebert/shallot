// Release check: a project created from the packed package, under a name of its own and with the newest
// dependencies its ranges allow, passes the workflow `create` writes for it. Needs the network.
import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import {
    mkdirSync,
    mkdtempSync,
    readdirSync,
    readFileSync,
    realpathSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { CEILING } from "@dylanebert/shallot/testing";
import { bunChild } from "./bun-child";
import { packCheckout } from "./pack-checkout";
import { removeTestDirectory } from "./test-directory";

// A hang ceiling for one project's whole workflow.
setDefaultTimeout(4 * CEILING.browser);
const ROOT = resolve(import.meta.dir, "..");
// The runner's `matrix.os` for this host. Another host's step is skipped, as on GitHub; that host's run of this
// check covers it.
const OS = { darwin: "macos-15", linux: "ubuntu-latest", win32: "windows-latest" }[
    process.platform as string
]!;

interface Step {
    name?: string;
    if?: string;
    run?: string;
}
interface Workflow {
    jobs: Record<string, { steps: Step[] }>;
}

function runs(step: Step): boolean {
    if (!step.run) return false;
    // Needs root. Without the driver it installs, the Node tier after it finds no adapter and fails.
    if (step.run.includes("apt-get install -y mesa-vulkan-drivers")) return false;
    const condition = /^matrix\.os (==|!=) '([^']+)'$/.exec(step.if ?? "");
    if (step.if && !condition) throw new Error(`unsupported step condition: ${step.if}`);
    return !condition || (condition[1] === "==") === (condition[2] === OS);
}

let scratch: string;
const table: string[] = [];

beforeAll(() => {
    scratch = realpathSync.native(mkdtempSync(join(tmpdir(), "shallot-created-")));
    packCheckout(["--filename", join(scratch, "packed.tgz")]);
    // Creates from the package's own examples, which omit some of the checkout's files.
    const { exitCode, stderr } = Bun.spawnSync(["tar", "-xzf", "packed.tgz"], { cwd: scratch });
    if (exitCode !== 0) throw new Error(stderr.toString());
}, CEILING.startup);
afterAll(() => {
    console.log(table.join("\n"));
    removeTestDirectory(scratch);
}, CEILING.startup);

for (const template of readdirSync(join(ROOT, "examples")))
    test(`a project created from ${template} passes its own workflow`, async () => {
        const project = join(scratch, `my-${template}`);
        const spawn = async (command: { cmd: string[]; argv0?: string }) => {
            const child = Bun.spawn({
                ...command,
                cwd: project,
                env: { ...process.env, CI: "true" },
                stdout: "pipe",
                stderr: "pipe",
            });
            const [out, err, code] = await Promise.all([
                new Response(child.stdout).text(),
                new Response(child.stderr).text(),
                child.exited,
            ]);
            return { code, output: out + err };
        };
        mkdirSync(project);
        const create = await spawn(
            bunChild([
                join(scratch, "package/dist/cli/shallot.js"),
                "create",
                project,
                "--template",
                template,
            ]),
        );
        expect(create.code, create.output).toBe(0);
        const path = join(project, "package.json");
        const manifest = JSON.parse(readFileSync(path, "utf8"));
        manifest.dependencies["@dylanebert/shallot"] = "file:../packed.tgz";
        writeFileSync(path, JSON.stringify(manifest));

        const { jobs } = Bun.YAML.parse(
            readFileSync(join(project, ".github/workflows/test.yml"), "utf8"),
        ) as Workflow;
        const results: string[] = [];
        const failures: string[] = [];
        for (const [job, { steps }] of Object.entries(jobs))
            for (const step of steps.filter(runs)) {
                const start = performance.now();
                const { code, output } = await spawn({
                    cmd: ["bash", "-eo", "pipefail", "-c", step.run!],
                });
                const seconds = ((performance.now() - start) / 1000).toFixed(1);
                if (step.name)
                    results.push(`${step.name} ${code === 0 ? "pass" : "FAIL"} ${seconds} s`);
                if (code === 0) continue;
                failures.push(`${job}: ${step.name ?? step.run!.trim()}\n${output.slice(-4000)}`);
                break;
            }
        table.push(`${template}: ${results.join(", ")}`);
        removeTestDirectory(project);
        expect(failures.join("\n\n")).toBe("");
    });
