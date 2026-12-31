import { expect } from "bun:test";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { runCreate } from "./create";

export const ROOT = resolve(import.meta.dir, "../..");
export const ENGINE = JSON.parse(readFileSync(join(ROOT, "package.json"), "utf8"));
export const TYPESCRIPT_6 = ENGINE.devDependencies["typescript-6"].replace("npm:typescript@", "^");
export const WRITTEN_FILES = [
    ".gitignore",
    ".github/workflows/test.yml",
    "AGENTS.md",
    "README.md",
    "bunfig.toml",
    "package.json",
    "tests/preload.ts",
];
const UNWANTED_FILES = ["CLAUDE.md", ".bun-version", "src/env.d.ts"];

export function files(dir: string, prefix = ""): string[] {
    return readdirSync(join(dir, prefix), { withFileTypes: true }).flatMap((entry) => {
        const path = prefix ? `${prefix}/${entry.name}` : entry.name;
        return entry.isDirectory() ? files(dir, path) : [path];
    });
}

function expectedJobs(templateFiles: string[]): string[] {
    return [
        { name: "cheap", exists: true },
        { name: "gpu", exists: templateFiles.some((file) => /\.gpu\.test\.ts$/.test(file)) },
        { name: "node", exists: templateFiles.some((file) => /\.node\.ts$/.test(file)) },
        { name: "browser", exists: templateFiles.some((file) => /\.e2e\.ts$/.test(file)) },
    ]
        .filter((tier) => tier.exists)
        .map((tier) => tier.name);
}

export function assertProject(
    destination: string,
    templateFiles: string[],
    template = basename(destination),
): void {
    for (const path of UNWANTED_FILES) expect(existsSync(join(destination, path))).toBe(false);

    const workflow = readFileSync(join(destination, ".github/workflows/test.yml"), "utf8");
    const jobs = [...workflow.matchAll(/^ {2}(cheap|gpu|node|browser):$/gm)].map(
        (match) => match[1],
    );
    expect(jobs).toEqual(expectedJobs(templateFiles));
    // macOS and Windows would spend a private repository's included minutes unasked.
    expect([...workflow.matchAll(/^ +os: (.*)$/gm)].map((match) => match[1])).toEqual(
        jobs.map(() => '["ubuntu-latest"]'),
    );

    const manifest = JSON.parse(readFileSync(join(destination, "package.json"), "utf8"));
    expect(manifest.name).toBe(basename(destination));
    expect(manifest.dependencies["@dylanebert/shallot"], `${template}: @dylanebert/shallot`).toBe(
        ENGINE.version,
    );
    expect(manifest.devDependencies["@types/bun"], `${template}: @types/bun`).toBe(
        ENGINE.devDependencies["@types/bun"],
    );
    expect(manifest.devDependencies.playwright, `${template}: playwright`).toBe(
        ENGINE.peerDependencies.playwright,
    );
    expect(manifest.devDependencies.vite, `${template}: vite`).toBe(ENGINE.devDependencies.vite);
    if (template === "physics") {
        expect(manifest.devDependencies.earcut).toBe("3.0.2");
        expect(manifest.devDependencies["@types/earcut"]).toBe(
            ENGINE.devDependencies["@types/earcut"],
        );
    }
    const hasComponents = templateFiles.some((file) => file.endsWith(".svelte"));
    expect(manifest.scripts, `${template}: scripts dev/build/preview/typecheck`).toEqual({
        dev: "vite --host 127.0.0.1",
        build: "vite build",
        preview: "vite preview --host 127.0.0.1",
        ...(hasComponents ? { typecheck: "svelte-check" } : {}),
    });
    expect(readFileSync(join(destination, "bunfig.toml"), "utf8")).toBe(
        '[test]\npreload = ["./tests/preload.ts"]\n',
    );
    expect(readFileSync(join(destination, "tests/preload.ts"), "utf8")).toBe(
        'import { shallot } from "@dylanebert/shallot/bun";\nimport { plugin } from "bun";\n\nplugin(shallot({ root: import.meta.dir }));\n',
    );

    const readme = readFileSync(join(destination, "README.md"), "utf8");
    expect(readme).toContain(
        "`bun run dev`, `bun run preview` and the native shell serve the page with cross-origin isolation.",
    );
    expect(readme).toContain(
        "elsewhere, physics runs single-threaded and logs once naming the missing headers.",
    );
    expect(readme).not.toContain("Create another project");
    expect(readme).not.toContain("publish targets");

    const source = files(destination)
        .filter((file) => /\.(?:[cm]?[jt]sx?|html|svelte)$/.test(file))
        .map((file) => readFileSync(join(destination, file), "utf8"))
        .join("\n");
    expect(manifest.devDependencies.webgpu, `${template}: webgpu`).toBe(
        source.includes("@dylanebert/shallot/webgpu") ||
            source.includes("@dylanebert/shallot/testing/gpu")
            ? ENGINE.peerDependencies.webgpu
            : undefined,
    );
    for (const dependency of ["svelte", "@sveltejs/vite-plugin-svelte", "earcut"]) {
        const imports = [
            ...source.matchAll(
                /(?:\bfrom\s*|\bimport\s*(?:\(\s*)?|\brequire\s*\(\s*)["']([^"'./][^"']*)["']/g,
            ),
        ].some((match) => match[1] === dependency || match[1]?.startsWith(`${dependency}/`));
        expect(manifest.devDependencies[dependency], `${template}: ${dependency}`).toBe(
            imports ? ENGINE.devDependencies[dependency] : undefined,
        );
    }
    expect(manifest.devDependencies["svelte-check"], `${template}: svelte-check`).toBe(
        hasComponents ? ENGINE.devDependencies["svelte-check"] : undefined,
    );
    expect(manifest.devDependencies.typescript, `${template}: typescript`).toBe(
        hasComponents ? TYPESCRIPT_6 : undefined,
    );
    expect(manifest.devDependencies.typegpu, `${template}: typegpu`).toBe(
        /(?:from\s*|import\s*(?:\(\s*)?|require\s*\(\s*)["']typegpu(?:\/[^"']*)?["']/.test(source)
            ? ENGINE.peerDependencies.typegpu
            : undefined,
    );
}

/** The generated workflow parses, and keeps every job and step its text has. */
function assertWorkflow(destination: string): void {
    const source = readFileSync(join(destination, ".github/workflows/test.yml"), "utf8");
    const workflow = Bun.YAML.parse(source) as {
        jobs: Record<string, { steps: { run?: string; uses?: string }[] }>;
    };
    const components = JSON.parse(readFileSync(join(destination, "package.json"), "utf8")).scripts
        .typecheck;
    expect(workflow.jobs.cheap!.steps.map((step) => step.run?.trim())).toContain(
        components ? "bun run typecheck" : "bun check",
    );
    const jobs = [
        ...source
            .split("\njobs:\n")[1]!
            .matchAll(/^ {2}(\w+):\n([\s\S]*?)(?=^ {2}\w+:|(?![\s\S]))/gm),
    ];
    expect(Object.keys(workflow.jobs)).toEqual(jobs.map((job) => job[1]));
    for (const job of jobs) {
        const steps = workflow.jobs[job[1]!]!.steps;
        expect(steps).toHaveLength([...job[2]!.matchAll(/^ {6}- /gm)].length);
        for (const step of steps) {
            expect(typeof (step.run ?? step.uses)).toBe("string");
            if (step.run !== undefined) expect(step.run.trim().length).toBeGreaterThan(0);
        }
    }
}

/** Creates a project from a shipped template and holds it to what every one promises. */
export function assertShipped(template: string, destination: string): void {
    expect(runCreate([destination, "--template", template])).toBe(0);
    assertProject(destination, files(join(ROOT, "examples", template)), template);
    expect(readFileSync(join(destination, "public/icon.svg"))).toEqual(
        readFileSync(join(ROOT, "examples/minimal/public/icon.svg")),
    );
    expect(readFileSync(join(destination, "index.html"), "utf8")).toContain(
        'rel="icon" type="image/svg+xml" href="/icon.svg"',
    );
    assertWorkflow(destination);
}
