import { afterAll, afterEach, beforeEach, expect, spyOn, test } from "bun:test";
import {
    existsSync,
    mkdirSync,
    mkdtempSync,
    readdirSync,
    readFileSync,
    rmSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expectError } from "../../scripts/test-console";
import { runCreate } from "./create";
import {
    assertProject,
    assertShipped,
    ENGINE,
    files,
    ROOT,
    TYPESCRIPT_6,
    WRITTEN_FILES,
} from "./create.fixture";

const SCRATCH = mkdtempSync(join(tmpdir(), "shallot-create-"));
const MINIMAL_FILES = [
    "public/fonts/plex/IBMPlexSans-Regular-Latin1.woff2",
    "public/fonts/plex/OFL.txt",
    ".github/workflows/test.yml",
    ".gitignore",
    "AGENTS.md",
    "README.md",
    "bunfig.toml",
    "index.html",
    "package.json",
    "playwright.config.ts",
    "public/icon.svg",
    "public/startup.js",
    "src/main.ts",
    "src/welcome/index.ts",
    "src/welcome/welcome.test.ts",
    "startup.e2e.ts",
    "tests/preload.ts",
    "tsconfig.json",
    "vite.config.ts",
];
const MINIMAL_TEMPLATE_FILES = [
    "public/fonts/plex/IBMPlexSans-Regular-Latin1.woff2",
    "public/fonts/plex/OFL.txt",
    "index.html",
    "playwright.config.ts",
    "public/icon.svg",
    "public/startup.js",
    "src/main.ts",
    "src/welcome/index.ts",
    "src/welcome/welcome.test.ts",
    "startup.e2e.ts",
    "tsconfig.json",
    "vite.config.ts",
];
const FIRST_PERSON_TEMPLATE_FILES = [
    "public/fonts/plex/IBMPlexSans-Regular-Latin1.woff2",
    "public/fonts/plex/OFL.txt",
    "src/touch.css",
    "browser.e2e.ts",
    "index.html",
    "playwright.config.ts",
    "public/icon.svg",
    "public/startup.js",
    "src/app.ts",
    "src/demo.node.ts",
    "src/demo.ts",
    "src/feel.node.ts",
    "src/follow.ts",
    "src/frame.performance.oracle.ts",
    "src/motion.ts",
    "src/player.node.ts",
    "src/touch.node.ts",
    "src/player.ts",
    "src/plugins.test.ts",
    "src/plugins.ts",
    "src/scene.node.ts",
    "tests/ascent.node.ts",
    "tests/browser-install.ts",
    "tests/browser-setup.test.ts",
    "tests/browser-setup.ts",
    "tests/capture-page.ts",
    "tests/controls.e2e.ts",
    "tests/input/input.e2e.ts",
    "tests/input/playwright.config.ts",
    "tests/input/vite.config.ts",
    "tests/stepped.html",
    "tests/touch.html",
    "tests/touch/playwright.config.ts",
    "tests/touch/touch.e2e.ts",
    "tests/touch/vite.config.ts",
    "tsconfig.json",
    "vite.config.ts",
];
const FIRST_PERSON_FILES = [...FIRST_PERSON_TEMPLATE_FILES, ...WRITTEN_FILES];
let log: { mockRestore(): void };
beforeEach(() => {
    log = spyOn(console, "log").mockImplementation(() => {});
});
afterEach(() => log.mockRestore());
afterAll(() => rmSync(SCRATCH, { recursive: true, force: true }));

for (const template of readdirSync(join(ROOT, "examples"))) {
    // Its 800 files take longer to copy than a cheap test may; create.node.ts has it.
    if (template === "physics") continue;
    test(`${template}'s project derives its manifest and workflow from the template and owns the standard favicon`, () =>
        assertShipped(template, join(SCRATCH, `shipped-${template}`)));
}

test("create writes exactly the 19-file minimal project", () => {
    const destination = join(SCRATCH, "minimal");
    expect(runCreate([destination])).toBe(0);
    expect(files(destination).sort()).toEqual([...MINIMAL_FILES].sort());
    assertProject(destination, MINIMAL_TEMPLATE_FILES);
    const workflow = readFileSync(join(destination, ".github/workflows/test.yml"), "utf8");
    expect(workflow).toContain("      - name: typecheck\n        run: |\n          bun check\n");
});

test("generated agent rules equal the skill body without frontmatter", () => {
    const destination = join(SCRATCH, "agent-rules");
    expect(runCreate([destination])).toBe(0);
    const skill = readFileSync(join(ROOT, "src/cli/skill.md"), "utf8");
    const body = skill.split("\n---\n\n")[1];
    expect(body).toBeDefined();
    expect(body).toContain("`bun test` once if the project has `*.test.ts` files");
    expect(readFileSync(join(destination, "AGENTS.md"), "utf8")).toBe(body!);
});

test("create copies each first-person template file unchanged except the project's index.html title", () => {
    const destination = join(SCRATCH, "my-game");
    const templateDir = join(ROOT, "examples/first-person");
    expect(runCreate([destination, "--template", "first-person"])).toBe(0);
    expect(files(destination).sort()).toEqual([...FIRST_PERSON_FILES].sort());
    for (const path of FIRST_PERSON_TEMPLATE_FILES) {
        const original = readFileSync(join(templateDir, path), "utf8");
        expect(readFileSync(join(destination, path), "utf8")).toBe(
            path === "index.html"
                ? original.replace(/<title>.*?<\/title>/s, "<title>my-game</title>")
                : original,
        );
    }
    assertProject(destination, FIRST_PERSON_TEMPLATE_FILES, "first-person");
});

test("create refuses an occupied destination without changing it", () => {
    const destination = join(SCRATCH, "occupied");
    mkdirSync(destination);
    writeFileSync(join(destination, "keep.txt"), "untouched\n");
    expectError(/refusing to create in .*: directory is not empty/);
    expect(runCreate([destination, "--template", "minimal"])).toBe(1);
    expect(files(destination)).toEqual(["keep.txt"]);
    expect(readFileSync(join(destination, "keep.txt"), "utf8")).toBe("untouched\n");
});

test("create declares WebGPU and TypeGPU only when the template imports them", () => {
    const examplesDir = join(SCRATCH, "fixture-examples");
    const templateDir = join(examplesDir, "fixture");
    mkdirSync(join(templateDir, "src"), { recursive: true });
    writeFileSync(
        join(templateDir, "index.html"),
        '<meta name="description" content="Fixture template">\n',
    );
    writeFileSync(
        join(templateDir, "src/fixture.test.ts"),
        'import { setupGlobals } from "@dylanebert/shallot/webgpu";\nconst tgpu = require("typegpu");\nvoid setupGlobals;\nvoid tgpu;\n',
    );
    const destination = join(SCRATCH, "dependency-fixture");
    expect(
        runCreate([destination, "--template", "fixture"], { examplesDir, packageRoot: ROOT }),
    ).toBe(0);
    const manifest = JSON.parse(readFileSync(join(destination, "package.json"), "utf8"));
    expect(manifest.devDependencies.webgpu).toBe(ENGINE.peerDependencies.webgpu);
    expect(manifest.devDependencies.typegpu).toBe(ENGINE.peerDependencies.typegpu);
    const workflow = readFileSync(join(destination, ".github/workflows/test.yml"), "utf8");
    expect(workflow).toContain("  cheap:");
    expect(workflow).not.toContain("  gpu:");
    expect(workflow).not.toContain("  node:");
    expect(workflow).not.toContain("  browser:");
});

test("create declares each package a template imports, Svelte components included, at the engine's range, and checks the components with svelte-check", () => {
    const examplesDir = join(SCRATCH, "svelte-examples");
    const templateDir = join(examplesDir, "svelte");
    const packageRoot = join(SCRATCH, "svelte-engine");
    mkdirSync(join(templateDir, "src"), { recursive: true });
    mkdirSync(packageRoot);
    writeFileSync(
        join(packageRoot, "package.json"),
        JSON.stringify({
            version: ENGINE.version,
            peerDependencies: ENGINE.peerDependencies,
            devDependencies: {
                ...ENGINE.devDependencies,
                svelte: "^5.0.0",
                "@sveltejs/vite-plugin-svelte": "^7.0.0",
                "svelte-check": "^4.0.0",
                unimported: "^1.0.0",
            },
        }),
    );
    writeFileSync(join(templateDir, "index.html"), '<meta name="description" content="Svelte">\n');
    writeFileSync(
        join(templateDir, "vite.config.ts"),
        'import { svelte } from "@sveltejs/vite-plugin-svelte";\nexport default { plugins: [svelte()] };\n',
    );
    writeFileSync(
        join(templateDir, "src/Hud.svelte"),
        '<script lang="ts">\n    import { onMount } from "svelte";\n    onMount(() => {});\n</script>\n',
    );
    const destination = join(SCRATCH, "svelte-project");
    expect(runCreate([destination, "--template", "svelte"], { examplesDir, packageRoot })).toBe(0);
    const manifest = JSON.parse(readFileSync(join(destination, "package.json"), "utf8"));
    expect(manifest.devDependencies.svelte).toBe("^5.0.0");
    expect(manifest.devDependencies["@sveltejs/vite-plugin-svelte"]).toBe("^7.0.0");
    expect(manifest.devDependencies.unimported).toBeUndefined();
    expect(manifest.scripts.typecheck).toBe("svelte-check");
    expect(manifest.devDependencies["svelte-check"]).toBe("^4.0.0");
    expect(manifest.devDependencies.typescript).toBe(TYPESCRIPT_6);
    expect(readFileSync(join(destination, "src/vite-env.d.ts"), "utf8")).toBe(
        '/// <reference types="vite/client" />\n',
    );
    const workflow = readFileSync(join(destination, ".github/workflows/test.yml"), "utf8");
    const cheap = workflow.slice(workflow.indexOf("  cheap:"));
    expect(cheap).toContain(
        "      - name: typecheck\n        run: |\n          bun run typecheck\n",
    );
    expect(cheap).not.toContain("bun test");
});

test("create detects conditional imports in inline module scripts", () => {
    const examplesDir = join(SCRATCH, "html-examples");
    const templateDir = join(examplesDir, "html-import");
    mkdirSync(templateDir, { recursive: true });
    writeFileSync(
        join(templateDir, "index.html"),
        '<meta name="description" content="HTML module import"><script type="module">import "typegpu";</script>',
    );
    const destination = join(SCRATCH, "html-import-project");
    expect(
        runCreate([destination, "--template", "html-import"], { examplesDir, packageRoot: ROOT }),
    ).toBe(0);
    const manifest = JSON.parse(readFileSync(join(destination, "package.json"), "utf8"));
    expect(manifest.devDependencies.typegpu).toBe(ENGINE.peerDependencies.typegpu);
    assertProject(destination, ["index.html"], "html-import");
});

test("create help precedes validation but not the argument separator", () => {
    const log = console.log;
    const output: string[] = [];
    console.log = (...values: unknown[]) => output.push(values.join(" "));
    try {
        for (const flag of ["--help", "-h"]) {
            for (const args of [["--template"], ["a", "b"]]) {
                expect(runCreate([...args, flag])).toBe(0);
                expect(output.join("\n")).toContain("shallot create <name>");
                output.length = 0;
            }
            expectError(/^unknown option: --$/);
            expectError(/^See `shallot create --help`/);
            expect(runCreate(["--", flag])).toBe(1);
            expect(output).toEqual([]);
        }
    } finally {
        console.log = log;
    }
});

test("create help lists the same installed templates and descriptions as an unknown template", () => {
    const log = console.log;
    const error = console.error;
    const help: string[] = [];
    const refusal: string[] = [];
    console.log = (...values: unknown[]) => help.push(values.join(" "));
    console.error = (...values: unknown[]) => refusal.push(values.join(" "));
    try {
        expect(runCreate(["--help"])).toBe(0);
        expect(runCreate([join(SCRATCH, "help-list"), "--template", "missing"])).toBe(1);
    } finally {
        console.log = log;
        console.error = error;
    }
    expect(help.join("\n").split("\n  Templates\n")[1]).toBe(
        refusal.join("\n").split("Installed templates:\n")[1]?.replace(/^ {2}/gm, "    "),
    );
    expect(help.join("\n")).toContain("minimal —");
});

test("an unknown template names installed examples and their descriptions", () => {
    const destination = join(SCRATCH, "unknown-template");
    expect(existsSync(destination)).toBe(false);
    const error = console.error;
    const output: string[] = [];
    console.error = (...values: unknown[]) => output.push(values.join(" "));
    try {
        expect(runCreate([destination, "--template", "missing"])).toBe(1);
    } finally {
        console.error = error;
    }
    expect(existsSync(destination)).toBe(false);
    expect(output.join("\n")).toContain("minimal");
    expect(output.join("\n")).toContain("first-person");
    expect(output.join("\n")).toMatch(/interact.*—.*Aim at objects/);
    expect(output.join("\n")).toMatch(/world-ui.*—.*Follow a courier/);
    expect(output.join("\n")).toMatch(/save-and-load.*—.*Click a cube/);
    expect(output.join("\n")).toMatch(/particles.*—.*GPU-simulated dust motes/);
    expect(output.join("\n")).toMatch(/lit-interior.*—.*Walk a dark room/);
    expect(output.join("\n")).toContain(
        "loading-screen — A game's own title card, held until its intro and minimum dwell end.",
    );
    expect(output.join("\n")).toContain(
        "day-night-cycle — A sky, sun, shadows and haze follow a one-minute day; scrub the hour.",
    );
    expect(output.join("\n")).toContain(
        "embedded-scene — Embed a Shallot scene in an ordinary web page, with loading and rendering contained in its frame.",
    );
    expect(output.join("\n")).toMatch(/first-person.*—.*Climb/i);
});

test("create refuses arguments it cannot use, naming each, and writes nothing", () => {
    const destination = join(SCRATCH, "refused");
    const empty = join(SCRATCH, "no-examples");
    const nowhere = { examplesDir: empty, packageRoot: ROOT };
    for (const [args, message, env] of [
        [[], /^create requires a project name$/],
        [[destination, "extra"], /^unexpected argument: extra$/],
        [[destination, "--force"], /^unknown option: --force$/],
        [[destination, "--template"], /^--template requires an example name$/],
        [[destination, "--template", "-x"], /^--template requires an example name$/],
        [[destination, "--template="], /^--template requires an example name$/],
        [[destination], /^no installed examples found in /, nowhere],
    ] as [string[], RegExp, typeof nowhere?][]) {
        expectError(message);
        expectError(/^See `shallot create --help`/, { optional: true });
        expect(runCreate(args, env)).toBe(1);
    }
    expect(existsSync(destination)).toBe(false);
    writeFileSync(destination, "a file");
    expectError(/^refusing to create in /);
    expect(runCreate([destination])).toBe(1);
    expect(readFileSync(destination, "utf8")).toBe("a file");
});

test("create takes only templates with a page, leaves their output behind and names them by either spelling", () => {
    const examplesDir = join(SCRATCH, "output-examples");
    const template = join(examplesDir, "game");
    for (const path of ["src", "node_modules/x", "dist", "build", ".artifacts"])
        mkdirSync(join(template, path), { recursive: true });
    mkdirSync(join(examplesDir, "not-a-template"));
    writeFileSync(join(template, "index.html"), "<title>Old\nname</title>");
    writeFileSync(join(template, "src/notes.txt"), 'import "typegpu";');
    for (const path of ["node_modules/x/a.ts", "dist/a.js", "build/a", ".artifacts/a"])
        writeFileSync(join(template, path), 'import "webgpu";');
    const destination = join(SCRATCH, "$& game");
    const env = { examplesDir, packageRoot: ROOT };
    expect(runCreate([destination, "--template=game"], env)).toBe(0);
    expect(files(destination).sort()).toEqual(
        ["index.html", "src/notes.txt", ...WRITTEN_FILES].sort(),
    );
    expect(readFileSync(join(destination, "index.html"), "utf8")).toBe("<title>$& game</title>");
    const { devDependencies } = JSON.parse(readFileSync(join(destination, "package.json"), "utf8"));
    expect(devDependencies.typegpu).toBeUndefined();
    expectError(/^unknown template: not-a-template\n\nInstalled templates:$/);
    expectError(/^ {2}game$/);
    expect(runCreate([join(SCRATCH, "x"), "--template", "not-a-template"], env)).toBe(1);
});
