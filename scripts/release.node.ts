import { expect, setDefaultTimeout, test } from "bun:test";
import {
    chmodSync,
    copyFileSync,
    mkdirSync,
    mkdtempSync,
    readFileSync,
    writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { removeTestDirectory } from "./test-directory";

setDefaultTimeout(TIMEOUT.node);
type Step = { name?: string; if: string; run: string; env: Record<string, string>; uses?: string };
const workflow = Bun.YAML.parse(
    readFileSync(resolve(import.meta.dir, "../.github/workflows/release.yml"), "utf8"),
) as {
    permissions: Record<string, string>;
    jobs: Record<
        string,
        {
            permissions?: Record<string, string>;
            steps: Step[];
            strategy?: { matrix: { runner: string; mode: string[] } };
        }
    >;
};
const step = workflow.jobs.checksums.steps.find((s) => s.name === "Attach archives to release")!;
const matrix = workflow.jobs.build.strategy!.matrix;
for (const [event, runners] of [
    ["push", ["ubuntu-latest", "windows-latest"]],
    ["workflow_dispatch", ["ubuntu-latest", "windows-latest", "macos-15"]],
] as const) {
    test(`${event}: builds system and portable on only the intended hosts`, () => {
        expect(matrix.mode).toEqual(["system", "portable"]);
        const expression = matrix.runner
            .slice(3, -2)
            .replace("github.event_name", JSON.stringify(event));
        expect(new Function("fromJSON", `return (${expression})`)(JSON.parse)).toEqual(runners);
    });
}
const archives = [
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "x86_64-unknown-linux-gnu",
].flatMap((target) =>
    ["portable", "system"].map((mode) => `shallot-native-${target}-${mode}.tar.gz`),
);
const digest = (i: number) => `${i}`.repeat(64);

for (const event of ["push", "workflow_dispatch"]) {
    for (const ref of ["refs/tags/v0.10.4", "refs/heads/main"]) {
        test(`${event} ${ref}: only pushed release tags publish`, () => {
            const expression = step.if
                .replaceAll("github.event_name", JSON.stringify(event))
                .replaceAll("github.ref", JSON.stringify(ref));
            const admitted = new Function("startsWith", `return (${expression})`)(
                (value: string, prefix: string) => value.startsWith(prefix),
            );
            expect(admitted).toBe(event === "push" && ref.startsWith("refs/tags/v"));
        });
    }
}

function run(tag: string, copy: string, exists = false, macUpload = false) {
    const root = mkdtempSync(join(tmpdir(), "shallot-release-"));
    try {
        mkdirSync(join(root, "bin"));
        mkdirSync(join(root, "archives"));
        mkdirSync(join(root, "scripts"));
        copyFileSync(
            join(import.meta.dir, "publish-native-archives.sh"),
            join(root, "scripts/publish-native-archives.sh"),
        );
        for (const archive of macUpload ? archives.slice(0, 2) : archives.slice(2))
            writeFileSync(join(root, "archives", archive), "new build");
        writeFileSync(
            join(root, "assets"),
            archives
                .map((name, i) => `${name}\tsha256:${digest(i)}\n`)
                .slice(macUpload ? 1 : 0)
                .join(""),
        );
        writeFileSync(join(root, "SHA256SUMS"), "checksum");
        writeFileSync(join(root, "changelog"), copy);
        writeFileSync(join(root, "calls"), "");
        writeFileSync(
            join(root, "bin/gh"),
            `#!/bin/bash
set -eu
printf '%s\\n' "$*" >> calls
case "$1 $2" in
 'release view')
   if [ "$#" -gt 3 ]; then /bin/cat assets; fi
   exit ${exists ? 0 : 1} ;;
 'api repos/fixture/release/contents/CHANGELOG.md')
   [[ "$*" == *"ref=${tag}"* ]] || exit 90
   [[ "$*" == *"application/vnd.github.raw+json"* ]] || exit 91
   /bin/cat changelog ;;
 'release create')
   while [ "$#" -gt 0 ]; do
     if [ "$1" = --notes-file ]; then /bin/cp "$2" body; break; fi
     shift
   done ;;
 'release upload')
   case "$4" in
     --clobber) /bin/cp "$5" uploaded-sums ;;
     archives/${archives[0]}) printf '%s\\tsha256:%s\\n' "\${4##*/}" '${digest(0)}' >> assets ;;
     *) exit 93 ;;
   esac ;;
 *) exit 92 ;;
esac
`,
        );
        chmodSync(join(root, "bin/gh"), 0o755);
        const source = macUpload
            ? `bash scripts/publish-native-archives.sh "$RELEASE_TAG" ${archives
                  .slice(0, 2)
                  .map((name) => `archives/${name}`)
                  .join(" ")}`
            : step.run;
        const result = Bun.spawnSync(["/bin/bash", "-e", "-c", source], {
            cwd: root,
            env: {
                PATH: `${root}/bin:/usr/bin:/bin`,
                HOME: root,
                GH_CONFIG_DIR: root,
                XDG_CONFIG_HOME: root,
                GH_TOKEN: "fixture-only",
                GH_REPO: "fixture/release",
                RELEASE_TAG: tag,
            },
            stdout: "pipe",
            stderr: "pipe",
        });
        return {
            code: result.exitCode,
            calls: readFileSync(join(root, "calls"), "utf8"),
            body: Bun.file(join(root, "body")).size ? readFileSync(join(root, "body"), "utf8") : "",
            sums: Bun.file(join(root, "uploaded-sums")).size
                ? readFileSync(join(root, "uploaded-sums"), "utf8")
                : "",
        };
    } finally {
        removeTestDirectory(root);
    }
}

for (const tag of ["v0.10.4", "v0.10.4-next.1"]) {
    test(`${tag}: creation uses only matching tagged copy and preserves classification`, () => {
        const result = run(
            tag,
            `# Changelog\n\n## other\n\nwrong\n\n## ${tag.slice(1)}\n\n### highlights\n\n- selected\n\n## older\n\nwrong\n`,
        );
        expect(result.code).toBe(0);
        expect(result.body.trim()).toBe("### highlights\n\n- selected");
        expect(result.calls.includes("--prerelease")).toBe(tag.includes("-"));
        expect(result.calls).toContain("--verify-tag");
        expect(result.calls).not.toContain("--generate-notes");
        for (const archive of archives.slice(2)) expect(result.calls).toContain(archive);
        expect(result.calls).not.toContain("aarch64-apple-darwin");
    });
}
for (const copy of ["## 0.10.3\nwrong\n", "## 0.10.4\n \n\t\n## older\nwrong\n"]) {
    test(`missing or blank entry refuses writes: ${JSON.stringify(copy)}`, () => {
        const result = run("v0.10.4", copy);
        expect(result.code).not.toBe(0);
        expect(result.calls).not.toMatch(/release (create|upload|edit)/);
    });
}
test("tag rerun keeps all published archives and checksums their remote bytes", () => {
    const result = run("v0.10.4", "", true);
    expect(result.code).toBe(0);
    expect(result.calls).not.toMatch(/release (create|edit)|^api /m);
    const uploads = result.calls
        .trim()
        .split("\n")
        .filter((call) => call.startsWith("release upload"));
    expect(uploads).toHaveLength(1);
    expect(uploads[0]).toMatch(/^release upload v0\.10\.4 --clobber .*\/SHA256SUMS$/);
    expect(result.sums).toBe(archives.map((name, i) => `${digest(i)}  ${name}\n`).join(""));
});
test("Mac retry fills a missing archive and keeps the other five published digests", () => {
    const result = run("v0.10.4", "", true, true);
    expect(result.code).toBe(0);
    expect(result.calls).toContain(`release upload v0.10.4 archives/${archives[0]}`);
    expect(result.calls).not.toContain(`release upload v0.10.4 archives/${archives[1]}`);
    expect(result.sums).toBe(archives.map((name, i) => `${digest(i)}  ${name}\n`).join(""));
});
test("Mac upload refuses to write when the release is missing", () => {
    const result = run("v0.10.4", "", false, true);
    expect(result.code).not.toBe(0);
    expect(result.calls).not.toMatch(/release (create|upload|edit)/);
});
test("release permissions remain scoped and dispatch does not check out publishing code", () => {
    expect(workflow.permissions).toEqual({ contents: "read" });
    expect(workflow.jobs.checksums.permissions).toEqual({ contents: "write" });
    expect(workflow.jobs.build.permissions).toBeUndefined();
    expect(
        workflow.jobs.checksums.steps.find((s) => s.uses?.startsWith("actions/checkout"))?.if,
    ).toBe(step.if);
    expect(step.env.GH_REPO).toBe(`\${{ github.repository }}`);
});
