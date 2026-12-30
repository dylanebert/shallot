// Builds dawn.node: Dawn's Node binding at the revision `webgpu` 0.6.2 is built from, with the
// render thread in src/ and the binding fixes in patches/. After native-dawn's MIT build,
// https://github.com/monteslu/native-dawn. Needs CMake, Ninja, Go, Python 3 and a C++20 compiler.
//
//     bun native/dawn/build.ts [--thread-sanitizer]
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const REPOSITORY = "https://dawn.googlesource.com/dawn";
const REVISION = "77f9a9aa5f7180958480de17680c61a84c006842";

// What the addon's targets include, from the pins in Dawn's DEPS. Dawn's own fetch script leaves
// out the last three and takes the test and Windows dependencies.
const DEPENDENCIES = [
    "abseil-cpp",
    "EGL-Registry/src",
    "OpenGL-Registry/src",
    "glslang/src",
    "jinja2",
    "markupsafe",
    "spirv-headers/src",
    "spirv-tools/src",
    "vulkan-headers/src",
    "vulkan-utility-libraries/src",
    "webgpu-headers/src",
    "gpuweb",
    "node-addon-api",
    "node-api-headers",
].map((name) => `third_party/${name}`);

const HERE = import.meta.dir;
const CACHE = join(HERE, ".cache");
const SOURCE = join(CACHE, "source");
const PATCHES = join(HERE, "patches");

const buildDirectory = (threadSanitizer: boolean) =>
    join(CACHE, threadSanitizer ? "build-tsan" : "build");

/** Where a build puts the addon. */
export const addonPath = (threadSanitizer = false) =>
    join(buildDirectory(threadSanitizer), "dawn/dawn.node");

async function run(command: string[], cwd = HERE, env?: Record<string, string>): Promise<string> {
    // git writes its answers to stdout; a build's progress belongs on the terminal.
    const answers = command[0] === "git";
    const child = Bun.spawn(command, {
        cwd,
        env: { ...process.env, ...env },
        stdio: ["ignore", answers ? "pipe" : "inherit", "inherit"],
    });
    const out = answers ? await new Response(child.stdout).text() : "";
    const code = await child.exited;
    if (code !== 0) throw new Error(`${command.join(" ")} exited with ${code}`);
    return out.trim();
}

/** Puts `revision` in the directory's history, fetching nothing when it is already there. */
async function fetchRevision(directory: string, url: string, revision: string): Promise<void> {
    const head = join(directory, ".git/HEAD");
    if (existsSync(head) && readFileSync(head, "utf8").trim() === revision) return;
    mkdirSync(directory, { recursive: true });
    await run(["git", "init", "--quiet"], directory);
    await run(["git", "fetch", "--quiet", "--depth", "1", url, revision], directory);
    await run(["git", "update-ref", "--no-deref", "HEAD", revision], directory);
}

/** Makes the directory hold `tree`, writing only the files that differ from it. */
const checkout = (directory: string, tree: string) =>
    run(["git", "read-tree", "--reset", "-u", tree], directory);

/** The repository and revision Dawn's DEPS pins for `dependency`. */
function pin(deps: string, dependency: string): [url: string, revision: string] {
    const entry = deps.split(`'${dependency}': {`)[1]?.match(/'url': '\{(\w+)\}([^@']+)@(\w+)'/);
    const host = entry && deps.match(new RegExp(`'${entry[1]}': '([^']+)'`))?.[1];
    if (!entry || !host) throw new Error(`Dawn's DEPS no longer pins ${dependency}`);
    return [host + entry[2], entry[3]];
}

/** Fetches the sources and applies the patches, unless the cache already holds that result. */
async function prepareSource(): Promise<void> {
    const patches = readdirSync(PATCHES)
        .sort()
        .map((name) => join(PATCHES, name));
    const wanted = Bun.hash(
        [REVISION, ...DEPENDENCIES, ...patches.map((path) => readFileSync(path, "utf8"))].join(),
    ).toString(16);
    const stamp = join(CACHE, "source.stamp");
    if (existsSync(stamp) && readFileSync(stamp, "utf8") === wanted) return;
    rmSync(stamp, { force: true });

    await fetchRevision(SOURCE, REPOSITORY, REVISION);
    // The patched tree is made beside the files, so that they change once, to their final content.
    // git apply refuses a patch whose target text has moved.
    const index = { GIT_INDEX_FILE: join(CACHE, "patched.index") };
    await run(["git", "read-tree", REVISION], SOURCE, index);
    await run(["git", "apply", "--cached", ...patches], SOURCE, index);
    await checkout(SOURCE, await run(["git", "write-tree"], SOURCE, index));

    const deps = readFileSync(join(SOURCE, "DEPS"), "utf8");
    await Promise.all(
        DEPENDENCIES.map(async (name) => {
            const [url, revision] = pin(deps, name);
            await fetchRevision(join(SOURCE, name), url, revision);
            await checkout(join(SOURCE, name), revision);
        }),
    );
    writeFileSync(stamp, wanted);
}

/** Builds the addon and returns its path. */
export async function buildAddon(threadSanitizer = false): Promise<string> {
    await prepareSource();
    const build = buildDirectory(threadSanitizer);
    const configure = [
        "cmake",
        "--fresh",
        ...["-S", HERE, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"],
        `-DDAWN_SOURCE_DIR=${SOURCE}`,
        `-DDAWN_ENABLE_TSAN=${threadSanitizer ? "ON" : "OFF"}`,
    ];
    // Ninja reconfigures when a CMake file changes, but cannot see these arguments change. A fresh
    // configure also forgets an argument that is no longer passed.
    const configured = join(build, "configured.json");
    const wanted = JSON.stringify(configure);
    if (!existsSync(configured) || readFileSync(configured, "utf8") !== wanted) {
        await run(configure);
        writeFileSync(configured, wanted);
    }
    await run(["cmake", "--build", build, "--target", "dawn_node", "--parallel"]);
    return addonPath(threadSanitizer);
}

if (import.meta.main) console.log(await buildAddon(process.argv.includes("--thread-sanitizer")));
