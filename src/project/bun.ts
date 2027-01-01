import { existsSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve, sep } from "node:path";
import type { BunPlugin } from "bun";
import typegpu from "unplugin-typegpu/bun";
import { normalizePath } from "./paths";

const PACKAGE_ROOT = resolve(import.meta.dir, "../..");
const SHALLOT = JSON.parse(readFileSync(join(PACKAGE_ROOT, "package.json"), "utf8"));
const TYPEGPU_RANGE = SHALLOT.peerDependencies.typegpu as string;
const TYPEGPU_INCLUDE =
    /^(?:.*\.(?:[cm]?ts|tsx)|(?:(?!.*[/\\]node_modules[/\\]).*|.*[/\\]node_modules[/\\]@dylanebert[/\\]shallot[/\\]src[/\\].*)\.(?:[cm]?js|jsx))$/;

type Options = { root: string };

function typegpuRootFrom(file: string): string | undefined {
    const normalized = resolve(file);
    const marker = `${sep}node_modules${sep}typegpu${sep}`;
    const markerAt = normalized.lastIndexOf(marker);
    return markerAt < 0 ? undefined : normalized.slice(0, markerAt + marker.length - 1);
}

function nearestPackageRoot(from: string): string {
    let dir = resolve(from);
    while (true) {
        if (existsSync(resolve(dir, "package.json"))) return dir;
        const parent = dirname(dir);
        if (parent === dir) {
            throw new Error(
                `Shallot could not find a package.json at or above the Bun preload root ${from}.`,
            );
        }
        dir = parent;
    }
}

/** The Bun plugin tests and headless games preload: TypeGPU transform plus name-based linked-peer routing. */
export function shallot({ root }: Options): BunPlugin {
    // Bun has no project-root API. The preload supplies its own directory; resolve the package that
    // owns it instead of using cwd, which may be a workspace root.
    const projectRoot = nearestPackageRoot(root);
    let projectTypegpuManifestPath: string | undefined;
    try {
        projectTypegpuManifestPath = Bun.resolveSync("typegpu/package.json", projectRoot);
    } catch {
        // No project copy: let Bun resolve the engine's peer normally.
    }

    let projectTypegpuRoot: string | undefined;
    let projectVersion: string | undefined;
    if (projectTypegpuManifestPath) {
        const manifest = JSON.parse(readFileSync(projectTypegpuManifestPath, "utf8"));
        const version = (projectVersion = manifest.version ?? "<unknown>");
        if (!Bun.semver.satisfies(version, TYPEGPU_RANGE)) {
            throw new Error(
                `Shallot requires TypeGPU ${TYPEGPU_RANGE}, but the project has TypeGPU ${projectVersion} at ${projectTypegpuManifestPath}.`,
            );
        }
        projectTypegpuRoot = dirname(projectTypegpuManifestPath);
    }

    const transform = typegpu({ include: TYPEGPU_INCLUDE });
    return {
        name: "shallot",
        async setup(build) {
            if (projectTypegpuManifestPath && projectTypegpuRoot && projectVersion) {
                let resolving = false;
                // Bun reports linked TypeGPU's internal JS imports as relative paths from their real importer,
                // so redirect those along with the package entrypoints.
                build.onResolve({ filter: /typegpu|\.js$/ }, ({ path, importer }) => {
                    const importerRoot = importer ? typegpuRootFrom(importer) : undefined;
                    if (importerRoot && (path.startsWith("./") || path.startsWith("../"))) {
                        if (importerRoot === projectTypegpuRoot) return;
                        const subpath = normalizePath(relative(importerRoot, resolve(dirname(importer), path)));
                        if (subpath.startsWith("..")) return;
                        const target = resolve(projectTypegpuRoot, subpath);
                        if (!existsSync(target)) {
                            throw new Error(
                                `Shallot's TypeGPU peer ${TYPEGPU_RANGE} cannot resolve ${path} from ${importer} in project TypeGPU ${projectVersion} at ${projectTypegpuManifestPath}.`,
                            );
                        }
                        return { path: target };
                    }

                    if (path === "typegpu" || path.startsWith("typegpu/")) {
                        // Bun asks this plugin again for a file that is not code, such as the manifest.
                        if (resolving) return;
                        resolving = true;
                        try {
                            return { path: Bun.resolveSync(path, projectRoot) };
                        } finally {
                            resolving = false;
                        }
                    }

                    const sourceRoot = typegpuRootFrom(path);
                    if (!sourceRoot || sourceRoot === projectTypegpuRoot) return;
                    const subpath = normalizePath(relative(sourceRoot, resolve(path)));
                    const target = resolve(projectTypegpuRoot, subpath);
                    if (!existsSync(target)) {
                        throw new Error(
                            `Shallot's TypeGPU peer ${TYPEGPU_RANGE} cannot resolve ${subpath} in project TypeGPU ${projectVersion} at ${projectTypegpuManifestPath}.`,
                        );
                    }
                    return { path: target };
                });
            }
            await transform.setup(build);
        },
    };
}
