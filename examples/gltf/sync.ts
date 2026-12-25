import { createHash } from "node:crypto";
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import manifest from "./assets.json";

export interface AssetFile {
    path: string;
    sha256: string;
}

function verify(file: AssetFile, bytes: Uint8Array): void {
    const actual = createHash("sha256").update(bytes).digest("hex");
    if (actual !== file.sha256)
        throw new Error(
            `${file.path}: SHA-256 mismatch: expected ${file.sha256}, received ${actual}`,
        );
}

/** A server error is the host's and usually passes, so it is asked twice more; any other refusal is final. */
async function download(file: AssetFile, url: URL, delay: number): Promise<Uint8Array> {
    for (let attempt = 1; ; attempt++) {
        const response = await fetch(url);
        if (response.ok) return new Uint8Array(await response.arrayBuffer());
        if (response.status < 500 || attempt === 3)
            throw new Error(`${file.path}: HTTP ${response.status}`);
        await new Promise((resolve) => setTimeout(resolve, attempt * delay));
    }
}

/** Reuses only verified files; a mismatch in cached or fetched bytes fails without replacing the destination. */
export async function syncFiles(
    files: readonly AssetFile[],
    source: URL,
    destination: string,
    delay = 1000,
): Promise<void> {
    const unique = new Map<string, AssetFile>();
    for (const file of files) {
        const previous = unique.get(file.path);
        if (previous && previous.sha256 !== file.sha256)
            throw new Error(`${file.path}: conflicting SHA-256 hashes`);
        unique.set(file.path, file);
    }
    const pending = [...unique.values()];
    let next = 0;
    let failure: { error: unknown } | undefined;
    async function sync(file: AssetFile) {
        const path = join(destination, file.path);
        let bytes: Uint8Array | undefined;
        try {
            bytes = await readFile(path);
        } catch (error) {
            if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
        }
        if (bytes) {
            verify(file, bytes);
            return;
        }
        const url = new URL(file.path, source);
        if (url.protocol === "file:") {
            bytes = await readFile(url);
        } else {
            bytes = await download(file, url, delay);
        }
        verify(file, bytes);
        await mkdir(dirname(path), { recursive: true });
        const partial = `${path}.${process.pid}.part`;
        try {
            await writeFile(partial, bytes);
            await rename(partial, path);
        } finally {
            await rm(partial, { force: true });
        }
    }
    await Promise.all(
        Array.from({ length: Math.min(8, pending.length) }, async () => {
            while (!failure && next < pending.length) {
                try {
                    await sync(pending[next++]);
                } catch (error) {
                    failure ??= { error };
                }
            }
        }),
    );
    if (failure) throw failure.error;
}

if (import.meta.main) {
    await syncFiles(
        manifest.models.flatMap((model) => model.files),
        new URL(`${manifest.commit}/`, manifest.source),
        fileURLToPath(new URL("./public/assets/", import.meta.url)),
    );
}
