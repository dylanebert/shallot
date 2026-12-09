import { setDefaultTimeout, test } from "bun:test";

import { TIMEOUT } from "@dylanebert/shallot/testing";

setDefaultTimeout(TIMEOUT.node);

import { existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { gunzipSync } from "node:zlib";
import { removeTestDirectory } from "./test-directory";

test("the packed package passes size, publint and declaration checks", () => {
    // Sized to red on a 1 MB leak, such as physics oracle fixtures or build output, not to the
    // measured size: legitimate growth raises it to a round size less than 1 MB above the pack.
    const MaxUnpackedBytes = 15_400_000;
    const root = resolve(import.meta.dir, "..");
    const manifest = JSON.parse(readFileSync(resolve(root, "package.json"), "utf8"));
    const packageFile = `${manifest.name.replace(/^@/, "").replace("/", "-")}-${manifest.version}.tgz`;
    const scratch = mkdtempSync(join(tmpdir(), "shallot-package-lint-"));
    const tarball = join(scratch, packageFile);

    function unpackedSize(tarball: string): number {
        const archive = gunzipSync(readFileSync(tarball));
        let bytes = 0;
        for (let offset = 0; offset + 512 <= archive.length; ) {
            const header = archive.subarray(offset, offset + 512);
            if (header.every((byte) => byte === 0)) break;
            const field = header.subarray(124, 136).toString("ascii").replace(/\0.*$/, "").trim();
            const size = field === "" ? 0 : Number.parseInt(field, 8);
            if (!Number.isSafeInteger(size) || size < 0)
                throw new Error(`invalid tar entry size: ${JSON.stringify(field)}`);
            if (header[156] === 0 || header[156] === 48) bytes += size;
            offset += 512 + Math.ceil(size / 512) * 512;
        }
        return bytes;
    }

    function run(label: string, command: string[]): string {
        const start = performance.now();
        const result = Bun.spawnSync(command, {
            cwd: root,
            stdout: "pipe",
            stderr: "pipe",
        });
        const seconds = ((performance.now() - start) / 1000).toFixed(1);
        if (!result.success) {
            process.stdout.write(result.stdout);
            process.stderr.write(result.stderr);
            throw new Error(`${label} failed (${seconds}s)`);
        }
        return seconds;
    }

    try {
        const packSeconds = run("bun pm pack", [
            "bun",
            resolve(root, "scripts/pack-checkout.ts"),
            "--destination",
            scratch,
            "--quiet",
        ]);
        if (!existsSync(tarball)) throw new Error(`packed tarball is missing: ${tarball}`);

        const size = unpackedSize(tarball);
        if (size > MaxUnpackedBytes)
            throw new Error(
                `packed tarball unpacked size ${size.toLocaleString()} bytes exceeds ceiling ${MaxUnpackedBytes.toLocaleString()} bytes: remove a leak, or for legitimate growth raise the ceiling to a round size less than 1,000,000 bytes above the pack`,
            );
        console.log(
            `✓ packed unpacked size ${size.toLocaleString()} bytes (ceiling ${MaxUnpackedBytes.toLocaleString()} bytes)`,
        );

        const publintSeconds = run("publint", [
            "bun",
            resolve(root, "node_modules/publint/src/cli.js"),
            "run",
            tarball,
            "--strict",
            "--pack",
            "false",
        ]);
        // ATTW's ignore is global: it accepts the TypeScript-source Node16 gap owned by publish.md,
        // but could hide a broken bundler import too. The packed-install test typechecks every export
        // under bundler resolution to cover that loss.
        const attwSeconds = run("@arethetypeswrong/cli", [
            "bun",
            resolve(root, "node_modules/@arethetypeswrong/cli/dist/index.js"),
            tarball,
        ]);

        console.log(
            `✓ one packed tarball shared by publint and @arethetypeswrong/cli (${packSeconds}s)`,
        );
        console.log(`✓ publint (${publintSeconds}s)`);
        console.log(`✓ @arethetypeswrong/cli (${attwSeconds}s)`);
    } finally {
        removeTestDirectory(scratch);
    }
});
