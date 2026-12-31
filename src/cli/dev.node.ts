import { expect, setDefaultTimeout, test } from "bun:test";

import { TIMEOUT } from "@dylanebert/shallot/testing";

setDefaultTimeout(TIMEOUT.node);

import { mkdtempSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { removeTestDirectory } from "../../scripts/test-directory";
import { startViteDev } from "../project/vite-command";

async function waitForPage(url: string): Promise<Response> {
    const deadline = Date.now() + 10_000;
    let lastError: unknown;
    while (Date.now() < deadline) {
        try {
            return await fetch(url);
        } catch (error) {
            lastError = error;
        }
        await Bun.sleep(50);
    }
    throw new Error(`Vite did not serve ${url}: ${String(lastError)}`);
}

test("native dev loads the complete local Vite URL when the project uses a base path", async () => {
    const root = resolve(import.meta.dir, "../..");
    const project = mkdtempSync(join(tmpdir(), "shallot-vite-base-path-"));
    symlinkSync(join(root, "node_modules"), join(project, "node_modules"), "dir");
    writeFileSync(join(project, "package.json"), JSON.stringify({ type: "module" }));
    writeFileSync(join(project, "index.html"), "<!doctype html><title>BASE PATH</title>\n");
    writeFileSync(join(project, "vite.config.ts"), `export default { base: "/game/" };\n`);
    let server: Awaited<ReturnType<typeof startViteDev>> | undefined;
    try {
        server = await startViteDev(
            project,
            ["--host", "127.0.0.1", "--port", "0"],
            join(root, "node_modules/vite/bin/vite.js"),
        );
        expect(new URL(server.url).pathname).toBe("/game/");
        const response = await waitForPage(server.url);
        expect(response.status).toBe(200);
        expect(await response.text()).toContain("BASE PATH");
    } finally {
        await server?.close();
        removeTestDirectory(project);
    }
});

test("native dev receives the actual local URL reported by the project's Vite server", async () => {
    const root = resolve(import.meta.dir, "../..");
    const project = mkdtempSync(join(tmpdir(), "shallot-vite-native-url-"));
    symlinkSync(join(root, "node_modules"), join(project, "node_modules"), "dir");
    writeFileSync(join(project, "index.html"), "<!doctype html><title>VITE URL</title>\n");
    let server: Awaited<ReturnType<typeof startViteDev>> | undefined;
    try {
        server = await startViteDev(
            project,
            ["--port", "0"],
            join(root, "node_modules/vite/bin/vite.js"),
        );
        const response = await waitForPage(server.url);
        expect(server.url).toMatch(/^http:\/\/(localhost|127\.0\.0\.1|\[::1\]):\d+\/?$/);
        expect(await response.text()).toContain("VITE URL");
    } finally {
        await server?.close();
        removeTestDirectory(project);
    }
});
