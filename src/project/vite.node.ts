import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { mkdirSync, mkdtempSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { build, createServer, type Plugin } from "vite";
import { removeTestDirectory } from "../../scripts/test-directory";
import { shallot } from "./vite";

setDefaultTimeout(TIMEOUT.node);

let root: string;
beforeAll(() => {
    root = mkdtempSync(join(tmpdir(), "shallot-vite-"));
    for (const directory of ["src", "public"]) mkdirSync(join(root, directory));
    symlinkSync(
        resolve(import.meta.dir, "../../node_modules"),
        join(root, "node_modules"),
        process.platform === "win32" ? "junction" : "dir",
    );
    // Past the size Vite inlines.
    for (const name of ["used.bin", "orphan.bin", "background.png"])
        writeFileSync(join(root, "src", name), Buffer.alloc(8192, name));
    writeFileSync(
        join(root, "index.html"),
        '<canvas></canvas><script type="module" src="/src/main.ts"></script>',
    );
    writeFileSync(join(root, "src/main.css"), "body { background: url(./background.png) }");
    writeFileSync(
        join(root, "src/main.ts"),
        `import "./main.css";
export const unused = () => new URL("./orphan.bin", import.meta.url).href;
console.log(new URL("./used.bin", import.meta.url).href);`,
    );
    writeFileSync(join(root, "public/clip a.mp4"), Buffer.alloc(4096, 7));
    writeFileSync(join(root, "public/frame.html"), "<p>frame</p>");
});
afterAll(() => removeTestDirectory(root));

const quiet = { configFile: false, logLevel: "silent" } as const;

test("a build drops only what a module's unused URL emitted, and keeps what a plugin or the bundler wrote", async () => {
    const emits: Plugin = {
        name: "emits",
        buildStart() {
            this.emitFile({ type: "asset", fileName: "robots.txt", source: "User-agent: *" });
        },
    };
    const { output } = (await build({
        ...quiet,
        root,
        plugins: [emits, shallot()],
        build: { write: false, manifest: true, sourcemap: "hidden" },
    })) as { output: { fileName: string }[] };
    const names = output.map(({ fileName }) => fileName.replace(/-[\w-]{8}(?=\.)/, ""));
    expect(names.sort()).toEqual([
        ".vite/manifest.json",
        "assets/background.png",
        "assets/index.css",
        "assets/index.js",
        "assets/index.js.map",
        "assets/used.bin",
        "index.html",
        "robots.txt",
    ]);
});

test("the dev server sends a public file whole or in part, typed, fresh and isolated as its pages are", async () => {
    const server = await createServer({
        ...quiet,
        root,
        plugins: [shallot()],
        server: { host: "127.0.0.1", port: 0 },
    });
    try {
        await server.listen();
        const base = server.resolvedUrls!.local[0]!;
        const fetched = async (path: string, headers?: Record<string, string>) => {
            const response = await fetch(new URL(path, base), { headers });
            return { response, body: await response.text() };
        };
        for (const path of ["", "clip%20a.mp4", "frame.html"]) {
            const { headers, status } = (await fetched(path)).response;
            expect(status, path).toBe(200);
            expect(headers.get("Cross-Origin-Opener-Policy"), path).toBe("same-origin");
            expect(headers.get("Cross-Origin-Embedder-Policy"), path).toBe("require-corp");
        }
        // Safari plays media only from a server that answers ranges.
        const part = await fetched("clip%20a.mp4", { Range: "bytes=0-1" });
        expect(part.response.status).toBe(206);
        expect(part.body).toHaveLength(2);
        expect(part.response.headers.get("Content-Type")).toBe("video/mp4");
        writeFileSync(join(root, "public/frame.html"), "<p>edited</p>");
        expect((await fetched("frame.html")).body).toContain("edited");
    } finally {
        await server.close();
    }
});
