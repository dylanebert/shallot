import { spawnSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, sep } from "node:path";
import { parseArgs } from "node:util";
import { serveRooms } from "@dylanebert/shallot/multiplayer/bun";
import { GAME } from "./src/network";

const hostedPort = process.env.PORT;
const { values } = parseArgs({
    options: {
        host: { type: "string", default: hostedPort === undefined ? "127.0.0.1" : "0.0.0.0" },
        port: { type: "string", default: hostedPort ?? "3001" },
        origin: { type: "string", default: "*" },
    },
});
const port = Number(values.port);
if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error("Invalid port");

function buildSite() {
    const site = mkdtempSync(join(tmpdir(), "shallot-rooms-"));
    process.once("exit", () => rmSync(site, { recursive: true, force: true }));
    const build = spawnSync(process.execPath, ["--bun", "run", "vite", "build", "--outDir", site], {
        cwd: import.meta.dirname,
        env: { ...process.env, VITE_SHALLOT_SERVER: "/" },
        encoding: "utf8",
    });
    if (build.error) throw build.error;
    if (build.status !== 0) throw new Error(`Vite build failed:\n${build.stdout}${build.stderr}`);
    // Glob entries use the host separator; request paths use "/".
    return new Map(
        Array.from(new Bun.Glob("**/*").scanSync({ cwd: site }), (path) => [
            `/${path.split(sep).join("/")}`,
            Bun.file(join(site, path)),
        ]),
    );
}

const files = hostedPort === undefined ? buildSite() : undefined;
const host = serveRooms(GAME, {
    hostname: values.host,
    port,
    roomsOrigin: values.origin,
    fetch(request) {
        if (request.method !== "GET" && request.method !== "HEAD") return;
        const path = new URL(request.url).pathname;
        const file = files?.get(path === "/" ? "/index.html" : path);
        return file
            ? new Response(request.method === "HEAD" ? null : file, {
                  headers: {
                      "Content-Type": file.type,
                      "Cross-Origin-Opener-Policy": "same-origin",
                      "Cross-Origin-Embedder-Policy": "require-corp",
                  },
              })
            : new Response(null, { status: 404 });
    },
});
console.log(`Rooms server listening on port ${host.port}`);
if (files) {
    const address = values.host.includes(":") ? `[${values.host}]` : values.host;
    console.log(`Open http://${address}:${host.port}/ in each tab.`);
}
