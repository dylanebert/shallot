import { realpathSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { createServer, request } from "node:http";
import { connect, type Socket } from "node:net";
import { extname, sep } from "node:path";
import { CROSS_ORIGIN_ISOLATION, contentType, resolveAssetPath } from "../project";

const types: Record<string, string> = {
    html: "text/html",
    js: "text/javascript",
    mjs: "text/javascript",
    css: "text/css",
    ttf: "font/ttf",
};

export async function shareOrigin(directory: string, port: number) {
    const site = realpathSync(directory);
    const backend = `http://127.0.0.1:${port}`;
    const origins = new Map<string, string>();
    const sockets = new Set<Socket>();
    const server = createServer(async (req, res) => {
        const own = origins.get(req.headers.host ?? "");
        if (!own) return res.writeHead(403).end();
        for (const [key, value] of Object.entries(CROSS_ORIGIN_ISOLATION))
            res.setHeader(key, value);
        res.setHeader("Cache-Control", "no-store");
        const path = req.url?.split("?")[0];
        if (path === "/rooms" && (req.method === "GET" || req.method === "POST")) {
            if (req.headers.origin && req.headers.origin !== own) return res.writeHead(403).end();
            const forward = request(`${backend}${req.url}`, { method: req.method }, (reply) => {
                for (const [name, value] of Object.entries(reply.headers))
                    if (value !== undefined && !res.hasHeader(name) && name !== "connection")
                        res.setHeader(name, value);
                res.writeHead(reply.statusCode ?? 502);
                reply.on("error", () => res.destroy()).pipe(res);
            });
            forward.on("error", () => res.destroy());
            res.once("close", () => forward.destroy());
            return req.pipe(forward);
        }
        if (!path?.startsWith("/") || (req.method !== "GET" && req.method !== "HEAD"))
            return res.writeHead(404).end();
        try {
            const file = resolveAssetPath(
                site,
                decodeURIComponent(path === "/" ? "/index.html" : path),
            );
            const owned = file && realpathSync(file);
            if (owned?.startsWith(site + sep)) {
                const type =
                    types[extname(owned).slice(1)] ??
                    contentType(owned) ??
                    "application/octet-stream";
                const body = req.method === "GET" ? await readFile(owned) : undefined;
                return res.writeHead(200, { "Content-Type": type }).end(body);
            }
        } catch {
            /* Invalid or missing asset. */
        }
        return res.writeHead(404).end();
    });
    server.on("connection", (socket) => {
        sockets.add(socket);
        socket.once("close", () => sockets.delete(socket));
    });
    server.on("upgrade", (req, socket, head) => {
        const own = origins.get(req.headers.host ?? "");
        if (
            !own ||
            req.headers.origin !== own ||
            req.url?.split("?")[0] !== "/" ||
            req.headers.upgrade?.toLowerCase() !== "websocket" ||
            req.method !== "GET"
        )
            return socket.end("HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n");
        const upstream = connect(port, "127.0.0.1");
        const fields = [`GET ${req.url} HTTP/1.1`, "Connection: Upgrade", "Upgrade: websocket"];
        for (const [name, value] of Object.entries(req.headers))
            if (name.startsWith("sec-websocket-") || name === "host" || name === "origin")
                fields.push(`${name}: ${value}`);
        upstream.write(`${fields.join("\r\n")}\r\n\r\n`);
        upstream.write(head);
        upstream.pipe(socket).pipe(upstream);
        for (const [a, b] of [
            [upstream, socket],
            [socket, upstream],
        ] as const) {
            a.on("error", () => b.destroy());
            a.once("close", () => b.destroy());
        }
    });
    await new Promise<void>((resolve, reject) =>
        server.once("error", reject).listen(0, "127.0.0.1", resolve),
    );
    const host = `127.0.0.1:${(server.address() as { port: number }).port}`;
    const url = `http://${host}`;
    origins.set(host, url);
    return {
        url,
        allow: (tunnel: URL) => origins.set(tunnel.host, tunnel.origin),
        close() {
            for (const socket of sockets) socket.destroy();
            return new Promise<void>((resolve) => server.close(() => resolve()));
        },
    };
}
