import { existsSync } from "node:fs";
import { resolve } from "node:path";

// Local cloudflared stand-in. No public listener or outbound requests.
const exitFile = resolve("stop-tunnel");
console.error(
    `Stand-in ${JSON.stringify({ pid: process.pid, origin: process.argv.at(-1), exitFile })}`,
);
console.error("2026-12-25T00:00:00Z INF Requesting new quick Tunnel on trycloudflare.com...");
console.error("2026-12-25T00:00:00Z ERR Stand-in connection problem");
if (!existsSync("hold")) {
    console.error("2026-12-25T00:00:00Z INF |  https://game-fixture.trycloudflare.com  |");
    console.error("2026-12-25T00:00:00Z INF Registered tunnel connection connIndex=0");
}
setInterval(() => {
    if (existsSync(exitFile)) process.exit(7);
}, 25);
