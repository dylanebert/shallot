import { copyFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { shareProject } from "../share";

const [root, mode, download] = process.argv.slice(2);
await shareProject(
    root!,
    async (dir, signal) => {
        if (download) {
            console.error(`Download fixture ${JSON.stringify({ dir })}`);
            await fetch(download, { signal });
        }
        copyFileSync(join(import.meta.dir, "share-tunnel.ts"), join(dir, "tunnel"));
        if (mode?.startsWith("tunnel-start")) writeFileSync(join(dir, "hold"), "");
        return Bun.which("bun") ?? process.execPath;
    },
    mode === "no-port" ? 500 : 5000,
);
