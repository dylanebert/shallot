import { copyFileSync } from "node:fs";
import { join } from "node:path";
import { shareProject } from "../share";

await shareProject(
    process.argv[2]!,
    async (dir) => {
        copyFileSync(join(import.meta.dir, "share-tunnel.ts"), join(dir, "tunnel"));
        return Bun.which("bun") ?? process.execPath;
    },
    5000,
);
