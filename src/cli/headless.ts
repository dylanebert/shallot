import { spawn } from "node:child_process";
import { statSync } from "node:fs";
import { constants } from "node:os";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

export async function runHeadless(dir: string): Promise<number> {
    const entry = resolve(dir, "src/main.ts");
    if (!statSync(entry, { throwIfNoEntry: false })?.isFile()) {
        throw new Error(
            `Headless requires a game entry at ${entry}. Move the startup script into src/main.ts.`,
        );
    }
    const preload = fileURLToPath(new URL("../../src/project/headless.ts", import.meta.url));
    const child = spawn(
        process.versions.bun ? process.execPath : "bun",
        ["--preload", preload, entry],
        {
            argv0: "bun",
            cwd: dir,
            stdio: "inherit",
        },
    );
    let forwarded: "SIGINT" | "SIGTERM" | undefined;
    const forward = (signal: "SIGINT" | "SIGTERM") => {
        forwarded ??= signal;
        child.kill(signal);
    };
    const interrupt = () => forward("SIGINT");
    const terminate = () => forward("SIGTERM");
    process.on("SIGINT", interrupt);
    process.on("SIGTERM", terminate);
    try {
        return await new Promise((done, reject) => {
            child.once("error", (cause) => {
                reject(
                    "code" in cause && cause.code === "ENOENT"
                        ? new Error("Headless requires Bun. Install Bun and put it on PATH.", {
                              cause,
                          })
                        : cause,
                );
            });
            child.once("exit", (code, signal) => {
                const stoppedBy = forwarded ?? signal;
                done(stoppedBy ? 128 + constants.signals[stoppedBy] : (code ?? 1));
            });
        });
    } finally {
        process.off("SIGINT", interrupt);
        process.off("SIGTERM", terminate);
    }
}
