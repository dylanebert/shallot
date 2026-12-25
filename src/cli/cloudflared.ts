import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { writeFileSync } from "node:fs";
import { join } from "node:path";

// SHA-256 digests from the cloudflare/cloudflared release assets for this tag.
const version = "2026.12.2";
const digests: Record<string, string> = {
    "darwin-amd64.tgz": "f64432dc7b116f78f70853900cc2bb2fd8bc2d9b38acd704b23dcdce2cacfa97",
    "darwin-arm64.tgz": "9a01239dc2fbdb1af4b7ea7230db612069ae2e6a2ca4466ee70e18b04b7156e3",
    "linux-amd64": "758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2",
    "linux-arm64": "4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947",
    "windows-amd64.exe": "6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264",
};

export async function downloadCloudflared(dir: string, signal: AbortSignal) {
    const { platform, arch } = process;
    // Windows on Arm runs the release's x64 binary through emulation.
    const cpu = arch === "x64" || (platform === "win32" && arch === "arm64") ? "amd64" : arch;
    const asset =
        platform === "win32"
            ? `windows-${cpu}.exe`
            : `${platform}-${cpu}${platform === "darwin" ? ".tgz" : ""}`;
    if (!digests[asset]) throw new Error(`cloudflared is not supported on ${platform}-${arch}`);
    const response = await fetch(
        `https://github.com/cloudflare/cloudflared/releases/download/${version}/cloudflared-${asset}`,
        { signal },
    );
    if (!response.ok) throw new Error(`cloudflared download failed: HTTP ${response.status}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    if (createHash("sha256").update(bytes).digest("hex") !== digests[asset])
        throw new Error("cloudflared checksum mismatch; refusing to run it");
    signal.throwIfAborted();
    const path = join(dir, platform === "win32" ? "cloudflared.exe" : "cloudflared");
    if (platform === "darwin") {
        const tar = spawn("tar", ["-xzf", "-", "-C", dir, "cloudflared"], {
            signal,
            stdio: ["pipe", "ignore", "inherit"],
        });
        tar.on("error", () => {}); // Close also fires after an abort or failed spawn.
        tar.stdin.on("error", () => {});
        tar.stdin.end(bytes);
        const status = await new Promise((resolve) => tar.once("close", resolve));
        signal.throwIfAborted();
        if (status !== 0) throw new Error(`cloudflared extraction failed (${status})`);
    } else writeFileSync(path, bytes, { mode: 0o700 });
    return path;
}
