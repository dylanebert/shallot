import type { World } from "@dylanebert/shallot";
import {
    client,
    local,
    type RecordingOptions,
    sessionRecording,
} from "@dylanebert/shallot/multiplayer";
import { GAME, GAME_VERSION } from "./network";

export function connectionFailure(url: string) {
    const host = new URL(url).hostname;
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(host);
    const remedy = loopback
        ? "From the example directory, start the server with bun server.ts --host 127.0.0.1 --port 3001 (see RUNNING.md), then reload with its address in ?server=."
        : "Check that its server is running and reachable; see the Remote server section in RUNNING.md.";
    return new Error(`No server answered at ${url}. The connection failed or closed. ${remedy}`);
}

export async function topology(url?: string, onError?: (error: Error) => void) {
    const enabled =
        typeof location !== "undefined" && new URLSearchParams(location.search).has("record");
    const recording: RecordingOptions | undefined = enabled
        ? { gameVersion: GAME_VERSION, write() {} }
        : undefined;
    if (url)
        return {
            plugin: client(GAME, {
                url,
                recording,
                onError: () => onError?.(connectionFailure(url)),
            }),
            recordings: (world: World) => {
                const value = sessionRecording(world);
                return value ? [value] : [];
            },
            pump(_delta: number) {},
            dispose() {},
            faults: undefined,
        };
    let grabs = 0;
    let throws = 0;
    return local(GAME, {
        seed: 0x51a1107,
        recording: recording ? () => recording : undefined,
        faults: { minDelay: 50, maxDelay: 50, loss: 0.02, duplication: 0 },
        thinClients: [
            {
                seed: 812,
                input(_world, sender, tick) {
                    const phase = tick % 300;
                    if (phase === 90) grabs++;
                    if (phase === 180) throws++;
                    const swing =
                        Math.max(0, Math.min(1, (phase - 100) / 70)) *
                        Math.max(0, Math.min(1, (240 - phase) / 50));
                    sender.record(tick + 12, "input", [
                        tick < 32 ? 0.35 : 0,
                        tick < 48 ? 0.65 : 0,
                        0.25 + swing * 0.85,
                        swing * 0.74 - 0.43,
                        0,
                        0,
                        grabs,
                        throws,
                    ]);
                },
            },
        ],
    });
}
export type Topology = Awaited<ReturnType<typeof topology>>;
export const Network = { create: (): { topology?: Topology } => ({}) };
export function network(world: World) {
    const topology = world.resource(Network).topology;
    if (!topology) throw new Error("Network is not initialized");
    return topology;
}
