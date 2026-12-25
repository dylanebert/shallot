import type { World } from "@dylanebert/shallot";
import {
    client,
    type LinkFaults,
    local,
    type RecordingOptions,
    sessionRecording,
} from "@dylanebert/shallot/multiplayer";
import { startView } from "./arena";
import { GAME, GAME_VERSION } from "./network";

export function connectionFailure(url: string) {
    const host = new URL(url).hostname;
    const loopback = ["localhost", "127.0.0.1", "[::1]"].includes(host);
    const remedy = loopback
        ? "From the example directory, start the server with bun server.ts --host 127.0.0.1 --port 3001 (see RUNNING.md), then reload with its address in ?server=."
        : "Check that its server is running and reachable; see the Remote server section in RUNNING.md.";
    return new Error(`No server answered at ${url}. The connection failed or closed. ${remedy}`);
}

export async function topology(
    url?: string,
    onError?: (error: Error) => void,
    faults: LinkFaults = { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 },
) {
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
    const botView = startView(1);
    let grabs = 0;
    let throws = 0;
    return local(GAME, {
        seed: 0x51a1107,
        recording: recording ? () => recording : undefined,
        faults,
        thinClients: [
            {
                seed: 812,
                input(_world, sender, tick) {
                    const phase = tick % 300;
                    if (phase === 90) grabs++;
                    if (phase === 180) throws++;
                    const swing =
                        Math.max(0, Math.min(1, (phase - 116) / 54)) *
                        Math.max(0, Math.min(1, (240 - phase) / 50));
                    const lift =
                        Math.max(0, Math.min(1, (phase - 94) / 22)) *
                        Math.max(0, Math.min(1, (166 - phase) / 29));
                    sender.record(tick + 12, "input", [
                        0,
                        tick < 25 ? 1 : 0,
                        botView.yaw + swing * 2.1,
                        (tick < 25 ? botView.pitch : -0.5) + lift * 0.95 + swing * 0.38,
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
