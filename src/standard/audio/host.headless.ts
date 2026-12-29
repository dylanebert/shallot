import type { World } from "../../engine";

export async function startAudio(_world: World): Promise<void> {}

export async function decodeClip(_world: World, _url: string): Promise<number> {
    throw new Error("AudioContext is not available to decode clips");
}
