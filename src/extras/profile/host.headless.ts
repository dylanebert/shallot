import type { World } from "../../engine";
import type { Overlay, ViewportData } from "./index";

export function collectViewport(): ViewportData | null {
    return null;
}

export function mountProfiler(): Overlay | null {
    return null;
}

export function measureProfiler(_world: World): ReturnType<Overlay["bounds"]> | undefined {
    return undefined;
}
