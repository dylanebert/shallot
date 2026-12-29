export const runtime = "web";

/** Schedule an animation frame with its frame-start timestamp in milliseconds. */
export function requestFrame(callback: (timestamp?: number) => void): void {
    requestAnimationFrame(callback);
}

async function fetchFile(path: string): Promise<Response> {
    const response = await fetch(path);
    if (!response.ok) throw new Error(`Failed to load ${path}: ${response.status}`);
    return response;
}

/** Fetch text. Rejects on a non-ok response. */
export async function readFile(path: string): Promise<string> {
    return (await fetchFile(path)).text();
}

/** Fetch bytes as an ArrayBuffer. Rejects on a non-ok response. */
export async function readBinary(path: string): Promise<ArrayBuffer> {
    return (await fetchFile(path)).arrayBuffer();
}
