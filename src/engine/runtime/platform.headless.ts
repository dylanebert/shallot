export const runtime = "headless";

/** Schedule a timer without a frame timestamp. Callers that need a clock must sample it themselves. */
export function requestFrame(callback: (timestamp?: number) => void): void {
    setTimeout(callback, 0);
}

/** Read a text file through Bun's file API. */
export async function readFile(path: string): Promise<string> {
    return Bun.file(path).text();
}

/** Read a binary file as an ArrayBuffer through Bun's file API. */
export async function readBinary(path: string): Promise<ArrayBuffer> {
    return Bun.file(path).arrayBuffer();
}
