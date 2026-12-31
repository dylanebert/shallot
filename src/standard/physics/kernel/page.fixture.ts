import { afterEach, beforeEach } from "bun:test";

// A page's Worker and object URLs, recorded, so the browser's half of the pool runs without a page.
export class FakeWorker {
    static made: FakeWorker[] = [];
    /** How a posted boot message is answered. */
    static boot: (worker: FakeWorker, message: Record<string, unknown>) => void;
    onmessage: ((event: { data: unknown }) => void) | null = null;
    onerror: (() => void) | null = null;
    posted: Record<string, unknown>[] = [];
    terminated = 0;
    constructor() {
        FakeWorker.made.push(this);
    }
    postMessage(message: Record<string, unknown>): void {
        this.posted.push(message);
        FakeWorker.boot(this, message);
    }
    terminate(): void {
        this.terminated++;
    }
}
const answer = (worker: FakeWorker, { index, stackTop, tlsBase }: Record<string, unknown>) =>
    queueMicrotask(() => worker.onmessage!({ data: { index, stackPointer: stackTop, tlsBase } }));

/** The object URLs made since the test began, and whether each is still held. */
export const urls = new Map<string, boolean>();

/** Makes each test of the calling file run as if its host were a page. */
export function actAsPage(): void {
    const real = {
        worker: globalThis.Worker,
        create: URL.createObjectURL,
        revoke: URL.revokeObjectURL,
    };
    const versions = Object.getOwnPropertyDescriptor(process, "versions")!;
    beforeEach(() => {
        FakeWorker.made = [];
        FakeWorker.boot = answer;
        urls.clear();
        globalThis.Worker = FakeWorker as never;
        URL.createObjectURL = () => {
            const url = `blob:${urls.size}`;
            urls.set(url, true);
            return url;
        };
        URL.revokeObjectURL = (url) => void urls.set(url, false);
        Object.defineProperty(process, "versions", { configurable: true, value: {} });
    });
    afterEach(() => {
        globalThis.Worker = real.worker;
        URL.createObjectURL = real.create;
        URL.revokeObjectURL = real.revoke;
        Object.defineProperty(process, "versions", versions);
    });
}
