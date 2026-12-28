import { stampReceipt, transportClock } from "./diagnostics";

/** Largest message a client sends, in bytes: Colyseus's Bun transport default, which
 * serveGame and serveRooms refuse beyond. */
export const MAX_MESSAGE_BYTES = 4 * 1024;

/** A byte transport. Admission transfers its lifetime to the server connection entity. */
export interface Connection {
    /** URL supplying received bytes; wrappers preserve it, in-process and replayed links omit it. */
    readonly endpoint?: string;
    /** True once this transport cannot deliver again. Omitted by transports without status polling. */
    readonly closed?: boolean;
    /** WebSocket close code, once closed with one. */
    readonly closeCode?: number;
    /** Changes when a replacement stream starts, before any of its bytes are delivered. */
    readonly generation?: number;
    /** Idempotent, non-throwing release: close the transport, discard queued bytes and refuse
     * future delivery. WebSockets and seeded links carry final close codes and reasons to the peer.
     * Closing either end of a seeded link closes both ends. */
    close(code?: number, reason?: string): void;
    /** Reports a terminal protocol error or final peer close. A close carries its code and reason. */
    onError?(error: Error & { code?: number; reason?: string }): void;
    send(bytes: Uint8Array): void;
    receive(): Uint8Array[];
}

/** RFC 6455 §7.4.2 private-use codes mark application closes in Shallot. */
export function isApplicationClose(code: number): boolean {
    return Number.isInteger(code) && code >= 4000 && code <= 4999;
}

export function isFinalClose(code?: number): boolean {
    // Policy violations, including refused resume credentials, also stop retries.
    return code !== undefined && (isApplicationClose(code) || code === 1008);
}

export function closeError(code: number, reason = "", endpoint = "The peer") {
    return Object.assign(
        new Error(`${endpoint} closed the connection (${code}${reason ? `: ${reason}` : ""}).`),
        { code, reason },
    );
}

const failedServerConnections = new WeakSet<Connection>();

/** @internal A protocol failure is terminal, including on reconnectable transports. */
export function serverConnectionFailed(connection: Connection): boolean {
    return failedServerConnections.has(connection);
}

/** @internal Close and report a server protocol failure at most once. */
export function failServerConnection(connection: Connection, error: Error): void {
    if (serverConnectionFailed(connection)) return;
    failedServerConnections.add(connection);
    connection.close();
    connection.onError?.(error);
}

export interface LinkFaults {
    /** Delay in caller-supplied clock units. */
    minDelay: number;
    maxDelay: number;
    loss: number;
    duplication: number;
}

/** @internal Uniform draws in [0, 1) from Tommy Ettinger's mulberry32. A linear congruential
 * generator modulo 2^32 does not serve: at strides of a large power of two its draws nearly form an
 * arithmetic progression, so several losses in a row come far too often or never. */
export function seededRandom(seed: number): () => number {
    return () => {
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), seed | 1);
        t = (t + Math.imul(t ^ (t >>> 7), t | 61)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 0x100000000;
    };
}

/** Seeded byte transport. Constant delay with no loss or duplication is FIFO.
 * advance sets a transport clock, never ticks a World. */
export function seededLink(seed: number, faults: LinkFaults) {
    if (
        faults.minDelay < 0 ||
        faults.maxDelay < faults.minDelay ||
        faults.loss < 0 ||
        faults.loss > 1 ||
        faults.duplication < 0 ||
        faults.duplication > 1
    )
        throw new Error("Invalid link faults");
    const reliable = faults.minDelay === faults.maxDelay && !faults.loss && !faults.duplication;
    let now = 0;
    let closed = false;
    let closeCode: number | undefined;
    const queues: { due: number; order: number; bytes: Uint8Array }[][] = [[], []];
    const counts = { sent: 0, dropped: 0, duplicated: 0 };
    const random = seededRandom(seed);
    const ends: Connection[] = [0, 1].map((side) => ({
        [transportClock]: () => now,
        get closed() {
            return closed;
        },
        get closeCode() {
            return closeCode;
        },
        close(code?: number, reason?: string) {
            if (closed) return;
            closed = true;
            closeCode = code;
            queues[0]!.length = 0;
            queues[1]!.length = 0;
            if (code !== undefined && isFinalClose(code)) {
                queueMicrotask(() => ends[1 - side]!.onError?.(closeError(code, reason)));
            }
        },
        send(bytes: Uint8Array) {
            if (closed) return;
            counts.sent++;
            if (random() < faults.loss) {
                counts.dropped++;
                return;
            }
            const copies = random() < faults.duplication ? 2 : 1;
            counts.duplicated += copies - 1;
            for (let i = 0; i < copies; i++)
                queues[1 - side]!.push({
                    due: now + faults.minDelay + random() * (faults.maxDelay - faults.minDelay),
                    order: reliable ? counts.sent : random(),
                    bytes: bytes.slice(),
                });
        },
        receive() {
            const queue = queues[side]!;
            const ready = queue
                .filter((p) => p.due <= now)
                .sort((a, b) => a.due - b.due || a.order - b.order);
            queues[side] = queue.filter((p) => p.due > now);
            return ready.map((p) => stampReceipt(p.bytes, p.due));
        },
    }));
    return {
        a: ends[0]!,
        b: ends[1]!,
        counts,
        advance(time: number) {
            if (time < now) throw new Error("Link clock cannot go backwards");
            now = time;
        },
    };
}
