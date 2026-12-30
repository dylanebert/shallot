import { expect, test } from "bun:test";
import { decodeInputs, encodeInputs } from "./intent";
import type { Connection } from "./link";

const _faults = { minDelay: 0, maxDelay: 0, loss: 0, duplication: 0 };

function _capture(connection: Connection, packets: Uint8Array[]): Connection {
    return {
        close: () => connection.close(),
        receive: () => connection.receive(),
        send(bytes) {
            packets.push(bytes);
            connection.send(bytes);
        },
    };
}

test("input packets refuse oversized windows and malformed tick records", () => {
    expect(() =>
        encodeInputs(Array.from({ length: 5 }, (_, tick) => ({ tick, values: [] }))),
    ).toThrow();
    const packet = encodeInputs([{ tick: 1, values: [1] }]);
    expect(() => decodeInputs(packet.subarray(0, packet.length - 1))).toThrow();
    expect(() =>
        decodeInputs(
            encodeInputs([
                { tick: 1, values: [] },
                { tick: 1, values: [] },
            ]),
        ),
    ).toThrow();
});
