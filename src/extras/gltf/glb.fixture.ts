const MAGIC = 0x46546c67;
const JSON_CHUNK = 0x4e4f534a;
const BIN_CHUNK = 0x004e4942;

// pack a JSON document + optional BIN buffer into a .glb byte stream, following the spec's 4-byte chunk
// alignment (JSON padded with spaces, BIN with zeros). The inverse of parseGlb — the test's source of truth.
export function buildGlb(json: object, bin?: ArrayBuffer): ArrayBuffer {
    const jsonRaw = new TextEncoder().encode(JSON.stringify(json));
    const jsonLen = jsonRaw.length + ((4 - (jsonRaw.length % 4)) % 4);
    const binLen = bin ? bin.byteLength + ((4 - (bin.byteLength % 4)) % 4) : 0;
    const total = 12 + 8 + jsonLen + (bin ? 8 + binLen : 0);

    const out = new ArrayBuffer(total);
    const dv = new DataView(out);
    const u8 = new Uint8Array(out);
    dv.setUint32(0, MAGIC, true);
    dv.setUint32(4, 2, true);
    dv.setUint32(8, total, true);

    dv.setUint32(12, jsonLen, true);
    dv.setUint32(16, JSON_CHUNK, true);
    u8.set(jsonRaw, 20);
    for (let i = 20 + jsonRaw.length; i < 20 + jsonLen; i++) u8[i] = 0x20; // space pad

    if (bin) {
        const o = 20 + jsonLen;
        dv.setUint32(o, binLen, true);
        dv.setUint32(o + 4, BIN_CHUNK, true);
        u8.set(new Uint8Array(bin), o + 8);
    }
    return out;
}
