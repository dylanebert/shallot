import { expect, test } from "bun:test";
import { seededLink, seededRandom } from "./link";

test("unimpaired seeded links deliver same-time sends in FIFO order", () => {
    const link = seededLink(7, { minDelay: 2, maxDelay: 2, loss: 0, duplication: 0 });
    for (let i = 0; i < 16; i++) link.a.send(Uint8Array.of(i));
    link.advance(1);
    expect(link.b.receive()).toEqual([]);
    link.advance(2);
    expect(link.b.receive().map((bytes) => bytes[0])).toEqual(
        Array.from({ length: 16 }, (_, i) => i),
    );
});

test("seeded byte links copy ownership and reproduce loss, duplication and reordering", () => {
    function run() {
        const link = seededLink(7, { minDelay: 2, maxDelay: 9, loss: 0.2, duplication: 0.4 });
        const bytes = new Uint8Array(1);
        for (let i = 0; i < 60; i++) {
            bytes[0] = i;
            link.a.send(bytes);
        }
        bytes[0] = 255;
        link.advance(1);
        expect(link.b.receive()).toEqual([]);
        link.advance(10);
        const received = link.b.receive().map((b) => b[0]!);
        expect(received).not.toContain(255);
        expect(received).not.toEqual([...received].sort((a, b) => a - b));
        expect(received.length).toBeGreaterThan(new Set(received).size);
        expect(new Set(received).size).toBeLessThan(60);
        expect(link.counts.dropped).toBeGreaterThan(0);
        return received;
    }
    expect(run()).toEqual(run());
});

test("losses in a row are independent at every power-of-two spacing of the draws, and between neighboring seeds", () => {
    const loss = 0.2;
    const count = 1 << 16;
    const far: string[] = [];
    // Five standard deviations of a Poisson count, over 46 counts.
    function check(name: string, hits: number, probability: number) {
        const expected = count * probability;
        if (Math.abs(hits - expected) > 5 * Math.sqrt(expected))
            far.push(`${name}: ${hits}, expected ${expected.toFixed(0)}`);
    }
    const draws = (seed: number, length: number) => {
        const random = seededRandom(seed);
        return Uint8Array.from({ length }, () => Number(random() < loss));
    };
    const lost = draws(16, count + 3 * 2 ** 14);
    const neighbor = draws(17, count);
    let both = 0;
    for (let i = 0; i < count; i++) both += lost[i]! & neighbor[i]!;
    check("neighboring seeds", both, loss ** 2);
    for (let k = 0; k <= 14; k++) {
        const stride = 2 ** k;
        const runs = [0, 0, 0];
        for (let i = 0; i < count; i++) {
            if (!(lost[i]! & lost[i + stride]!)) continue;
            runs[0]!++;
            if (!lost[i + 2 * stride]) continue;
            runs[1]!++;
            if (lost[i + 3 * stride]) runs[2]!++;
        }
        for (const [i, hits] of runs.entries())
            check(`${i + 2} in a row, ${stride} apart`, hits, loss ** (i + 2));
    }
    expect(far).toEqual([]);
});
