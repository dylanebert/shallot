import { expect, setDefaultTimeout, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { inflateSync } from "node:zlib";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { compose, fromBlocks, toSvg } from "../src/standard/loading/brand";
import { readBranding } from "./branding";
import { toPng } from "./png";

setDefaultTimeout(TIMEOUT.node);
const root = resolve(import.meta.dir, "..");
test("every example owns an editable base-correct standard favicon", () => {
    const branding = readBranding();
    const standard = Buffer.from(
        `${toSvg(fromBlocks(branding.marks.m), branding.palettes.dark, 1)}\n`,
    );
    for (const name of readdirSync(resolve(root, "examples"))) {
        const html = readFileSync(resolve(root, "examples", name, "index.html"), "utf8");
        expect(html).toContain('rel="icon" type="image/svg+xml" href="/icon.svg"');
        expect(readFileSync(resolve(root, "examples", name, "public/icon.svg"))).toEqual(standard);
    }
});

/** toPng's header and raw pixels; compressed bytes differ between Bun versions. */
function image(png: Buffer) {
    const length = png.readUInt32BE(33);
    return { header: png.subarray(0, 33), pixels: inflateSync(png.subarray(41, 41 + length)) };
}

test("native PNG and Windows ICO are generated from the standard framed mark", () => {
    const branding = readBranding();
    const mark = fromBlocks(branding.marks.m);
    const framed = compose(16, 16, [{ grid: mark, x: 2, y: 1 }]);
    const generated = (scale: number) =>
        image(Buffer.from(toPng(framed, branding.palettes.dark, scale, branding.palettes.dark.bg)));
    const equal = (committed: Buffer, scale: number) => {
        const { header, pixels } = image(committed);
        const want = generated(scale);
        expect(header).toEqual(want.header);
        expect(pixels.equals(want.pixels)).toBe(true);
    };
    equal(readFileSync(resolve(root, "assets/icon-1024.png")), 64);
    const ico = readFileSync(resolve(root, "crates/native/icon.ico"));
    expect([...ico.subarray(0, 14)]).toEqual([0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 32, 0]);
    expect(ico.readUInt32LE(18)).toBe(22);
    expect(ico.readUInt32LE(14)).toBe(ico.length - 22);
    equal(ico.subarray(22), 16);
});
