import { expect, test } from "bun:test";
import { MeshPlugin } from "../../core/mesh";
import type { World } from "../../engine";
import { DEFAULT_FONT, loadFont, parseFont } from "./font";
import { isolationFont } from "./font.fixture";
import { Fonts, TextPlugin } from "./index";

test("the bundled default Inter font loads as regular text", async () => {
    const font = await loadFont(DEFAULT_FONT);
    expect(font.advance("A")).toBeGreaterThan(0);
    expect(font.advance("Ж")).toBeGreaterThan(0);
    expect(font.advance("Ω")).toBeGreaterThan(0);
    expect(font.lineHeight).toBeGreaterThan(font.unitsPerEm);
});

test("TextPlugin initialization refuses a failed font load with its cause", async () => {
    const resources = new Map<object, unknown>();
    const world = {
        gpu: {
            device: {},
            root: {
                createBuffer() {
                    return {
                        $usage() {
                            return this;
                        },
                        $name() {
                            return this;
                        },
                        destroy() {},
                    };
                },
            },
        },
        resource(key: { create: (world: World) => unknown }) {
            if (!resources.has(key)) resources.set(key, key.create(world));
            return resources.get(key);
        },
    } as unknown as World;
    await MeshPlugin.initialize?.(world);
    world.resource(Fonts).register({ name: "offline", url: "https://font.invalid/offline.ttf" });

    const cause = new Error("font fetch blocked");
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (() => Promise.reject(cause)) as unknown as typeof fetch;
    try {
        const initialize = TextPlugin.initialize;
        if (!initialize) throw new Error("TextPlugin has no initializer");
        const error = await Promise.resolve(initialize(world)).then(
            () => {
                throw new Error("TextPlugin initialized with an unavailable font");
            },
            (error: unknown) => error as Error,
        );
        expect(error.message).toContain("font 1 (https://font.invalid/offline.ttf) failed to load");
        expect(error.cause).toBe(cause);
    } finally {
        globalThis.fetch = originalFetch;
    }
});

type Point = [x: number, y: number, on?: boolean];
interface Component {
    glyph: number;
    offset: [number, number];
    /** One scale, two, or the 2×2 matrix as xx, yx, xy, yy. */
    matrix?: number[];
}
interface Source {
    glyphs: (Point[][] | Component[] | null)[];
    /** The first and last code of each run, and its first glyph. */
    runs?: [first: number, last: number, glyph: number][];
    cmap?: 4 | "4 by array" | 12;
    longLoca?: boolean;
    kern?: number[];
    metrics?: number[];
    drop?: string;
    version?: number;
}

/** An SFNT written from the OpenType tables' definitions, each offset in words where it must be and in bytes where it can. */
function sfnt(source: Source): ArrayBuffer {
    const { glyphs, runs = [[65, 64 + glyphs.length - 1, 1]] } = source;
    const u16 = (...values: number[]) => values.flatMap((v) => [(v >> 8) & 255, v & 255]);
    const u32 = (...values: number[]) => values.flatMap((v) => u16(v >>> 16, v & 0xffff));
    const outline = (contours: Point[][]) => {
        const points = contours.flat();
        const flags: number[] = [];
        const axes = [0, 1].map((axis) => {
            const bytes: number[] = [];
            let previous = 0;
            points.forEach((point, i) => {
                const delta = (point[axis] as number) - previous;
                previous = point[axis] as number;
                flags[i] ??= point[2] === false ? 0 : 1;
                if (delta === 0) flags[i]! |= 16 << axis;
                else if (Math.abs(delta) > 255) bytes.push(...u16(delta));
                else {
                    flags[i]! |= (2 << axis) | (delta > 0 ? 16 << axis : 0);
                    bytes.push(Math.abs(delta));
                }
            });
            return bytes;
        });
        const packed: number[] = [];
        for (let i = 0; i < flags.length; ) {
            let run = 1;
            while (flags[i + run] === flags[i]) run++;
            packed.push(...(run > 2 ? [flags[i]! | 8, run - 1] : Array(run).fill(flags[i])));
            i += run;
        }
        const ends = contours.map(
            (_, i) =>
                contours.slice(0, i + 1).reduce((sum, contour) => sum + contour.length, 0) - 1,
        );
        const range = (axis: 0 | 1) => points.map((point) => point[axis]);
        const bounds = [
            Math.min(...range(0)),
            Math.min(...range(1)),
            Math.max(...range(0)),
            Math.max(...range(1)),
        ];
        // Three instruction bytes stand between the contours and their flags.
        return u16(contours.length, ...bounds, ...ends, 3).concat(9, 9, 9, packed, ...axes);
    };
    const composite = (components: Component[]) =>
        u16(-1, -7, -8, 70, 80).concat(
            components.flatMap(({ glyph, offset, matrix }, i) => {
                const bytes = offset.every((v) => Math.abs(v) < 128);
                const shape = [0, 8, 64, 0, 128][matrix?.length ?? 0]!;
                const more = i < components.length - 1 ? 32 : 0;
                return u16((bytes ? 0 : 1) | 2 | shape | more, glyph).concat(
                    bytes ? offset.map((v) => v & 255) : u16(...offset),
                    u16(...(matrix ?? []).map((v) => v * 16384)),
                );
            }),
        );
    const glyf: number[] = [];
    const loca = [0];
    for (const glyph of glyphs) {
        if (glyph)
            glyf.push(
                ...("glyph" in glyph[0]!
                    ? composite(glyph as Component[])
                    : outline(glyph as Point[][])),
            );
        if (glyf.length % 2) glyf.push(0);
        loca.push(glyf.length);
    }
    const cmap = () => {
        if (source.cmap === 12)
            return u16(12, 0).concat(
                u32(16 + runs.length * 12, 0, runs.length),
                u32(...runs.flat()),
            );
        const segments = [...runs, [0xffff, 0xffff, 0] as const];
        const n = segments.length;
        const arrays = source.cmap === "4 by array";
        const ids = runs.flatMap(([first, last, glyph]) =>
            Array.from({ length: last - first + 1 }, (_, i) => glyph + i + 1),
        );
        let at = 0;
        return u16(4, 0, 0, n * 2, 0, 0, 0).concat(
            u16(...segments.map(([, last]) => last), 0, ...segments.map(([first]) => first)),
            u16(...segments.map(([first, , glyph]) => (arrays ? -1 : glyph - first))),
            u16(
                ...segments.map(([first, last], i) => {
                    if (!arrays || i === n - 1) return 0;
                    const offset = (n - i + at) * 2;
                    at += last - first + 1;
                    return offset;
                }),
            ),
            arrays ? u16(...ids) : [],
        );
    };
    const metrics = source.metrics ?? [500];
    const tables: Record<string, number[]> = {
        head: u16(...Array(9).fill(0), 1000, ...Array(15).fill(0), source.longLoca ? 1 : 0, 0),
        hhea: u16(0, 0, 700, -200, 100, ...Array(12).fill(0), metrics.length),
        maxp: u32(0x10000).concat(u16(glyphs.length)),
        hmtx: u16(...metrics.flatMap((advance) => [advance, 0])),
        loca: source.longLoca ? u32(...loca) : u16(...loca.map((offset) => offset / 2)),
        glyf,
        cmap: u16(0, 1, source.cmap === 12 ? 0 : 3, source.cmap === 12 ? 4 : 1).concat(
            u32(12),
            cmap(),
        ),
        ...(source.kern && { kern: source.kern }),
    };
    if (source.drop) delete tables[source.drop];
    const names = Object.keys(tables);
    let offset = 12 + names.length * 16;
    const header = u32(source.version ?? 0x10000).concat(u16(names.length, 0, 0, 0));
    for (const name of names) {
        header.push(...Buffer.from(name), ...u32(0, offset, tables[name]!.length));
        offset += tables[name]!.length;
    }
    return new Uint8Array(header.concat(...Object.values(tables))).buffer;
}

const SQUARE: Point[][] = [
    [
        [0, 0],
        [600, 0],
        [600, 300],
        [0, 300],
    ],
];

test("each form of outline becomes its TrueType path", () => {
    const off = (x: number, y: number): Point => [x, y, false];
    for (const [name, glyph, path] of [
        ["lines", SQUARE, "M0,0L600,0L600,300L0,300Z"],
        [
            "a curve that closes its contour",
            [[[0, 0], [100, 0], off(100, 100)]],
            "M0,0L100,0Q100,100,0,0Z",
        ],
        [
            "two curves through an implied point",
            [[[0, 0], off(100, 0), off(100, 100)]],
            "M0,0Q100,0,100,50Q100,100,0,0Z",
        ],
        [
            "a contour that starts off its curve",
            [[off(0, 100), [0, 0], [100, 0]]],
            "M0,0L100,0Q0,100,0,0Z",
        ],
        [
            "a contour with no point on its curve",
            [[off(0, 0), off(100, 0), off(100, 100), off(0, 100)]],
            "M0,50Q0,0,50,0Q100,0,100,50Q100,100,50,100Q0,100,0,50Z",
        ],
        [
            "a run of like points",
            [
                [
                    [0, 0],
                    [300, 300],
                    [600, 600],
                    [900, 900],
                    [900, 0],
                ],
            ],
            "M0,0L300,300L600,600L900,900L900,0Z",
        ],
        [
            "two contours",
            [
                [
                    [0, 0],
                    [9, 0],
                    [9, 9],
                ],
                [
                    [1, 1],
                    [2, 1],
                    [2, 2],
                ],
            ],
            "M0,0L9,0L9,9ZM1,1L2,1L2,2Z",
        ],
    ] as [string, Point[][], string][])
        for (const longLoca of [false, true])
            expect(parseFont(sfnt({ glyphs: [null, glyph], longLoca })).glyphPath("A"), name).toBe(
                path,
            );
});

test("a composite places each component by its own offset and matrix, within its own bounds", () => {
    const L: Point[][] = [
        [
            [0, 0],
            [200, 0],
            [0, 100],
        ],
    ];
    for (const [name, components, path] of [
        ["byte offsets", [{ glyph: 1, offset: [-20, 50] }], "M-20,50L180,50L-20,150Z"],
        ["word offsets", [{ glyph: 1, offset: [300, -400] }], "M300,-400L500,-400L300,-300Z"],
        ["one scale", [{ glyph: 1, offset: [1, 2], matrix: [0.5] }], "M1,2L101,2L1,52Z"],
        ["two scales", [{ glyph: 1, offset: [0, 0], matrix: [0.5, -1] }], "M0,0L100,0L0,-100Z"],
        // A quarter turn counterclockwise sends x to y and y to -x.
        ["a turn", [{ glyph: 1, offset: [0, 0], matrix: [0, 1, -1, 0] }], "M0,0L0,200L-100,0Z"],
        [
            "two components",
            [
                { glyph: 1, offset: [0, 0] },
                { glyph: 1, offset: [0, 200] },
            ],
            "M0,0L200,0L0,100ZM0,200L200,200L0,300Z",
        ],
        ["a composite of a composite", [{ glyph: 3, offset: [5, 6] }], "M6,8L206,8L6,108Z"],
    ] as [string, Component[], string][]) {
        const font = parseFont(
            sfnt({ glyphs: [null, L, components, [{ glyph: 1, offset: [1, 2] }]] }),
        );
        const numbers = (text: string) => text.match(/-?[\d.]+/g)!.map(Number);
        expect(numbers(font.glyphPath("B")!), name).toEqual(numbers(path));
        expect(font.glyphBounds("B"), name).toEqual([-7, -8, 70, 80]);
    }
    const empty = parseFont(sfnt({ glyphs: [null, [{ glyph: 0, offset: [0, 0] }]] }));
    expect([empty.glyphPath("A"), empty.glyphBounds("A")]).toEqual([null, null]);
});

test("each character map form finds the same glyphs, and a glyph past the metrics takes the last advance", () => {
    const glyphs = [null, SQUARE, null, SQUARE, null, SQUARE];
    const metrics = [0, 100, 200, 300];
    for (const cmap of [4, "4 by array", 12] as const) {
        const font = parseFont(
            sfnt({
                glyphs,
                metrics,
                cmap,
                runs: [
                    [65, 67, 1],
                    [0x416, 0x417, 4],
                ],
            }),
        );
        expect([..."ABC\u0416\u0417D"].map(font.advance), String(cmap)).toEqual([
            100, 200, 300, 300, 300, 0,
        ]);
        expect(font.glyphPath("\u0417"), String(cmap)).not.toBeNull();
        expect(font.lineHeight).toBe(1000);
    }
});

test("kerning reads each pair subtable in either table version, past those of another format", () => {
    const u16 = (...values: number[]) => values.flatMap((v) => [(v >> 8) & 255, v & 255]);
    const pairs = (left: number, right: number, value: number) =>
        u16(1, 0, 0, 0, left, right, value);
    const classes = u16(1, 2, 3);
    const kerns = {
        "version 0": u16(0, 3).concat(
            u16(0, 20, 1),
            pairs(1, 2, -50),
            u16(0, 12, 0x201),
            classes,
            u16(0, 20, 1),
            pairs(2, 1, 70),
        ),
        "version 1": u16(1, 0, 0, 3).concat(
            u16(0, 22, 0, 0),
            pairs(1, 2, -50),
            u16(0, 14, 2, 0),
            classes,
            u16(0, 22, 0, 0),
            pairs(2, 1, 70),
        ),
    };
    for (const [version, kern] of Object.entries(kerns)) {
        const font = parseFont(sfnt({ glyphs: [null, SQUARE, SQUARE], kern }));
        expect(
            ["AB", "BA", "AA"].map(([a, b]) => font.kerning(a!, b!)),
            version,
        ).toEqual([-50, 70, 0]);
    }
});

test("a font that is not TrueType, lacks a table or is not served is refused by name", async () => {
    expect(() => parseFont(sfnt({ glyphs: [null], version: 0x774f4632 }))).toThrow(
        new Error("Not a valid TTF/OTF font"),
    );
    for (const drop of ["head", "hhea", "hmtx", "maxp", "cmap", "loca", "glyf"])
        expect(() => parseFont(sfnt({ glyphs: [null], drop })), drop).toThrow(
            new Error("Missing required font tables"),
        );
    const originalFetch = globalThis.fetch;
    globalThis.fetch = (async () =>
        new Response(null, { status: 404, statusText: "Not Found" })) as unknown as typeof fetch;
    try {
        expect(
            await loadFont("https://font.invalid/gone.ttf").catch((error: Error) => error.message),
        ).toBe("Failed to load font: Not Found");
    } finally {
        globalThis.fetch = originalFetch;
    }
});

test("the generated isolation font has a nonempty rectangle glyph for every letter the GPU sweep renders", () => {
    const bytes = isolationFont();
    const font = parseFont(bytes);
    expect(font.lineHeight).toBe(1000);
    for (const char of "isolation") {
        expect(font.glyphPath(char)).toContain("L");
        expect(font.glyphBounds(char)).toEqual([0, 0, 600, 800]);
        expect(font.advance(char)).toBe(600);
    }
    let checksum = 0;
    const view = new DataView(bytes);
    for (let i = 0; i < bytes.byteLength; i += 4) checksum = (checksum + view.getUint32(i)) >>> 0;
    expect(checksum).toBe(0xb1b0afba);
});
