import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuScene } from "../../../scripts/gpu.fixture";
import { randomFrom } from "../../../scripts/random.fixture";
import { Anchor, attachTexture, Billboard, Camera, RenderLayers } from "../../core/rendering";
import { TransparentPhases } from "../../core/rendering/phases";
import { Transform } from "../../core/transform";
import type { World } from "../../engine";
import { probeBuffer } from "../../engine/runtime";
import { packColor } from "../../engine/utils";
import { layoutText } from "./atlas";
import { isolationFont } from "./font.fixture";
import { GLYPH_AT, GLYPH_BYTES, GLYPH_FLOATS } from "./glyph";
import { internText, registerFont, Text, TextPlugin, textStateKey } from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = Number(process.env.LABEL_ORDERS ?? 6);
const FIRST = Number(process.env.LABEL_ORDERS_FROM ?? 1);
const STEPS = 40;
const subject = gpuScene(
    import.meta.path,
    {
        defaults: false,
        plugins: [TextPlugin],
        setup(world) {
            registerFont(
                world,
                `data:font/ttf;base64,${Buffer.from(isolationFont()).toString("base64")}`,
            );
        },
    },
    (world) =>
        [1, 3].map((mask) => {
            const eid = world.create();
            world.add(eid, Transform, { translation: [0, 0, 9] });
            world.add(eid, Camera, { antialias: 0 });
            world.add(eid, RenderLayers, { mask });
            attachTexture(world, eid, { width: 4, height: 4 });
            return eid;
        }),
);

// The long string outgrows the buffer's first 4,096 glyphs.
const STRINGS = ["", "i", "so", "is at on", "line\nof", "a ".repeat(3000)];

/** The glyph rows a label lays out to alone, from its own fields. */
function rowsOf(world: World, eid: number): number[][] {
    const state = world.resource(textStateKey);
    const fields = world.get(eid, Text)!;
    const layout = layoutText(
        STRINGS[fields.content]!,
        state.atlases[fields.font] ?? state.atlases[0]!,
        fields.fontSize,
        fields.maxWidth,
        fields.justify,
    );
    const offset = world.get(eid, Anchor)?.offset ?? [-0.5, -0.5];
    const row = new Float32Array(GLYPH_FLOATS);
    const words = new Uint32Array(row.buffer);
    return layout.glyphs.map((glyph) => {
        row.fill(0);
        row[GLYPH_AT.pos] = glyph.x - layout.width * (offset[0]! + 0.5);
        row[GLYPH_AT.pos + 1] = glyph.y - layout.height * (offset[1]! + 0.5);
        words[GLYPH_AT.eid] = eid;
        row.set([glyph.u0, glyph.v0, glyph.u1, glyph.v1], GLYPH_AT.uvRect);
        row.set([glyph.width, glyph.height], GLYPH_AT.size);
        words[GLYPH_AT.color] = packColor(fields.color, fields.opacity);
        words[GLYPH_AT.billboard] = fields.billboard;
        row[GLYPH_AT.depthBias] = fields.depthBias;
        return Array.from(words);
    });
}

/**
 * Plays labels through random creation, removal, recycling and edits under two cameras with their own layers. At each
 * check the GPU's glyphs are, in some order, exactly what each label lays out to alone, and each camera's order names the
 * glyphs of the labels on its layers.
 */
async function play(world: World, cameras: number[], seed: number, paths: Record<string, number>) {
    const draw = randomFrom(seed);
    const did = (path: string) => {
        paths[path] = (paths[path] ?? 0) + 1;
    };
    const pick = <T>(values: readonly T[]) => values[draw(values.length)]!;
    const text = world.storage(Text);
    for (const content of STRINGS) internText(world, content);
    let eids: number[] = [];
    const style = () => ({
        content: draw(20) ? draw(5) : 5,
        font: draw(4),
        fontSize: pick([0.5, 1, 2]),
        maxWidth: pick([Infinity, 1, 3]),
        justify: draw(3),
        opacity: pick([0, 0.5, 1]),
        color: pick([0, 0xffffff, 0x804020]),
        billboard: pick([Billboard.Screen, Billboard.YLocked, Billboard.World]),
        depthBias: pick([-1, 0, 0.5]),
    });
    function change() {
        const eid = pick(eids);
        switch (eids.length ? draw(9) : 0) {
            case 0:
            case 1: {
                if (eids.length > 12) return;
                const label = world.create();
                eids.push(label);
                world.add(label, Transform, { translation: [0, 0, draw(5)] });
                world.add(label, Text, style());
                if (draw(2)) world.add(label, Anchor, { offset: Anchor.CENTER });
                if (draw(2)) world.add(label, RenderLayers, { mask: 1 + draw(3) });
                return;
            }
            case 2:
                did("destroy");
                world.destroy(eid);
                eids = eids.filter((other) => other !== eid);
                return;
            case 3:
                if (world.has(eid, Text)) {
                    did("hide");
                    world.remove(eid, Text);
                    if (draw(2)) return;
                    did("replace");
                }
                return world.add(eid, Text, style());
            case 4:
                did("anchor");
                if (!world.has(eid, Anchor)) return world.add(eid, Anchor, { offset: [0.5, 0] });
                if (draw(2)) return world.remove(eid, Anchor);
                return world.storage(Anchor).offset.set(eid, pick([-0.5, 0, 0.5]), 0.25);
            default: {
                if (!world.has(eid, Text)) return;
                const [field, value] = pick(Object.entries(style()));
                did(field);
                text[field as "font"].set(eid, value);
            }
        }
    }
    const shown = (mask: number) =>
        eids.filter(
            (eid) =>
                world.has(eid, Text) && ((world.get(eid, RenderLayers)?.mask ?? 1) & mask) !== 0,
        );
    const at = (what: string) => `${what}; seed ${seed}`;
    for (let step = 0; step < STEPS; step++) {
        for (let n = draw(5); n > 0; n--) change();
        world.step(0);
        if (step % 4) continue;
        const state = world.resource(textStateKey);
        const labels = new Map(
            eids.filter((eid) => world.has(eid, Text)).map((eid) => [eid, rowsOf(world, eid)]),
        );
        const count = [...labels.values()].reduce((sum, rows) => sum + rows.length, 0);
        expect(state.count, at("glyphs")).toBe(count);
        if (!count) continue;
        const { bytes } = await probeBuffer(world, world.gpu.root.unwrap(state.glyphBuf!), {
            size: count * GLYPH_BYTES,
        });
        const words = new Uint32Array(bytes);
        const rows = Array.from({ length: count }, (_, i) =>
            Array.from(words.subarray(i * GLYPH_FLOATS, (i + 1) * GLYPH_FLOATS)),
        );
        const held = new Map<number, number[][]>([...labels.keys()].map((eid) => [eid, []]));
        for (const row of rows) held.get(row[GLYPH_AT.eid]!)?.push(row);
        for (const [eid, want] of labels)
            if (!Bun.deepEquals(held.get(eid), want))
                expect(held.get(eid), at(`label ${eid}`)).toEqual(want);
        cameras.forEach((camera, i) => {
            const phase = world.resource(TransparentPhases).get(camera)!;
            const order = Array.from({ length: phase.length }, (_, n) => phase.item(n).stableId);
            const visible = shown([1, 3][i]!).filter((eid) => labels.get(eid)!.length);
            expect([...order].sort(), at("labels")).toEqual([...visible].sort());
            const instances = [...state.instances.values()][i];
            const drawn = order.flatMap((eid) => labels.get(eid)!);
            const indices = instances?.indices.subarray(0, drawn.length) ?? [];
            const got = Array.from(indices, (index) => rows[index]!);
            if (!Bun.deepEquals(got, drawn)) expect(got, at(`camera ${i}`)).toEqual(drawn);
        });
        if (count > 4096) did("growth");
    }
    for (const eid of eids) world.destroy(eid);
    world.step(0);
    expect(world.resource(textStateKey).count, at("no labels")).toBe(0);
}

test("labels coming, going and changing keep exactly the glyphs each lays out to alone", async () => {
    const { world, scene: cameras } = subject();
    const paths: Record<string, number> = {};
    for (let seed = FIRST; seed < FIRST + SEEDS; seed++) await play(world, cameras, seed, paths);
    for (const path of ["destroy", "hide", "replace", "anchor", "growth", "font", "justify"])
        expect(paths[path], path).toBeGreaterThan(0);
});
