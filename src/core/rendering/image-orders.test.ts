import { afterAll, beforeAll, expect, test } from "bun:test";
import { useWebRenderingHost } from "../../../scripts/web-host.fixture";
import { World } from "../../engine";
import type { WorldGpu } from "../../engine/runtime";
import {
    blitPipelinesKey,
    CompressedImageFormats,
    type Image,
    imageSampler,
    imageTexture,
    imageTextures,
    prepareImages,
    registerImage,
    replaceImage,
    warmImages,
} from "./image";

interface Pixels {
    label: string;
    format: string;
    width: number;
    height: number;
    /** What was uploaded: a source's number, or the transparent pixel of a failed one. */
    holds?: number | "nothing";
    live: boolean;
}

/** One source given to an id, until another replaces it. */
interface Load {
    serial: number;
    kind: "levels" | "blob" | "url";
    size: number;
    state: "idle" | "waiting" | "mips" | "loaded" | "failed" | "reported" | "empty" | "gone";
    holds?: number | "nothing";
    error?: string;
    settle?: (outcome: "good" | "short" | "foreign" | "throw") => void;
}

interface Slot {
    role: number;
    id: number;
    load: Load;
    sampler: number;
    warned: boolean;
    /** Registered before warm on a host that decodes none, so its fallback is no surprise. */
    excused: boolean;
}

interface Bitmap {
    width: number;
    height: number;
    serial: number | "nothing";
    closed: number;
    close(): void;
}

class Source extends Blob {
    serial = 0;
}

const pages = {
    fetch: undefined as
        | ((url: string, init: { signal: AbortSignal }) => Promise<unknown>)
        | undefined,
    decode: undefined as ((blob: Source) => Promise<Bitmap>) | undefined,
};
const globals: Record<string, unknown> = {
    fetch: (url: string, init: { signal: AbortSignal }) => pages.fetch!(url, init),
    createImageBitmap: (blob: Source) => pages.decode!(blob),
    GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, RENDER_ATTACHMENT: 16 },
};
const previous = Object.keys(globals).map(
    (name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)] as const,
);
let restoreHost: () => void;
beforeAll(() => {
    restoreHost = useWebRenderingHost();
    for (const [name, value] of Object.entries(globals))
        Object.defineProperty(globalThis, name, { configurable: true, writable: true, value });
});
afterAll(() => {
    restoreHost();
    for (const [name, descriptor] of previous)
        if (descriptor) Object.defineProperty(globalThis, name, descriptor);
        else Reflect.deleteProperty(globalThis, name);
});

const turn = () => new Promise((resolve) => setImmediate(resolve));

/**
 * Plays one World's images through `steps` random registrations, replacements, settlements, preparations and frames,
 * against what each id should bind, which preparations should have settled and which textures should live.
 */
async function play(seed: number, steps: number, paths: Record<string, number>) {
    let state = seed + 1;
    const random = () => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
    const draw = (n: number) => Math.floor(random() * n);
    const log: string[] = [];
    const did = (path: string, detail: unknown = "") => {
        paths[path] = (paths[path] ?? 0) + 1;
        log.push(`${path} ${detail}`);
    };
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-16).join(", ")}`).toEqual(want);
    };

    // A host such as Node decodes no image, so a page's blobs and URLs bind their fallback.
    const decodes = seed % 4 !== 0;
    Object.assign(globalThis, {
        createImageBitmap: decodes ? globals.createImageBitmap : undefined,
    });
    const textures: Pixels[] = [];
    const bitmaps: Bitmap[] = [];
    const samplers: GPUSampler[] = [];
    const pass = { end() {} };
    const encoder = { beginRenderPass: () => pass, finish: () => ({}) };
    const device = {
        features: new Set(["texture-compression-bc"]),
        limits: { maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBufferSize: 2 ** 28 },
        createSampler: (descriptor: GPUSamplerDescriptor) => ({ ...descriptor }),
        createCommandEncoder: () => encoder,
        createTexture({ label, size, format, mipLevelCount = 1 }: GPUTextureDescriptor) {
            const [width, height] = size as [number, number];
            const texture = {
                label,
                format,
                width,
                height,
                mipLevelCount,
                live: true,
                createView: () => ({}),
                destroy() {
                    check(`${label} is destroyed once`, texture.live, true);
                    texture.live = false;
                },
            } as Pixels & { destroy(): void };
            textures.push(texture);
            return texture;
        },
        queue: {
            submit() {},
            writeTexture({ texture }: { texture: Pixels }, data: Uint8Array) {
                check("an upload finds its texture live", texture.live, true);
                texture.holds = data[0]! | (data[1]! << 8);
            },
            copyExternalImageToTexture(
                { source }: { source: Bitmap },
                { texture }: { texture: Pixels },
            ) {
                check("an upload finds its bitmap open", source.closed, 0);
                texture.holds = source.serial;
            },
        },
    } as unknown as GPUDevice;
    const world = new World();
    world.attachGpu({
        device,
        adapter: { class: "unidentified", identity: "image orders", reason: "test" },
        root: { createBindGroup: () => ({}) } as unknown as WorldGpu["root"],
        frame: 0,
        pending: () => 0,
        sync: async () => {},
        fences: { issued: 0, completed: 0 },
        buffers: new Map(),
        textures: new Map(),
        samplers: new Map(),
        typed: new Map(),
    } as WorldGpu);
    // The mip pipelines compile once a World, and every image over one pixel waits for them.
    let compiled = () => {};
    const mips = new Promise<void>((resolve) => {
        compiled = resolve;
    });
    let mipsReady = false;
    const blit = { with: () => blit, draw() {} };
    for (const format of ["rgba8unorm", "rgba8unorm-srgb"] as const) {
        world.resource(imageTextures).mipLoads.set(format, mips);
        world.resource(blitPipelinesKey).set(format, blit as never);
    }

    const slots: Slot[] = [];
    const loads: Load[] = [];
    const preparations: { loads: Load[]; got?: string; want?: string }[] = [];
    let warm = false;
    let disposed = false;
    const warnings: string[] = [];
    const warn = console.warn;
    console.warn = (message: string) => warnings.push(message);
    const expected: string[] = [];

    const settled: Load["state"][] = ["loaded", "empty", "gone"];
    /** A load's end, for every preparation still waiting on it. */
    function finish(load: Load, state: "loaded" | "failed" | "empty" | "gone") {
        load.state = state;
        for (const preparation of preparations) {
            if (preparation.want || !preparation.loads.includes(load)) continue;
            if (state === "failed") {
                preparation.want = load.error;
                load.state = "reported";
            } else if (preparation.loads.every(({ state }) => settled.includes(state)))
                preparation.want = "ready";
        }
    }
    function arrive(load: Load) {
        const waits = load.size > 1 && load.holds !== "nothing" && !mipsReady;
        if (waits) load.state = "mips";
        else finish(load, "loaded");
    }
    function begin(load: Load) {
        load.state = "waiting";
        if (!decodes && load.kind !== "levels") finish(load, "empty");
    }

    function source(kind: Load["kind"], url: string): { load: Load; given: unknown } {
        const load: Load = { serial: loads.length + 1, kind, size: 1 + draw(2), state: "idle" };
        loads.push(load);
        const { serial, size } = load;
        if (kind === "levels")
            return {
                load,
                given: (formats: CompressedImageFormats) => {
                    check(
                        "a source sees the device's families",
                        formats,
                        CompressedImageFormats.BC,
                    );
                    return new Promise<Image>((resolve, reject) => {
                        load.settle = (outcome) => {
                            const format = outcome === "foreign" ? "astc-4x4-unorm" : "rgba8unorm";
                            const levels = [
                                new Uint8Array(size * size * 4 - (outcome === "short" ? 1 : 0)),
                            ];
                            levels[0]!.set([serial & 255, serial >> 8]);
                            if (outcome === "throw") reject(new Error(`source ${serial}`));
                            else resolve({ format, width: size, height: size, levels });
                            if (load.state !== "waiting") return;
                            load.error = {
                                throw: `source ${serial}`,
                                foreign: "unsupported image format",
                                short: "invalid image level",
                                good: "",
                            }[outcome];
                            if (load.error) return finish(load, "failed");
                            load.holds = serial;
                            arrive(load);
                        };
                    });
                },
            };
        if (kind === "url") return { load, given: url };
        const blob = new Source([`${serial}`]);
        blob.serial = serial;
        return { load, given: blob };
    }
    const bitmap = (serial: Bitmap["serial"], size: number): Bitmap => {
        const made: Bitmap = {
            width: size,
            height: size,
            serial,
            closed: 0,
            close() {
                made.closed++;
            },
        };
        bitmaps.push(made);
        return made;
    };
    const failed = (load: Load) => {
        if (load.state !== "waiting") return;
        expected.push(`image ${slots.find((slot) => slot.load === load)!.id}`);
        load.holds = "nothing";
        arrive(load);
    };
    pages.decode = async (blob) => {
        if (!blob.serial) return bitmap("nothing", 1);
        const load = loads[blob.serial - 1]!;
        return new Promise((resolve, reject) => {
            load.settle = (outcome) => {
                if (outcome === "good") {
                    resolve(bitmap(load.serial, load.size));
                    if (load.state !== "waiting") return;
                    load.holds = load.serial;
                    arrive(load);
                } else {
                    reject(new Error("undecodable"));
                    failed(load);
                }
            };
        });
    };
    pages.fetch = (url, { signal }) => {
        const load = loads.find((load) => load.kind === "url" && `${load.serial}.png` === url)!;
        return new Promise((resolve, reject) => {
            signal.addEventListener("abort", () => reject(signal.reason));
            load.settle = (outcome) => {
                load.settle = undefined;
                if (outcome === "good") {
                    const blob = new Source();
                    blob.serial = load.serial;
                    // Decoding settles it.
                    resolve({ ok: true, blob: async () => blob });
                } else {
                    if (outcome === "throw") reject(new Error("offline"));
                    else resolve({ ok: false, status: 404 });
                    failed(load);
                }
            };
        });
    };

    function register() {
        const role = draw(2);
        const kind = (["levels", "blob", "url"] as const)[draw(3)]!;
        const { load, given } = source(kind, `${loads.length + 1}.png`);
        const sampler = draw(3);
        const id = registerImage(world, given as Blob, {
            isSrgb: role === 0,
            sampler: { addressModeU: sampler as 0 | 1 | 2 },
        });
        did(`register ${kind}`, `${role}:${id} as ${load.serial}`);
        check("ids count up in a role", id, slots.filter((slot) => slot.role === role).length);
        slots.push({ role, id, load, sampler, warned: false, excused: false });
        if (warm) begin(load);
    }
    function replace(drawing: boolean) {
        const slot = slots[draw(slots.length)];
        if (!slot) return;
        const settings = { isSrgb: slot.role === 0 };
        const { load, given } = source(draw(2) ? "levels" : "blob", "");
        if (slot.load.kind === "url") {
            load.state = "gone";
            expect(() => replaceImage(world, slot.id, given as Blob, settings)).toThrow("non-URL");
            return;
        }
        did(
            drawing ? "replace in a frame" : "replace",
            `${slot.role}:${slot.id} by ${load.serial}`,
        );
        const old = textures.find((texture) => texture.live && texture.holds === slot.load.serial);
        if (drawing) world.frameEncoder();
        const before = slot.load;
        slot.load = load;
        slot.warned = slot.excused;
        replaceImage(world, slot.id, given as Blob, settings);
        if (old) check("a frame keeps the texture it may draw", old.live, drawing);
        finish(before, "gone");
        if (warm) begin(load);
    }
    function prepare(started: Promise<void>) {
        const preparation: (typeof preparations)[number] = {
            loads: warm
                ? slots.map((slot) => slot.load).filter(({ state }) => state !== "reported")
                : [],
        };
        const order = [0, 1].flatMap((role) => slots.filter((slot) => slot.role === role));
        const stored = order.find(({ load }) => load.state === "failed")?.load;
        if (stored && warm) {
            preparation.want = stored.error;
            stored.state = "reported";
        } else if (preparation.loads.every(({ state }) => settled.includes(state)))
            preparation.want = "ready";
        preparations.push(preparation);
        started.then(
            () => {
                preparation.got = "ready";
            },
            (error: Error) => {
                preparation.got = error.message;
            },
        );
    }

    let drawing = false;
    let abort = false;
    world.addSystem({
        group: "draw",
        update() {
            if (!drawing) return;
            replace(true);
            if (abort) throw new Error("dropped");
        },
    });

    try {
        for (let step = 0; step < steps; step++) {
            const kind = draw(12);
            if (kind < 2 && slots.length < 8) register();
            else if (kind === 2) replace(false);
            else if (kind === 3) {
                drawing = true;
                abort = draw(3) === 0;
                if (abort) expect(() => world.step(0)).toThrow("dropped");
                else world.step(0);
                drawing = false;
            } else if (kind < 8) {
                const waiting = loads.filter((load) => load.settle);
                const load = waiting[draw(waiting.length)];
                if (!load) continue;
                const outcome = (["good", "good", "good", "short", "foreign", "throw"] as const)[
                    draw(6)
                ]!;
                did(load.state === "waiting" ? outcome : `${outcome}, too late`, load.serial);
                const { settle } = load;
                load.settle = undefined;
                settle!(outcome);
            } else if (kind === 8 && !mipsReady && draw(2)) {
                did("mip pipelines");
                mipsReady = true;
                compiled();
                for (const load of loads) if (load.state === "mips") finish(load, "loaded");
            } else if (kind === 9 && !warm) {
                did("warm");
                const started = warmImages(world);
                warm = true;
                for (const slot of slots) {
                    slot.excused = slot.warned = !decodes;
                    begin(slot.load);
                }
                prepare(started);
            } else {
                did("prepare");
                prepare(prepareImages(world));
            }
            await turn();
            await turn();

            for (const [i, { got = "waiting", want = "waiting" }] of preparations.entries())
                if (!got.includes(want)) check(`preparation ${i}`, got, want);
            if (!warm) continue;
            for (const slot of slots) {
                const { role, id, load } = slot;
                const settings = { isSrgb: role === 0 };
                const texture = imageTexture(world, id, settings) as unknown as Pixels;
                const loaded = load.state === "loaded";
                const size = load.holds === "nothing" ? 1 : load.size;
                check(
                    `what ${role}:${id} binds`,
                    [texture.label, texture.holds, texture.width, texture.format, texture.live],
                    [
                        loaded ? `image-native:${role}:${id}` : "image-native-fallback",
                        loaded ? load.holds : undefined,
                        loaded ? size : 1,
                        role ? "rgba8unorm" : "rgba8unorm-srgb",
                        true,
                    ],
                );
                if (!loaded && !slot.warned) {
                    slot.warned = true;
                    expected.push(`${role ? "data" : "color"} image ${id} has no native texture`);
                }
                const sampler = imageSampler(world, id, settings);
                samplers[slot.sampler] ??= sampler;
                check(
                    "equal descriptors share a sampler",
                    samplers[slot.sampler] === sampler,
                    true,
                );
                const { addressModeU } = sampler as GPUSamplerDescriptor;
                check(
                    `the sampler of ${role}:${id}`,
                    addressModeU,
                    ["clamp-to-edge", "repeat", "mirror-repeat"][slot.sampler],
                );
            }
            check(
                "one live texture for each loaded image",
                textures.filter(({ live, label }) => live && !label.endsWith("fallback")).length,
                slots.filter(({ load }) => load.state === "loaded").length,
            );
            check("each warning once", warnings.length, expected.length);
            for (const [i, want] of expected.entries())
                if (!warnings.some((warning) => warning.includes(want)))
                    check(`warning ${i}`, warnings, want);
        }
        const made = textures.length;
        world.dispose();
        disposed = true;
        for (const load of loads) if (load.state !== "loaded") load.state = "gone";
        await turn();
        for (const { got = "waiting", want = "ready" } of preparations)
            if (!got.includes(want)) check("a preparation after disposal", got, want);
        compiled();
        for (const load of loads) load.settle?.("good");
        await turn();
        await turn();
        check("a disposed World uploads nothing", textures.length, made);
        check("and holds nothing", textures.filter(({ live }) => live).length, 0);
        check(
            "every bitmap is closed once",
            bitmaps.every(({ closed }) => closed === 1),
            true,
        );
    } finally {
        console.warn = warn;
        if (!disposed) world.dispose();
    }
}

test("every order of registrations, replacements, failures and preparations binds each image's last source and keeps one texture for it", async () => {
    const paths: Record<string, number> = {};
    for (let seed = 0; seed < 80; seed++) await play(seed, 60, paths);
    for (const path of ["replace in a frame", "mip pipelines", "throw", "good, too late"])
        expect(paths[path], path).toBeGreaterThan(20);
});
