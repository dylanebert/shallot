import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { registerImage } from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import * as std from "typegpu/std";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { type MeshData, Meshes, type MeshHandle, MeshInstance } from "../../core/mesh";
import {
    AmbientLight,
    attachTexture,
    BaseColorPrepass,
    Camera,
    CameraMode,
    cameraView,
    captureTexture,
    DepthPrepass,
    DirectionalLight,
    EntityPrepass,
    NormalPrepass,
    NotShadowCaster,
    RenderLayers,
    SpotLight,
    Tonemapping,
    TonemappingMethod,
} from "../../core/rendering";
import { imageTextures } from "../../core/rendering/image";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import {
    ClearChangeMarksSystem,
    lookAtRotation,
    type Plugin,
    probeTexture,
    type World,
} from "../../engine";
import { FogInput, registerFogSource } from "./fog";
import {
    AlphaMode,
    AlphaModeCode,
    applyPbrLighting,
    BackgroundContext,
    BaseColor,
    backgroundLayout,
    CameraBackground,
    CullModeCode,
    DirectionalLightShadowMap,
    extendedMaterial,
    extensionLayout,
    type MaterialHandle,
    MaterialPlugin,
    Materials,
    MeshMaterial,
    MeshPreprocessSystem,
    MeshRenderPlugin,
    materialLayout,
    materialType,
    PointShadows,
    PrepassOnly,
    pbrInputFromStandardMaterial,
    prepassDepth,
    prepassNormal,
    registerBackground,
    ScreenSpaceAmbientOcclusion,
    ScreenSpaceAmbientOcclusionPlugin,
    StandardMaterial,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";
import type { BindResource } from "./pipelines";

setDefaultTimeout(TIMEOUT.gpu);
const WORLDS = Number(process.env.MATERIAL_ORDERS ?? 16);
const FIRST = Number(process.env.MATERIAL_ORDERS_FROM ?? 1);
const STEPS = 120;
/** A world is played over this many tests, since a software GPU takes seconds over it. */
const PARTS = 3;

type Rgba = [number, number, number, number];
const Tint = d.struct({ value: d.vec4f });
/** What the materials and the background bind, each absent until its owner publishes it. */
const live = {
    create: () => ({
        tint: undefined as BindResource | undefined,
        boost: undefined as BindResource | undefined,
        sky: undefined as BindResource | undefined,
    }),
};
const published = (world: World, ...names: ("tint" | "boost" | "sky")[]) =>
    Object.fromEntries(
        names.flatMap((name) => {
            const resource = world.resource(live)[name];
            return resource ? [[name, resource]] : [];
        }),
    );
const extension = extensionLayout(Materials, d.struct({ gain: d.f32 }), {
    tint: { type: "uniform", struct: Tint },
});
const Extended = extendedMaterial(Materials, {
    name: "OrdersExtended",
    layout: extension,
    defaults: { gain: 1 },
    bindings: (world) => published(world, "tint"),
    fragment: (ctx, own) => {
        "use gpu";
        const color = applyPbrLighting(pbrInputFromStandardMaterial(ctx));
        return d.vec4f(std.mul(std.mul(color.xyz, extension.$.tint.value.xyz), own.gain), color.w);
    },
});
const varied = materialLayout(d.struct({ color: d.vec4f }), {
    stripe: { type: "attribute", element: d.vec4f },
    boost: { type: "storage", element: d.f32 },
});
const Varied = materialType({
    name: "OrdersVaried",
    layout: varied,
    defaults: { color: d.vec4f(1) },
    bindings: (world) => published(world, "boost"),
    varyings: { shade: d.vec4f },
    vertex: (input) => {
        "use gpu";
        return {
            world: input.world,
            worldNormal: input.worldNormal,
            shade: std.mul(input.parameters.color, varied.$.stripe[input.vidx]),
        };
    },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(std.mul(ctx.shade.xyz, varied.$.boost[0]), ctx.shade.w);
    },
});
const ReaderRow = d.struct({ alpha: d.f32 });
/** Red where the view's prepass holds a surface, with its normal's z in green. */
const Reader = materialType({
    name: "OrdersReader",
    parameters: ReaderRow,
    defaults: { alpha: 1 },
    readsPrepass: { depth: true, normal: true },
    fragment: (ctx) => {
        "use gpu";
        const seen = std.select(d.f32(0), d.f32(1), prepassDepth(ctx.fragCoord) > 0);
        return d.vec4f(seen, prepassNormal(ctx.fragCoord).z * 0.5 + 0.5, 0, ctx.parameters.alpha);
    },
});
/** Red where the view's prepass holds a surface, asking for depth alone. */
const DepthReader = materialType({
    name: "OrdersDepthReader",
    parameters: ReaderRow,
    defaults: { alpha: 1 },
    readsPrepass: { depth: true },
    fragment: (ctx) => {
        "use gpu";
        const seen = std.select(d.f32(0), d.f32(1), prepassDepth(ctx.fragCoord) > 0);
        return d.vec4f(seen, 0, 0, ctx.parameters.alpha);
    },
});
const skyLayout = backgroundLayout({ sky: { type: "uniform", struct: Tint } });
const plainLayout = backgroundLayout({});
const FOG: Rgba = [0.2, 0.1, 0, 0.5];
const fogLayout = tgpu.bindGroupLayout({ fog: { uniform: Tint } }).$idx(3);
const FogPlugin: Plugin = {
    name: "OrdersFog",
    gpu: {},
    initialize(world) {
        const fog = world.gpu.root.createBuffer(Tint, { value: d.vec4f(...FOG) }).$usage("uniform");
        const group = world.gpu.root.unwrap(world.gpu.root.createBindGroup(fogLayout, { fog }));
        registerFogSource(world, "orders", {
            source: tgpu.fn(
                [FogInput],
                d.vec4f,
            )(() => {
                "use gpu";
                return d.vec4f(fogLayout.$.fog.value);
            }),
            layout: fogLayout,
            bindGroup: () => group,
        });
    },
};

const COLUMNS = 4;
const ROWS = 2;
const CELL = 4;
const WIDTH = COLUMNS * 2 * CELL;
const HEIGHT = ROWS * CELL;
const CLEAR: Rgba = [1, 0, 0, 1];
const PLAIN: Rgba = [0, 0.5, 0, 1];
const turns = { create: () => ({ uploaded: () => {}, abort: false }) };
const stage = {
    create(world: World) {
        const backgrounds = [
            registerBackground(world, {
                name: "orders",
                layout: plainLayout,
                fs: tgpu.fn(
                    [BackgroundContext],
                    d.vec3f,
                )(() => {
                    "use gpu";
                    return d.vec3f(0, 0.5, 0);
                }),
            }),
            registerBackground(world, {
                name: "orders",
                layout: skyLayout,
                bindings: (world) => published(world, "sky"),
                fs: tgpu.fn(
                    [BackgroundContext],
                    d.vec3f,
                )(() => {
                    "use gpu";
                    return d.vec3f(skyLayout.$.sky.value.xyz);
                }),
            }),
        ];
        const images = [0, 1, 2].map(() =>
            registerImage(world, new Blob([new Uint8Array(0)], { type: "image/png" })),
        );
        const receiver = world.create();
        const cameras = [0, 1].map((i) => {
            const eid = world.create();
            world.add(eid, Transform, { translation: [COLUMNS, 1, 10] });
            world.add(eid, Camera, {
                mode: CameraMode.Orthographic,
                size: 1,
                far: 40,
                clearColor: 0xff0000,
                antialias: i,
            });
            world.add(eid, AmbientLight, { brightness: 0 });
            world.add(eid, StandardRenderer);
            world.add(eid, Tonemapping, { method: TonemappingMethod.None });
            attachTexture(world, eid, { width: WIDTH, height: HEIGHT });
            return eid;
        });
        return { backgrounds, images, receiver, cameras };
    },
};
const subjects = gpuApps(
    import.meta.path,
    Array.from({ length: WORLDS }, (_, index) => ({
        defaults: false,
        plugins: [
            StandardRenderingPlugin,
            MeshRenderPlugin,
            ScreenSpaceAmbientOcclusionPlugin,
            MaterialPlugin(Extended),
            MaterialPlugin(Varied),
            MaterialPlugin(Reader),
            MaterialPlugin(DepthReader),
            ...((FIRST + index) % 2 ? [FogPlugin] : []),
            {
                name: "MaterialOrders",
                recovery: "stateless" as const,
                components: [
                    BaseColor,
                    NotShadowCaster,
                    RenderLayers,
                    SpotLight,
                    DirectionalLight,
                    AmbientLight,
                ],
                dependencies: [StandardRenderingPlugin, MeshRenderPlugin],
                initialize(world: World) {
                    world.resource(stage);
                    world.resource(DirectionalLightShadowMap).size = 2048;
                    world.resource(PointShadows).atlas = 1024;
                    world.resource(PointShadows).casters = 1;
                },
                systems: [
                    {
                        name: "material-orders-uploaded",
                        group: "draw" as const,
                        after: [ClearChangeMarksSystem],
                        before: [MeshPreprocessSystem],
                        update: (world: World) => world.resource(turns).uploaded(),
                    },
                    {
                        name: "material-orders-abort",
                        group: "draw" as const,
                        last: true,
                        update(world: World) {
                            if (world.resource(turns).abort) throw new Error("dropped");
                        },
                    },
                ],
            },
        ],
    })),
);

const MODES = [
    AlphaMode.Opaque,
    AlphaMode.Mask(0.5),
    AlphaMode.Mask(0.9),
    AlphaMode.Blend,
    AlphaMode.Premultiplied,
    AlphaMode.Add,
    AlphaMode.Multiply,
    AlphaMode.AlphaToCoverage,
];
const CULLS = ["back", "none", "front"] as const;
const SHAPES = ["plain", "colored", "striped", "both"] as const;
const COLORED: Rgba = [0.5, 1, 0.25, 0.6];
const STRIPE: Rgba = [1, 0.25, 0.5, 1];

/** The orders must reach each of these, or the test holds less than it says. */
const PATHS = [
    "a surface covers another",
    "a blend composites",
    "a shadow falls",
    "a prepass is read",
    "a surface faces away",
    "a cutoff discards",
    "a draw waits for its binding",
    "a late write waits a frame",
    "an entity target names a surface",
    "restore",
];
const reached: Record<string, number> = {};
const reach = (name: string) => {
    reached[name] = (reached[name] ?? 0) + 1;
};

/** One surface as a view meets it. A color of undefined is one this model does not say. */
interface Surface {
    eid: number;
    cell: number;
    front: number;
    type: number;
    color: Rgba | undefined;
    mode: number;
    cutoff: number;
    textured: boolean;
    layers: number;
    casts: boolean;
}
const blends = (mode: number) => mode >= AlphaModeCode.Blend && mode <= AlphaModeCode.Multiply;
const display = (v: number) => {
    const c = Math.min(1, Math.max(0, v));
    return Math.round((c <= 0.0031308 ? c * 12.92 : 1.055 * c ** (1 / 2.4) - 0.055) * 255);
};

/** Plays one World's materials, meshes, bindings, lights and cameras in a random order. Each frame's pixels are those
 * a fresh reading of the World composes, without any of what the renderer keeps. */
async function play(world: World, seed: number, fogged: boolean, warnings: string[]) {
    let state = seed;
    const random = () => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
    const draw = (n: number) => Math.floor(random() * n);
    const pick = <T>(list: readonly T[]): T => list[draw(list.length)]!;
    const log: string[] = [];
    const note = (what: unknown) => log.push(`${log.pop()} ${what}`);
    const fail = (what: string, got: unknown, want: unknown) =>
        expect(got, `${what}; seed: ${seed} after ${log.slice(-30).join(", ")}`).toEqual(want);

    const { root, device } = world.gpu;
    const { backgrounds, images, receiver, cameras } = world.resource(stage);
    const meshes = world.resource(Meshes);
    const standard = world.resource(Materials);
    const extended = world.resource(Extended);
    const own = world.resource(Varied);
    const reader = world.resource(Reader);
    const deep = world.resource(DepthReader);
    const stores = [standard, extended, own, reader, deep] as const;
    const bound = world.resource(live);
    const turn = world.resource(turns);
    const instance = world.storage(MeshInstance);
    const material = world.storage(MeshMaterial);
    // Each World keeps to a few pipelines, whose compilation is most of its time.
    const kinds = [draw(3), draw(5)];
    const modes = [
        pick(MODES),
        pick(MODES.filter(({ kind }) => kind === "opaque" || kind === "mask")),
        pick(MODES.filter(({ kind }) => !["opaque", "mask", "alpha-to-coverage"].includes(kind))),
    ];
    const culls = ["back", pick(CULLS)] as const;
    const channel = () => pick([0, 0.5, 1]);
    const color = (): Rgba => [channel(), channel(), 1, pick([0, 0.3, 0.8, 1, 1])];

    const quad = (shape: (typeof SHAPES)[number]): MeshData => ({
        name: shape,
        vertices: new Float32Array(
            [
                [-0.5, -0.5],
                [0.5, -0.5],
                [0.5, 0.5],
                [-0.5, 0.5],
            ].flatMap(([x, y]) => [x!, y!, 0, x! + 0.5, 0, 0, 1, y! + 0.5]),
        ),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        ...(shape === "colored" || shape === "both"
            ? { color: new Float32Array([COLORED, COLORED, COLORED, COLORED].flat()) }
            : {}),
        ...(shape === "striped" || shape === "both"
            ? {
                  attributes: {
                      stripe: {
                          element: d.vec4f,
                          data: new Float32Array([STRIPE, STRIPE, STRIPE, STRIPE].flat()),
                      },
                  },
              }
            : {}),
    });
    const handles: MeshHandle[] = [];
    const addMesh = () => {
        const shape = pick(SHAPES);
        const handle = meshes.add(quad(shape));
        note(`${shape} ${handle}`);
        handles.push(handle);
    };
    const rows: { of: number; handle: MaterialHandle }[] = [];
    const texels: Rgba[] = [];
    const paint = (at: number) => {
        texels[at] = [channel(), 1, channel(), pick([0, 1, 1])];
        const texture = device.createTexture({
            size: [1, 1],
            format: "rgba8unorm-srgb",
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const [r, g, b, a] = texels[at]!;
        device.queue.writeTexture(
            { texture },
            new Uint8Array([display(r), display(g), display(b), a * 255]),
            {},
            [1, 1],
        );
        const held = world.resource(imageTextures).textures[0];
        if (held[images[at]!]) world.retireGpuResource(held[images[at]!]!);
        held[images[at]!] = texture;
    };
    const values = (of: number) => {
        if (of === 2) return { color: d.vec4f(...color()) };
        if (of >= 3) return { alpha: pick([0, 0.3, 1]) };
        return {
            ...StandardMaterial({
                baseColor: color(),
                baseColorTexture: draw(2) ? pick(images) : -1,
                unlit: true,
            }),
            ...(of === 1 ? { gain: pick([0.5, 1]) } : {}),
        };
    };
    const options = () => ({ alphaMode: pick(modes), cullMode: pick(culls) });
    const addMaterial = () => {
        const of = pick(kinds);
        const handle = stores[of]!.add(values(of) as never, options());
        note(`${of}:${handle.material} ${handle.alphaMode}/${handle.cullMode}`);
        rows.push({ of, handle });
    };
    /** The value each published binding holds. */
    const held = { tint: [1, 1, 1, 1] as Rgba, boost: 1, sky: [0, 0, 0, 1] as Rgba };
    const publish = (name: "tint" | "boost" | "sky") => {
        if (name === "boost") {
            held.boost = pick([0.5, 1]);
            bound.boost = root
                .createBuffer(d.arrayOf(d.f32, 1), [held.boost])
                .$usage("storage") as never;
        } else {
            held[name] = [channel(), 1, channel(), 1];
            bound[name] = root
                .createBuffer(Tint, { value: d.vec4f(...held[name]) })
                .$usage("uniform") as never;
        }
    };
    for (let i = 0; i < 3; i++) paint(i);
    for (let i = 0; i < 2; i++) {
        log.push("mesh");
        addMesh();
        log.push("material");
        addMaterial();
    }
    const wall = meshes.add({ ...quad("plain"), name: "receiver" });
    const chalk = standard.add(StandardMaterial({ perceptualRoughness: 1 }));
    world.add(receiver, Transform, { translation: [6, 1, -4], scale: [4, 2, 1] });
    world.add(receiver, MeshInstance, { mesh: wall });
    world.add(receiver, MeshMaterial, chalk);
    world.add(receiver, NotShadowCaster);
    world.add(receiver, RenderLayers, { mask: 3 });

    let entities: { eid: number; cell: number; front: number; turned: boolean }[] = [];
    let image: { world: ReturnType<World["snapshot"]>; entities: typeof entities } | undefined;
    let light: { eid: number; kind: "sun" | "spot" } | undefined;

    const times = (a: Rgba, b: readonly number[]): Rgba =>
        a.map((value, i) => value * b[i]!) as Rgba;
    /** What each entity shows, from the values its upload reads. */
    function read(): Surface[] {
        return entities.flatMap(({ eid, cell, front, turned }) => {
            const mesh = meshes.get(instance.mesh.get(eid) as MeshHandle);
            if (!mesh) return [];
            const dressed = world.has(eid, MeshMaterial);
            const of = stores[dressed ? material.type.get(eid) : 0]!;
            const row = dressed ? material.material.get(eid) : 0;
            const { alphaMode: mode, alphaCutoff: cutoff } = of.alpha(row);
            const cull = of.cullMode(row);
            // A back face rasterizes only where the row does not cull it.
            if (turned ? cull === CullModeCode.Back : cull === CullModeCode.Front) {
                reach("a surface faces away");
                return [];
            }
            const surface: Surface = {
                eid,
                cell,
                front,
                type: stores.indexOf(of),
                color: undefined,
                mode,
                cutoff,
                textured: false,
                layers: world.has(eid, RenderLayers)
                    ? world.storage(RenderLayers).mask.get(eid)
                    : 1,
                casts: !world.has(eid, NotShadowCaster),
            };
            const from = of.get(row) as Record<string, any>;
            if (of === own) {
                if (!mesh.attributes?.stripe) return [];
                const { x, y, z, w } = from.color;
                surface.color = times([x, y, z, w], STRIPE);
            } else if (of === reader || of === deep) {
                surface.color = [0, turned ? 0 : 1, 0, from.alpha];
            } else if (from.unlit) {
                const { x, y, z, w } = world.storage(BaseColor).color;
                let shown: Rgba = world.has(eid, BaseColor)
                    ? [x.get(eid), y.get(eid), z.get(eid), w.get(eid)]
                    : [from.baseColor.x, from.baseColor.y, from.baseColor.z, from.baseColor.w];
                if (mesh.streams?.color) shown = times(shown, COLORED);
                const at = images.indexOf(from.baseColorTexture);
                surface.textured = at >= 0;
                if (at >= 0) shown = times(shown, texels[at]!);
                if (of === extended) shown = times(shown, [from.gain, from.gain, from.gain, 1]);
                surface.color = shown;
            }
            return [surface];
        });
    }
    /** The surfaces a view draws, once what they bind is resolved at draw. */
    function resolve(surfaces: Surface[]): Surface[] {
        return surfaces.flatMap((surface) => {
            const missing =
                (surface.type === 1 && !bound.tint) || (surface.type === 2 && !bound.boost);
            if (missing) {
                reach("a draw waits for its binding");
                return [];
            }
            if (surface.type === 1 && surface.color)
                return [{ ...surface, color: times(surface.color, held.tint) }];
            if (surface.type === 2)
                return [
                    {
                        ...surface,
                        color: times(surface.color!, [held.boost, held.boost, held.boost, 1]),
                    },
                ];
            return [surface];
        });
    }
    /** Whether a surface writes depth, which the alpha of a cut one decides. */
    const solid = ({ mode, color, cutoff }: Surface) =>
        mode === AlphaModeCode.Opaque ||
        (!blends(mode) && (color === undefined || color[3] >= cutoff));

    function compose(
        surfaces: Surface[],
        seen: Surface | undefined,
        antialias: boolean,
        behind: Rgba,
    ) {
        let shown: Rgba | undefined = behind;
        for (const surface of surfaces.sort((a, b) => a.front - b.front)) {
            let color = surface.color;
            if (surface.type === 4) color = [seen ? 1 : 0, 0, 0, color![3]];
            if (surface.type === 3) {
                reach("a prepass is read");
                color = [seen ? 1 : 0, seen ? (away(seen) ? 0 : 1) : 0.5, 0, color![3]];
            }
            const { mode, cutoff } = surface;
            if (!blends(mode)) {
                let cover = 1;
                if (mode === AlphaModeCode.Mask && color && color[3] < cutoff) {
                    reach("a cutoff discards");
                    continue;
                }
                if (mode === AlphaModeCode.AlphaToCoverage && color) {
                    cover = antialias && !surface.textured ? color[3] : Number(color[3] >= cutoff);
                    if (!cover) continue;
                }
                if (shown !== behind) reach("a surface covers another");
                shown = cover === 1 ? color : undefined;
                continue;
            }
            if (!color || !shown) {
                shown = undefined;
                continue;
            }
            reach("a blend composites");
            const a = color[3];
            const mist = fogged ? FOG : [0, 0, 0, 1];
            const thin = mist[3]!;
            shown = shown.map((under, i) => {
                const c = color[i]!;
                if (mode === AlphaModeCode.Add) return c * thin * a + under;
                if (mode === AlphaModeCode.Multiply)
                    return (1 + (c - 1) * thin) * a * under + under * (1 - a);
                if (mode === AlphaModeCode.Premultiplied)
                    return c * thin + mist[i]! * a + under * (1 - a);
                return (c * thin + mist[i]!) * a + under * (1 - a);
            }) as Rgba;
        }
        return shown;
    }
    const away = ({ eid }: Surface) => entities.find((one) => one.eid === eid)!.turned;

    async function verify(uploaded: Surface[]) {
        const surfaces = resolve(uploaded);
        for (const camera of cameras) {
            if (!world.storage(Camera).active.get(camera)) continue;
            const mask = world.has(camera, RenderLayers)
                ? world.storage(RenderLayers).mask.get(camera)
                : 1;
            const mine = surfaces.filter(({ layers }) => layers & mask);
            const antialias = world.storage(Camera).antialias.get(camera) !== 0;
            const only = world.has(camera, PrepassOnly);
            let behind = CLEAR;
            if (!only && world.has(camera, CameraBackground)) {
                const id = world.storage(CameraBackground).background.get(camera);
                if (id === backgrounds[0]) behind = PLAIN;
                if (id === backgrounds[1] && bound.sky) behind = held.sky;
            }
            const { rgba } = await captureTexture(world, camera);
            const view = cameraView(world, camera)!;
            const named = view.entities
                ? new Uint32Array(
                      (
                          await probeTexture(
                              world,
                              world.resource(viewTargetsKey).entities.get(camera)!.texture,
                          )
                      ).bytes,
                  )
                : undefined;
            for (let cell = 0; cell < COLUMNS * ROWS; cell++) {
                const column = cell % COLUMNS;
                const row = Math.floor(cell / COLUMNS);
                const at = ((ROWS - 1 - row) * CELL + 1) * WIDTH + column * CELL + 1;
                const here = mine.filter((surface) => surface.cell === cell);
                const front = here.filter(solid).sort((a, b) => b.front - a.front)[0];
                const what = `camera ${camera} cell ${cell} ${JSON.stringify(here)}`;
                const want = only ? behind : compose(here, front, antialias, behind);
                if (want) {
                    const due = want.slice(0, 3).map(display);
                    const got = [...rgba.subarray(at * 4, at * 4 + 3)];
                    if (due.some((value, i) => Math.abs(value - got[i]!) > 3)) fail(what, got, due);
                }
                if (named) {
                    const due = front?.eid ?? 0xffffffff;
                    if (front) reach("an entity target names a surface");
                    if (named[at] !== due) fail(`${what} entity`, named[at], due);
                }
                if (only) continue;
                // The light throws the back layer's shadow four columns right, and the front one's five.
                const casters = surfaces.filter(
                    (surface) =>
                        surface.casts &&
                        surface.layers & 1 &&
                        solid(surface) &&
                        Math.floor(surface.cell / COLUMNS) === row &&
                        (surface.cell % COLUMNS) + surface.front === column,
                );
                const shaded = !light || !(mask & 1) || casters.length > 0;
                if (light && casters.length) reach("a shadow falls");
                const lit = rgba[(at + COLUMNS * CELL) * 4]!;
                if (lit > 60 !== !shaded)
                    fail(
                        `${light?.kind} on camera ${camera} cell ${cell} under ${JSON.stringify(casters)}`,
                        lit,
                        shaded ? "dark" : "lit",
                    );
            }
        }
        const unknown = warnings
            .splice(0)
            .filter(
                (message) =>
                    !/^\[shallot\] Pipeline "|binding "(tint|boost|sky)" not published|has no attribute "stripe"/.test(
                        message,
                    ),
            );
        if (unknown.length) fail("warnings", unknown, []);
    }
    let wanted: Surface[] = [];
    async function frame(late?: () => void) {
        turn.uploaded = () => {
            wanted = read();
            late?.();
        };
        world.step(draw(3) ? 0 : 1 / 60);
        turn.uploaded = () => {};
        await verify(wanted);
    }

    const some = () => (entities.length ? pick(entities) : undefined);
    const events: Record<string, () => void | Promise<void>> = {
        spawn() {
            // Half join a cell already held, whose surfaces then meet.
            const cell = entities.length && draw(2) ? some()!.cell : draw(COLUMNS * ROWS);
            const front = draw(2);
            if (entities.some((one) => one.cell === cell && one.front === front)) return;
            const eid = world.create();
            const turned = draw(4) === 0;
            const { handle } = pick(rows);
            note(`${eid} at ${cell}/${front}${turned ? " turned" : ""}`);
            world.add(eid, Transform, {
                translation: [(cell % COLUMNS) + 0.5, Math.floor(cell / COLUMNS) + 0.5, front],
                scale: [0.9, 0.9, 1],
                ...(turned ? { rotation: [0, 1, 0, 0] as const } : {}),
            });
            world.add(eid, MeshInstance, { mesh: pick(handles) });
            if (draw(12)) world.add(eid, MeshMaterial, handle);
            entities.push({ eid, cell, front, turned });
        },
        destroy() {
            const one = some();
            if (!one) return;
            note(one.eid);
            world.destroy(one.eid);
            entities = entities.filter((other) => other !== one);
        },
        dress() {
            const eid = some()?.eid;
            if (eid === undefined) return;
            const { handle } = pick(rows);
            note(`${eid} ${handle.type}:${handle.material}`);
            if (!world.has(eid, MeshMaterial)) return world.add(eid, MeshMaterial, handle);
            material.type.set(eid, handle.type);
            material.material.set(eid, handle.material);
            // The row owns these, so what an entity says of them is replaced.
            material.alphaMode.set(eid, draw(7));
            material.cullMode.set(eid, draw(3));
        },
        reshape() {
            const eid = some()?.eid;
            if (eid === undefined) return;
            const mesh = pick(handles);
            note(`${eid} ${mesh}`);
            instance.mesh.set(eid, mesh);
        },
        /** Changes what an entity already holds beside its material. */
        tag() {
            const eid = some()?.eid;
            if (eid === undefined) return;
            note(eid);
            if (!world.has(eid, BaseColor)) world.add(eid, BaseColor, { color: [1, 1, 1, 1] });
            else world.storage(BaseColor).color.set(eid, ...color());
            if (world.has(eid, RenderLayers))
                world.storage(RenderLayers).mask.set(eid, 1 + draw(3));
        },
        member() {
            const eid = some()?.eid;
            if (eid === undefined) return;
            const [type, value] = pick<[any, any]>([
                [BaseColor, { color: color() }],
                [RenderLayers, { mask: 1 + draw(3) }],
                [NotShadowCaster, undefined],
                [MeshMaterial, pick(rows).handle],
            ]);
            note(`${eid} ${world.has(eid, type) ? "-" : "+"}${Object.keys(value ?? {})}`);
            if (world.has(eid, type)) world.remove(eid, type);
            else world.add(eid, type, value);
        },
        mesh() {
            if (handles.length < 6) addMesh();
        },
        unmesh() {
            if (handles.length < 3) return;
            const [handle] = handles.splice(draw(handles.length), 1);
            note(handle);
            meshes.remove(handle!);
        },
        material() {
            if (rows.length < 10) addMaterial();
        },
        unmaterial() {
            if (rows.length < 4) return;
            const [{ of, handle }] = rows.splice(draw(rows.length), 1) as [(typeof rows)[number]];
            note(`${of}:${handle.material}`);
            stores[of]!.remove(handle);
        },
        shade() {
            const worn = rows.filter(({ handle }) =>
                entities.some(
                    ({ eid }) =>
                        world.has(eid, MeshMaterial) &&
                        material.type.get(eid) === handle.type &&
                        material.material.get(eid) === handle.material,
                ),
            );
            const { of, handle } = pick(worn.length ? worn : rows);
            const what = draw(3);
            stores[of]!.update(
                handle,
                (what ? values(of) : {}) as never,
                what < 2 ? options() : undefined,
            );
            note(`${of}:${handle.material} ${what} ${handle.alphaMode}/${handle.cullMode}`);
        },
        paint() {
            const at = draw(3);
            note(at);
            paint(at);
        },
        bind() {
            const name = pick(["tint", "boost", "sky"] as const);
            const drop = bound[name] && draw(3) === 0;
            note(`${drop ? "-" : "+"}${name}`);
            if (drop) bound[name] = undefined;
            else publish(name);
        },
        light() {
            if (light) world.destroy(light.eid);
            const kind = pick(["sun", "spot", undefined] as const);
            note(kind);
            light = undefined;
            if (!kind) return;
            const eid = world.create();
            light = { eid, kind };
            const sun = kind === "sun";
            world.add(eid, Transform, {
                translation: sun ? [0, 0, 0] : [-38, 1, 40],
                rotation: lookAtRotation(0, 0, 0, 1, 0, -1),
            });
            if (sun)
                world.add(eid, DirectionalLight, {
                    illuminance: 30_000,
                    shadowMapsEnabled: 1,
                    maximumDistance: 16,
                    numCascades: 1,
                    firstCascadeFarBound: 16,
                });
            else
                world.add(eid, SpotLight, {
                    intensity: 1e9,
                    range: 200,
                    innerAngle: 0.1,
                    outerAngle: 0.12,
                    shadowMapsEnabled: 1,
                });
        },
        camera() {
            const camera = pick(cameras);
            const { antialias, active } = world.storage(Camera);
            const what = pick([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8]);
            note(`${camera} ${what}`);
            const toggle = (type: any, value?: any) =>
                world.has(camera, type)
                    ? world.remove(camera, type)
                    : world.add(camera, type, value);
            if (what === 0) {
                antialias.set(camera, 1 - antialias.get(camera));
                if (world.has(camera, EntityPrepass)) world.remove(camera, EntityPrepass);
            }
            if (what === 1) active.set(camera, 1 - active.get(camera));
            if (what === 2) toggle(PrepassOnly);
            if (what === 3) toggle(NormalPrepass);
            if (what === 4) toggle(BaseColorPrepass);
            if (what === 5 && !antialias.get(camera)) toggle(EntityPrepass);
            if (what === 6) toggle(ScreenSpaceAmbientOcclusion);
            if (what === 7) toggle(RenderLayers, { mask: 1 + draw(3) });
            if (what === 8) toggle(DepthPrepass);
        },
        backdrop() {
            const camera = pick(cameras);
            const background = pick([0, ...backgrounds]);
            note(`${camera} ${background}`);
            if (world.has(camera, CameraBackground))
                world.storage(CameraBackground).background.set(camera, background);
            else world.add(camera, CameraBackground, { background });
        },
        snapshot() {
            // A light it held would be restored under an eid this does not know.
            if (light) return;
            image = { world: world.snapshot(), entities: [...entities] };
        },
        restore() {
            if (!image || light) return;
            reach("restore");
            world.restore(image.world);
            entities = [...image.entities];
        },
        drop() {
            turn.abort = true;
            try {
                expect(() => world.step(0)).toThrow("dropped");
            } finally {
                turn.abort = false;
            }
        },
        frame: () => frame(),
        /** Writes a draw system makes after upload, which the next frame's upload carries. */
        async late() {
            const what = pick([
                "dress",
                "reshape",
                "shade",
                "shade",
                "shade",
                "tag",
                "tag",
                "spawn",
            ]);
            note(what);
            await frame(() => {
                reach("a late write waits a frame");
                void events[what]!();
            });
        },
    };
    const often: Record<keyof typeof events, number> = {
        ...{ spawn: 7, destroy: 1, dress: 1, reshape: 1, tag: 1, member: 2 },
        ...{ mesh: 1, unmesh: 1, material: 2, unmaterial: 1, shade: 2, paint: 1 },
        ...{ bind: 2, light: 1, camera: 4, backdrop: 1 },
        ...{ snapshot: 1, restore: 1, drop: 1, late: 6, frame: 5 },
    };
    const order = Object.entries(often).flatMap(([name, times]) => Array(times).fill(name));
    let step = 0;
    /** Plays on to a step, from wherever an earlier part stopped. */
    return async (until: number) => {
        for (; step < until; step++) {
            const name = pick(order);
            log.push(name);
            await events[name]!();
        }
        if (step < STEPS) return;
        log.push("frame");
        await frame();
    };
}

for (let index = 0; index < WORLDS; index++) {
    const warnings: string[] = [];
    let world: ReturnType<typeof play> | undefined;
    for (let part = 1; part <= PARTS; part++)
        test(`each frame shows its materials as their last upload holds them: ${index + 1} of ${WORLDS}, part ${part}`, async () => {
            using _warn = spyOn(console, "warn").mockImplementation((...said: unknown[]) => {
                warnings.push(said.join(" "));
            });
            const seed = FIRST + index;
            world ??= play(subjects()[index]!.world, seed, seed % 2 === 1, warnings);
            await (await world)((STEPS * part) / PARTS);
        });
}

test("the generated orders reach each path they are for", () => {
    for (const path of PATHS) expect(reached[path] ?? 0, path).toBeGreaterThan(0);
});
