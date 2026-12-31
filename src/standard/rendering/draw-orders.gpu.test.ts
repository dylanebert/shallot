import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import tgpu from "typegpu";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { type Mesh, Meshes, type MeshHandle, MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    attachView,
    Camera,
    cameraView,
    globalTransformTable,
    NotShadowCaster,
    RenderContext,
    RenderLayers,
} from "../../core/rendering";
import { CULL_VOLUME_FLOATS } from "../../core/rendering/frustum";
import { GlobalTransform, Transform } from "../../core/transform";
import {
    ClearChangeMarksSystem,
    component,
    f32,
    i32,
    lookAtRotation,
    precompile,
    vec2,
    vec4,
    type World,
} from "../../engine";
import { probeBuffer } from "../../engine/runtime";
import {
    AlphaMode,
    BaseColor,
    MaterialPlugin,
    Materials,
    MaterialTypes,
    MeshInstanceInput,
    MeshMaterial,
    MeshRenderPlugin,
    materialLayout,
    materialType,
    materialTypeId,
    type ProducerTable,
    registerProducerTable,
    StandardMaterial,
} from "./index";
import { instanceData, instanceDataTable } from "./instance-data";
import { type MaterialHandle, pipelineKey } from "./material-type";
import { MeshDrawBuffers, MeshPreprocessSystem, meshInstanceTable } from "./preprocess";
import { type Draw, Draws } from "./registry";

setDefaultTimeout(TIMEOUT.gpu);
const WORLDS = Number(process.env.DRAW_ORDERS ?? 10);
const FIRST = Number(process.env.DRAW_ORDERS_FROM ?? 1);
const STEPS = 160;

const Tint = component("DrawOrdersTint", { color: vec4 });
const Flag = component("DrawOrdersFlag", {});
const Surface = component("DrawOrdersSurface", { mode: vec2, cull: f32, image: i32 });
const TintFields = d.struct({ color: d.vec4f });
const white = () => {
    "use gpu";
    return d.vec4f(1);
};
/** Reads a mesh attribute, which only some meshes have, and two components of each instance. */
const Striped = materialType({
    name: "DrawOrdersStriped",
    layout: materialLayout(
        d.struct({ value: d.f32 }),
        { stripe: { type: "attribute", element: d.f32 } },
        { instanceData: [instanceData(Tint, TintFields), instanceData(Flag)] },
    ),
    defaults: { value: 0 },
    fragment: white,
});

const SurfaceRow = d.struct({ mode: d.vec2f, cull: d.f32, image: d.i32 });
const surfaceLayout = tgpu.bindGroupLayout({
    parameters: { storage: d.arrayOf(SurfaceRow), access: "readonly" },
    rows: { storage: d.arrayOf(d.vec2u), access: "readonly" },
    instances: { storage: d.arrayOf(MeshInstanceInput), access: "mutable" },
    params: { uniform: d.vec2u },
});
const surfaceKernel = tgpu.computeFn({
    workgroupSize: [64],
    in: { gid: d.builtin.globalInvocationId },
})((args) => {
    "use gpu";
    if (args.gid.x >= surfaceLayout.$.params.x) return;
    const row = surfaceLayout.$.rows[args.gid.x].y;
    if (surfaceLayout.$.instances[row].materialType !== surfaceLayout.$.params.y) return;
    const source = surfaceLayout.$.parameters[surfaceLayout.$.instances[row].material];
    surfaceLayout.$.instances[row].alphaMode = d.u32(source.mode.x);
    surfaceLayout.$.instances[row].alphaCutoff = source.mode.y;
    surfaceLayout.$.instances[row].cullMode = d.u32(source.cull);
});
/** Rows owned by the entities that hold Surface, each giving its consumers their alpha and cull modes on the GPU. */
const surfaces = {
    create(world: World) {
        const table = world.table("draw-orders-surfaces", SurfaceRow);
        table.bindComponent(Surface, { mode: "mode", cull: "cull", image: "image" });
        const pipeline = world.gpu.root.createComputePipeline({ compute: surfaceKernel });
        precompile(world, "draw-orders-surfaces", () => [world.gpu.root.unwrap(pipeline)]);
        const params = world.gpu.root.createBuffer(d.vec2u).$usage("uniform");
        let pipelineKeys = 1;
        const alphaMode = (row: number) => table.view.getFloat32(row * table.rowBytes, true);
        const cullMode = (row: number) => table.view.getFloat32(row * table.rowBytes + 8, true);
        return {
            table,
            get pipelineKeys() {
                return pipelineKeys;
            },
            alphaMode,
            cullMode,
            image: (row: number) => table.view.getInt32(row * table.rowBytes + 12, true),
            publish() {
                for (const eid of world.query([Surface])) {
                    const row = table.rowIndex(eid);
                    if (cullMode(row) > 2) continue;
                    pipelineKeys |= 1 << pipelineKey(KEYS[alphaMode(row)]!, cullMode(row));
                }
                const instances = meshInstanceTable(world);
                if (!instances.count) return;
                params.write(d.vec2u(instances.count, materialTypeId(world, Surfaced)));
                const group = world.gpu.root.createBindGroup(surfaceLayout, {
                    parameters: table.typed,
                    rows: instances.activeRowsTyped!,
                    instances: instances.typed,
                    params,
                } as never);
                const pass = world.frameEncoder()!.beginComputePass();
                pass.setPipeline(world.gpu.root.unwrap(pipeline));
                pass.setBindGroup(0, world.gpu.root.unwrap(group));
                pass.dispatchWorkgroups(Math.ceil(instances.count / 64));
                pass.end();
            },
        };
    },
};
const Surfaced = materialType({
    name: "DrawOrdersSurfaced",
    layout: materialLayout(SurfaceRow, { image: { type: "image", field: "image" } }),
    source: surfaces,
    defaults: { mode: d.vec2f(0, 0.5), cull: 0, image: -1 },
    fragment: white,
});

const turns = { create: () => ({ uploaded: () => {}, abort: false }) };
const subjects = gpuApps(
    import.meta.path,
    Array.from({ length: WORLDS }, () => ({
        defaults: false,
        plugins: [
            MeshRenderPlugin,
            // The type of an instance without a material, as StandardRenderingPlugin registers it.
            {
                name: "DrawOrdersDefault",
                initialize: (world: World) => void world.resource(Materials),
            },
            MaterialPlugin(Striped),
            MaterialPlugin(Surfaced),
            {
                name: "DrawOrders",
                dependencies: [MeshRenderPlugin],
                recovery: "stateless" as const,
                components: [Tint, Flag, Surface, NotShadowCaster],
                warm(world: World) {
                    // A mesh that sizes its own draws has their pipeline compiled while the World warms.
                    const meshes = world.resource(Meshes);
                    const buffer = world.gpu.device.createBuffer({
                        size: 4,
                        usage: GPUBufferUsage.STORAGE,
                    });
                    world.own(buffer);
                    meshes.add({ ...[...meshes.values()][0]!, indirectIndexCount: { buffer } });
                    instanceDataTable(world, meshInstanceTable(world));
                },
                systems: [
                    {
                        name: "draw-orders-uploaded",
                        group: "draw" as const,
                        after: [ClearChangeMarksSystem],
                        before: [MeshPreprocessSystem],
                        update(world: World) {
                            world.resource(surfaces).publish();
                            world.resource(turns).uploaded();
                        },
                    },
                    {
                        name: "draw-orders-abort",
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
    { warmFrame: false },
);

const MODES = [
    AlphaMode.Opaque,
    AlphaMode.Mask(0.25),
    AlphaMode.Blend,
    AlphaMode.Premultiplied,
    AlphaMode.Add,
    AlphaMode.Multiply,
    AlphaMode.AlphaToCoverage,
];
/** The pipeline each alpha mode code draws with; Premultiplied and Add share one. */
const KEYS = [0, 1, 2, 3, 3, 4, 5];
const CULLS = ["back", "none", "front"] as const;
/** Cull codes a source publishes, the last of which names none and wraps when multiplied. */
const CODES = [0, 0, 1, 2, 2 ** 31];
const IMAGES = [-1, 0, 1, 2];
const NONE = 0xffffffff;
const REPLACED = new Set([
    "shallot-draw-args",
    "shallot-mesh-preprocess-counts",
    "shallot-packed-eids",
    "shallot-transparent-eids",
    "shallot-transparent-args",
    "shallot-mesh-bounds",
    "material-instance-data",
]);

/** The orders must reach each of these, or the test holds less than it says. */
const PATHS = [
    "a mesh sizes its own draw",
    "a view leaves an instance out",
    "a shadow view draws",
    "a producer row is drawn",
    "an instance carries component data",
    "a mesh lacks what its material reads",
    "a crowd joins",
    "restore",
];
const reached: Record<string, number> = {};
const reach = (name: string) => {
    reached[name] = (reached[name] ?? 0) + 1;
};

interface Producer {
    table: ProducerTable;
    meshes: MeshHandle[];
    materials: MaterialHandle[];
    rows: (d.Infer<typeof MeshInstanceInput> & { x: number; scale: number })[];
    count: number;
}
type Volume = { mask: number; shadow: boolean; planes: Float32Array };
type Instance = { eid: number; bounds: number[]; layers: number };
/** What one frame should draw, as its upload holds it: every pair with an instance, and those with a transform. */
interface Wanted {
    pairs: Map<string, { mesh: MeshHandle; instances: Instance[] }>;
    /** Each standard row's image. */
    images: (number | undefined)[];
    /** Whether each instance holds BaseColor, Tint and Flag, and the first two's fields. */
    data: Map<number, { held: boolean[]; fields: number[][] }>;
    warnings: Set<string>;
    /** Entities naming a row whose holder is gone. They keep no draw; whether one shared with others shows them is unsaid. */
    orphans: Set<number>;
}

/** Plays one World's entities, materials, meshes, views, producers and recovery in a random order. Each submitted
 * draw's indirect records and packed instances are those a fresh reading of the World asks for. */
async function play(world: World, seed: number, warnings: string[]) {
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
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed} after ${log.slice(-30).join(", ")}`).toEqual(want);
    };

    const { root, device } = world.gpu;
    const meshes = world.resource(Meshes);
    const standard = world.resource(Materials);
    const striped = world.resource(Striped);
    const surface = world.resource(surfaces);
    const surfaced = materialTypeId(world, Surfaced);
    const instance = world.storage(MeshInstance);
    const material = world.storage(MeshMaterial);
    const turn = world.resource(turns);

    // Each of the pack's buffers is replaced as it grows, and the one before it freed.
    const held = new Map<string, Set<GPUBuffer>>();
    const create = device.createBuffer.bind(device);
    device.createBuffer = (descriptor) => {
        const buffer = create(descriptor);
        const { label } = descriptor;
        if (!label || !REPLACED.has(label)) return buffer;
        const live = held.get(label) ?? new Set();
        held.set(label, live.add(buffer));
        const destroy = buffer.destroy.bind(buffer);
        buffer.destroy = () => {
            live.delete(buffer);
            return destroy();
        };
        return buffer;
    };

    const base = [...meshes.values()][0]!;
    const stripe = root.createBuffer(d.arrayOf(d.f32, 4)).$usage("storage");
    const counts = [0, 1].map(() => {
        const buffer = device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        world.own(buffer);
        return { buffer, values: new Uint32Array(4) };
    });
    const handles: MeshHandle[] = [];
    const dead: MeshHandle[] = [];
    const removed: Mesh[] = [];
    const assets: { of: typeof standard | typeof striped; handle: MaterialHandle }[] = [];
    let entities: number[] = [];
    let views: number[] = [];
    const producers: Producer[] = [];
    let image:
        | { world: ReturnType<World["snapshot"]>; entities: number[]; views: number[] }
        | undefined;
    const warned = new Set<string>();

    const addMesh = () => {
        const count = draw(2) ? undefined : pick(counts);
        const again = draw(3) ? undefined : pick(removed);
        const mesh: Mesh = again ?? {
            ...base,
            name: `mesh-${draw(4)}`,
            indexBase: draw(9) * 3,
            indexCount: 3 + draw(4) * 3,
            bounds: draw(5) ? [draw(3) - 1, 0, 0, 0.5 + draw(2)] : undefined,
            ...(draw(3) ? { attributes: { stripe } } : {}),
            ...(count && { indirectIndexCount: { buffer: count.buffer, offset: draw(4) * 4 } }),
        };
        const handle = meshes.add(mesh);
        note(handle);
        handles.push(handle);
    };
    const assetOf = (of: MaterialHandle) => assets.find(({ handle }) => handle === of)!;
    const options = () => ({
        alphaMode: pick(MODES),
        cullMode: log.length < STEPS / 4 ? "back" : pick(CULLS),
    });
    const addMaterial = () => {
        const of = draw(4) ? standard : striped;
        const handle =
            of === standard
                ? standard.add(StandardMaterial({ baseColorTexture: pick(IMAGES) }), options())
                : striped.add({ value: 0 }, options());
        note(`${handle.type}:${handle.material}`);
        assets.push({ of, handle });
    };
    /** A type and row an entity can name: an asset's, a Surface row or one no table has. */
    const choose = (): { type: number; material: number } => {
        const kind = draw(8);
        const rows = [...world.query([Surface])];
        if (kind < 2 && rows.length)
            return { type: surfaced, material: surface.table.rowIndex(pick(rows)) };
        if (kind === 2)
            return pick([
                { type: 0, material: 5000 },
                { type: 99, material: 0 },
                { type: 0, material: 0 },
            ]);
        const { type, material } = pick(assets).handle;
        return { type, material };
    };
    const anyMesh = () => (draw(8) || !dead.length ? pick(handles) : pick(dead));
    const place = (): [number, number, number] => [draw(9) - 4, 0, -draw(3) * 4];

    for (let i = 0; i < 2; i++) {
        log.push("mesh");
        addMesh();
        log.push("material");
        addMaterial();
    }

    const holderOf = (at: number) =>
        [...world.query([Surface])].find((eid) => surface.table.rowIndex(eid) === at);
    let images: Wanted["images"] = [];
    /** A row's image ids, alpha code and cull code, or undefined where no such row draws. */
    function row(type: number, at: number) {
        const { types, sources } = world.resource(MaterialTypes);
        if (type >= types.length || at >= Math.max(1, sources[type]!.table.capacity)) return;
        if (type === surfaced) {
            const holder = holderOf(at);
            const { mode, cull, image } = world.storage(Surface);
            if (holder === undefined || cull.get(holder) > 2) return;
            return {
                images: `${image.get(holder)}`,
                alpha: mode.x.get(holder),
                cull: cull.get(holder),
            };
        }
        const of = type === 0 ? standard : striped;
        const values = of.get(at);
        return {
            // Rows no material wrote hold zeros, so they are a batch of their own.
            images: type ? "" : `${images[at] ?? "unwritten"}`,
            alpha: values ? of.alphaMode(at) : 0,
            cull: values ? of.cullMode(at) : 0,
        };
    }
    const keyOf = (type: number, images: string, alpha: number, cull: number, mesh: number) =>
        `${type}/${images}/${alpha}/${cull}/${mesh}`;
    const lacks = (type: number, mesh: Mesh) =>
        type === materialTypeId(world, Striped) && !mesh.attributes?.stripe;

    function want(): Wanted {
        images = [];
        for (let at = 0, values = standard.get(at); values; values = standard.get(++at))
            images.push(values.baseColorTexture);
        const pairs: Wanted["pairs"] = new Map();
        const said: Wanted["warnings"] = new Set();
        const orphans = new Set<number>();
        const data: Wanted["data"] = new Map();
        for (const eid of world.query([MeshInstance])) {
            const held = [BaseColor, Tint, Flag].map((type) => world.has(eid, type));
            const fields = [BaseColor, Tint].map((type, i) => {
                const { x, y, z, w } = world.storage(type).color;
                return [x, y, z, w].map((lane) => (held[i] ? lane.get(eid) : 0));
            });
            data.set(eid, { held, fields });
        }
        for (const eid of world.query([MeshInstance])) {
            const handle = instance.mesh.get(eid) as MeshHandle;
            const mesh = meshes.get(handle);
            if (!mesh) continue;
            const type = material.type.get(eid);
            if (lacks(type, mesh)) {
                said.add(
                    `standard: draw "mesh:material:DrawOrdersStriped:${mesh.name}:${handle % 2 ** 20}" skipped — mesh "${mesh.name}" has no attribute "stripe" that material type "DrawOrdersStriped" reads`,
                );
                continue;
            }
            const from = row(type, material.material.get(eid));
            if (!from) {
                if (type === surfaced && !holderOf(material.material.get(eid))) orphans.add(eid);
                continue;
            }
            const key = keyOf(type, from.images, KEYS[from.alpha]!, from.cull, handle);
            let pair = pairs.get(key);
            if (!pair) pairs.set(key, (pair = { mesh: handle, instances: [] }));
            if (!world.has(eid, GlobalTransform)) continue;
            const { x, y, z, w } = instance.cullBounds;
            pair.instances.push({
                eid,
                bounds: [x, y, z, w].map((lane) => lane.get(eid)),
                layers: world.has(eid, RenderLayers)
                    ? world.storage(RenderLayers).mask.get(eid)
                    : 1,
            });
        }
        return { pairs, images, data, warnings: said, orphans };
    }

    function volumes(): Volume[] {
        const { viewCount, cullVolumeStaging, cullVolumeWords } = world.resource(RenderContext);
        // Without a camera, one unculled list stands in.
        return Array.from({ length: viewCount }, (_, slot) => {
            const at = slot * CULL_VOLUME_FLOATS;
            return {
                shadow: cullVolumeStaging[at + 1] !== 0,
                mask: cullVolumeWords[at + 2]!,
                planes: cullVolumeStaging.slice(at + 4, at + 28),
            };
        });
    }
    /** Whether a view keeps a sphere: yes, no, or undefined within rounding of its edge. */
    function inside(
        volume: Volume | undefined,
        sphere: number[],
        at: ArrayLike<number>,
        scale: ArrayLike<number>,
        layers: number,
        caster: boolean,
    ): boolean | undefined {
        if (!volume) return true;
        if (volume.shadow && !caster) return false;
        if (!(volume.mask & layers)) return false;
        const radius = sphere[3]! * Math.max(...[0, 1, 2].map((i) => Math.abs(scale[i] as number)));
        let least = Number.POSITIVE_INFINITY;
        for (let plane = 0; plane < 6; plane++) {
            let distance = volume.planes[plane * 4 + 3]! + radius;
            // Nothing here turns, so a local center only scales and moves.
            for (let i = 0; i < 3; i++)
                distance += volume.planes[plane * 4 + i]! * (at[i]! + sphere[i]! * scale[i]!);
            least = Math.min(least, distance);
        }
        return Math.abs(least) < 1e-3 ? undefined : least >= 0;
    }
    const sphereOf = (mesh: Mesh, over: number[]) =>
        over[3]! >= 0 ? over : (mesh.bounds ?? [0, 0, 0, 1e30]);
    const indexCount = (mesh: Mesh) => {
        const source = mesh.indirectIndexCount;
        if (!source) return mesh.indexCount;
        const { values } = counts.find(({ buffer }) => buffer === source.buffer)!;
        return Math.min(mesh.indexCount, values[source.offset! / 4]!);
    };

    async function verify(wanted: Wanted, kept: Volume[]) {
        images = wanted.images;
        const buffers = world.resource(MeshDrawBuffers);
        const transforms = globalTransformTable(world);
        const instances = meshInstanceTable(world);
        const store = instanceDataTable(world, instances);
        /** The images a draw binds: a Surface row's from its last upload, which its holder may have outlived. */
        const bound = ({ type, material: at }: Draw["material"]) =>
            type === surfaced ? `${surface.image(at)}` : row(type, at)!.images;
        const drawn = new Map<string, Draw>();
        const produced: [Producer, Draw, string][] = [];
        for (const item of world.resource(Draws)) {
            const key = keyOf(
                item.material.type,
                bound(item.material),
                item.alphaPipelineKey,
                item.cullMode ?? 0,
                item.mesh,
            );
            const producer = producers.find(({ table }) =>
                item.name.startsWith(`producer:${table.name}:`),
            );
            if (producer) produced.push([producer, item, key]);
            else {
                check(`${key} is drawn once`, drawn.has(key), false);
                drawn.set(key, item);
            }
        }
        check("draws", [...drawn.keys()].sort(), [...wanted.pairs.keys()].sort());
        for (const producer of producers) {
            const declared = producer.meshes.flatMap((mesh) => {
                const live = meshes.get(mesh);
                if (!live) return [];
                return producer.materials.flatMap(({ type, material: at, alphaMode, cullMode }) => {
                    if (lacks(type, live)) return [];
                    return [keyOf(type, row(type, at)!.images, KEYS[alphaMode]!, cullMode, mesh)];
                });
            });
            check(
                `draws of ${producer.table.name}`,
                produced.flatMap(([of, , key]) => (of === producer ? [key] : [])).sort(),
                [...new Set(declared)].sort(),
            );
        }
        const [records, packed, placed, extra] = await Promise.all([
            buffers.drawArgs ? probeBuffer(world, root.unwrap(buffers.drawArgs)) : undefined,
            buffers.packedEids ? probeBuffer(world, root.unwrap(buffers.packedEids)) : undefined,
            probeBuffer(world, transforms.buffer),
            probeBuffer(world, store.buffer),
        ]);
        const args = new Uint32Array(records?.bytes ?? []);
        const list = new Uint32Array(packed?.bytes ?? []);
        const xforms = new Float32Array(placed.bytes);
        /** The instances one draw's record names in one view, each as its four words. */
        const read = (what: string, item: Draw, slot: number) => {
            const mesh = meshes.get(item.mesh)!;
            const at = (item.args.offset! + slot * item.args.viewStride!) / 4;
            const [indices, count, first, vertex, start] = args.subarray(at, at + 5);
            check(
                `${what} record in view ${slot}`,
                [indices, first, vertex],
                [indexCount(mesh), mesh.indexBase, 0],
            );
            if (mesh.indirectIndexCount) reach("a mesh sizes its own draw");
            return Array.from({ length: count! }, (_, i) =>
                Array.from(list.subarray((start! + i) * 4, (start! + i + 1) * 4)),
            ).sort((a, b) => a[0]! - b[0]! || a[1]! - b[1]!);
        };
        const slots = Math.max(1, kept.length);
        for (let slot = 0; slot < slots; slot++) {
            const volume = kept[slot];
            for (const [key, { mesh, instances: due }] of wanted.pairs) {
                const got = read(key, drawn.get(key)!, slot).filter(
                    ([eid]) => !wanted.orphans.has(eid!),
                );
                const expected = due.flatMap(({ eid, bounds, layers }) => {
                    const at = transforms.rowIndex(eid) * 12;
                    const seen = inside(
                        volume,
                        sphereOf(meshes.get(mesh)!, bounds),
                        xforms.subarray(at, at + 3),
                        xforms.subarray(at + 8, at + 11),
                        layers,
                        !world.has(eid, NotShadowCaster),
                    );
                    if (seen === false) reach("a view leaves an instance out");
                    if (seen === undefined && !got.some((words) => words[0] === eid)) return [];
                    if (seen === false) return [];
                    return [[eid, transforms.rowIndex(eid), instances.rowIndex(eid) + 1, 0]];
                });
                check(
                    `${key} in view ${slot}`,
                    got,
                    expected.sort((a, b) => a[0]! - b[0]!),
                );
                if (got.length && volume?.shadow) reach("a shadow view draws");
            }
            for (const [producer, item, key] of produced) {
                const got = read(item.name, item, slot);
                const expected = producer.rows
                    .slice(0, Math.min(producer.count, producer.table.capacity))
                    .flatMap((of, at) => {
                        const from = row(of.materialType, of.material);
                        const blended = of.alphaMode >= 2 && of.alphaMode <= 5;
                        if (!from || blended || of.alphaMode > 6 || of.cullMode > 2) return [];
                        const mine = keyOf(
                            of.materialType,
                            from.images,
                            KEYS[of.alphaMode]!,
                            of.cullMode,
                            of.mesh,
                        );
                        if (mine !== key) return [];
                        const { x, y, z, w } = of.cullBounds;
                        const seen = inside(
                            volume,
                            sphereOf(meshes.get(item.mesh)!, [x, y, z, w]),
                            [of.x, 0, 0],
                            [of.scale, of.scale, of.scale],
                            1,
                            !(of.flags & 1),
                        );
                        if (seen === undefined && !got.some((words) => words[1] === at)) return [];
                        if (seen === false) return [];
                        reach("a producer row is drawn");
                        return [[NONE, at, at + 1, 0]];
                    });
                check(`${item.name} in view ${slot}`, got, expected);
            }
        }
        const words = new Uint32Array(extra.bytes);
        const floats = new Float32Array(extra.bytes);
        const word = (name: string) =>
            d.memoryLayoutOf(store.record, (record: any) => record[name]).offset / 4;
        for (const [eid, { held, fields }] of wanted.data) {
            const payload = words[instances.rowIndex(eid)]!;
            check(`${eid} has a payload`, payload > 0, held.includes(true));
            if (!payload) continue;
            reach("an instance carries component data");
            for (const [i, type] of [BaseColor, Tint, Flag].entries()) {
                check(`${eid} holds ${i}`, words[payload + word(`p${i}`)], Number(held[i]));
                if (type === Flag) continue;
                const at = payload + word(`c${i}_color`);
                check(`field ${i} of ${eid}`, [...floats.subarray(at, at + 4)], fields[i]);
            }
        }
    }

    let wanted: Wanted | undefined;
    /** Each rejected pair warns once. One that a late write makes or ends may warn in that frame or not. */
    function hears(uploaded: Wanted, after = uploaded) {
        const heard = warnings.splice(0).sort();
        const due = [...uploaded.warnings].filter((message) => !warned.has(message));
        const may = [...after.warnings].filter((message) => !warned.has(message));
        const fresh = heard.filter((message) => due.includes(message) || may.includes(message));
        check("warnings", heard, [...new Set(fresh)]);
        const missed = due.filter((message) => may.includes(message) && !heard.includes(message));
        check("missed warnings", missed, []);
        for (const message of heard) warned.add(message);
        if (heard.length) reach("a mesh lacks what its material reads");
    }
    async function frame(late?: () => void) {
        turn.uploaded = () => {
            wanted = want();
            late?.();
        };
        world.step(draw(3) ? 0 : 1 / 60);
        turn.uploaded = () => {};
        hears(wanted!, want());
        for (const [label, live] of held) check(`live buffers named ${label}`, live.size, 1);
        await verify(wanted!, volumes());
    }

    const some = () => pick(entities);
    const events: Record<string, () => void | Promise<void>> = {
        spawn() {
            if (entities.length > 24) return;
            const crowd = draw(60) === 0 ? 70 : 1;
            for (let i = 0; i < crowd; i++) {
                const eid = world.create();
                if (i === 0) note(eid);
                const scale = pick([0.5, 1, 2]);
                if (draw(8))
                    world.add(eid, Transform, {
                        translation: place(),
                        scale: [scale, scale, pick([1, 3])],
                    });
                if (draw(8)) world.add(eid, MeshInstance, { mesh: anyMesh() });
                if (draw(4)) world.add(eid, MeshMaterial, choose());
                entities.push(eid);
            }
            if (crowd > 1) reach("a crowd joins");
        },
        destroy() {
            const eid = some();
            if (eid === undefined) return;
            // A crowd leaves faster than it is taken apart.
            const gone = entities.length > 40 ? entities.splice(8) : [eid];
            note(gone.length > 1 ? "crowd" : eid);
            for (const one of gone) world.destroy(one);
            entities = entities.filter((one) => !gone.includes(one));
        },
        member() {
            const eid = some();
            if (eid === undefined) return;
            const [type, value] = pick<[any, any]>([
                [MeshInstance, { mesh: anyMesh() }],
                [MeshInstance, { mesh: anyMesh() }],
                [MeshMaterial, choose()],
                [NotShadowCaster, undefined],
                [RenderLayers, { mask: draw(4) }],
                [Tint, { color: [draw(4), draw(4), 0, 1] }],
                [BaseColor, { color: [1, draw(4), 0, 1] }],
                [Flag, undefined],
                [Surface, { mode: [draw(7), 0.5], cull: pick(CODES), image: pick(IMAGES) }],
                [Transform, { translation: place() }],
            ]);
            note(`${eid} ${world.has(eid, type) ? "-" : "+"}${Object.keys(value ?? {})}`);
            if (type === Transform && world.has(eid, type)) world.remove(eid, GlobalTransform);
            if (world.has(eid, type)) world.remove(eid, type);
            else world.add(eid, type, value);
        },
        edit() {
            const eid = some();
            if (eid === undefined) return;
            const kind = draw(7);
            note(`${eid} ${kind}`);
            if (kind < 2 && world.has(eid, MeshInstance)) instance.mesh.set(eid, anyMesh());
            if (kind === 2 && world.has(eid, MeshMaterial)) {
                const { type, material: at } = choose();
                material.type.set(eid, type);
                material.material.set(eid, at);
            }
            if (kind === 3 && world.has(eid, MeshInstance))
                instance.cullBounds.set(eid, draw(3) - 1, 0, 0, pick([-1, 0, 2]));
            if (kind === 4 && world.has(eid, Transform))
                world.storage(Transform).translation.set(eid, ...place());
            if (kind === 5 && world.has(eid, Tint)) world.storage(Tint).color.x.set(eid, draw(9));
            if (kind === 6 && world.has(eid, RenderLayers))
                world.storage(RenderLayers).mask.set(eid, draw(4));
        },
        surface() {
            const eid = pick([...world.query([Surface])]);
            if (eid === undefined) return;
            const kind = draw(3);
            note(`${eid} ${kind}`);
            const { mode, cull, image } = world.storage(Surface);
            if (kind === 0) mode.x.set(eid, draw(7));
            if (kind === 1) cull.set(eid, pick(CODES));
            if (kind === 2) image.set(eid, pick(IMAGES));
        },
        /** Two instances alike but for a cull code that names no faces, which must not join the other's draw. */
        twin() {
            if (entities.length > 24) return;
            const mode: [number, number] = [draw(7), 0.5];
            const image = pick(IMAGES);
            const mesh = pick(handles);
            for (const cull of [0, 2 ** 31]) {
                const eid = world.create();
                note(eid);
                world.add(eid, Surface, { mode, cull, image });
                world.add(eid, Transform, { translation: place() });
                world.add(eid, MeshInstance, { mesh });
                world.add(eid, MeshMaterial, {
                    type: surfaced,
                    material: surface.table.rowIndex(eid),
                });
                entities.push(eid);
            }
        },
        /** Takes a row from under whatever names it. */
        unsurface() {
            const eid = pick([...world.query([Surface])]);
            if (eid === undefined) return;
            note(eid);
            world.remove(eid, Surface);
        },
        mesh() {
            if (handles.length < 6) addMesh();
        },
        unmesh() {
            if (handles.length < 2) return;
            const [handle] = handles.splice(draw(handles.length), 1);
            note(handle);
            removed.push(meshes.remove(handle!)!);
            dead.push(handle!);
        },
        material() {
            if (assets.length < 9 || draw(20) === 0) addMaterial();
        },
        unmaterial() {
            if (assets.length < 3) return;
            const at = draw(assets.length);
            const { of, handle } = assets[at]!;
            if (producers.some(({ materials }) => materials.includes(handle))) return;
            note(`${handle.type}:${handle.material}`);
            assets.splice(at, 1);
            of.remove(handle);
        },
        shade() {
            // Only a producer may draw a material, so nothing else republishes what it changes.
            const declared = producers.flatMap(({ materials }) => materials);
            const { of, handle } =
                declared.length && draw(2) ? assetOf(pick(declared)) : pick(assets);
            note(`${handle.type}:${handle.material}`);
            const images = of === standard && draw(2);
            of.update(
                handle,
                (images ? { baseColorTexture: pick(IMAGES) } : {}) as never,
                images ? undefined : options(),
            );
            note(images ? "image" : `${handle.alphaMode}/${handle.cullMode}`);
        },
        count() {
            const { buffer, values } = pick(counts);
            const lane = draw(4);
            values[lane] = pick([0, 3, 6, 99]);
            note(`${lane}=${values[lane]}`);
            device.queue.writeBuffer(buffer, 0, values);
        },
        view() {
            if (views.length > 4) return;
            const eid = world.create();
            const lone = draw(3) === 0;
            note(`${eid}${lone ? " shadow" : ""}`);
            world.add(eid, Transform, {
                translation: [draw(5) - 2, 0, 5],
                rotation: lookAtRotation(0, 0, 0, draw(3) - 1, 0, -2),
            });
            world.add(eid, Camera, { far: pick([8, 40]) });
            if (draw(3) === 0) world.add(eid, RenderLayers, { mask: 1 + draw(3) });
            // Core drops a view its restored camera orphaned only at the next frame.
            if (cameraView(world, eid)) return void world.destroy(eid);
            if (lone) attachView(world, eid);
            else attachTexture(world, eid, { width: 4, height: 4 });
            views.push(eid);
            image = undefined;
        },
        unview() {
            const eid = pick(views);
            if (eid === undefined) return;
            note(eid);
            if (draw(2)) {
                const { active } = world.storage(Camera);
                return active.set(eid, 1 - active.get(eid));
            }
            views = views.filter((view) => view !== eid);
            world.destroy(eid);
            image = undefined;
        },
        producer() {
            if (producers.length > 1) return;
            const usable = assets.filter(
                ({ handle }) => handle.alphaMode < 2 || handle.alphaMode === 6,
            );
            if (!usable.length) return;
            const declared = {
                meshes: [...new Set([pick(handles), pick(handles)])],
                materials: [...new Set([pick(usable).handle, pick(usable).handle])],
            };
            const name = `table-${producers.length}`;
            const table = registerProducerTable(world, {
                name,
                capacity: pick([4, 100]),
                ...declared,
            });
            producers.push({ table, ...declared, rows: [], count: 0 });
            events.produce!();
        },
        /** Writes every row of one producer as its passes would, some naming what it never declared. */
        produce() {
            const producer = pick(producers);
            if (!producer) return;
            const { table } = producer;
            producer.rows = Array.from({ length: table.capacity }, () => {
                const {
                    type,
                    material: at,
                    ...handle
                } = pick(draw(6) ? producer.materials : assets.map(({ handle }) => handle));
                return {
                    x: draw(9) - 4,
                    scale: pick([0.5, 1]),
                    mesh: draw(4) ? pick(producer.meshes) : pick(dead.length ? dead : handles),
                    materialType: type,
                    material: at,
                    alphaMode: draw(8) ? handle.alphaMode : draw(8),
                    alphaCutoff: handle.alphaCutoff,
                    flags: draw(2),
                    cullMode: draw(8) ? handle.cullMode : draw(4),
                    cullBounds: d.vec4f(0, 0, 0, pick([-1, 0, 2])),
                };
            });
            producer.count = draw(table.capacity + 2);
            note(`${table.name} ${producer.count}`);
            table.placements.write(
                producer.rows.map(({ x, scale }) => ({
                    pos: d.vec3f(x, 0, 0),
                    quat: d.vec4f(0, 0, 0, 1),
                    scale: d.vec3f(scale),
                })),
            );
            table.meshInstances.write(producer.rows);
            table.count.write(producer.count);
        },
        snapshot() {
            image = { world: world.snapshot(), entities: [...entities], views: [...views] };
        },
        restore() {
            if (!image) return;
            reach("restore");
            world.restore(image.world);
            entities = [...image.entities];
        },
        drop() {
            turn.abort = true;
            turn.uploaded = () => {
                wanted = want();
            };
            try {
                expect(() => world.step(0)).toThrow("dropped");
            } finally {
                turn.abort = false;
                turn.uploaded = () => {};
            }
            hears(wanted!);
        },
        frame: () => frame(),
        /** Field writes a draw system makes after upload, which the next frame's upload carries. */
        async late() {
            const what = pick(["edit", "surface", "shade", "remesh"]);
            const eid = some();
            const paired = eid !== undefined && world.has(eid, MeshInstance);
            note(`${what} ${eid}`);
            // An instance marked before the upload pairs after it, when a late write has already moved it on.
            if (paired) instance.mesh.set(eid, instance.mesh.get(eid));
            await frame(() => {
                if (what === "remesh") return void (paired && instance.mesh.set(eid, anyMesh()));
                void events[what]!();
            });
        },
    };
    const order = [
        ...[
            "spawn",
            "spawn",
            "spawn",
            "destroy",
            "member",
            "member",
            "edit",
            "edit",
            "surface",
            "unsurface",
            "twin",
        ],
        ...[
            "mesh",
            "unmesh",
            "material",
            "unmaterial",
            "shade",
            "shade",
            "count",
            "view",
            "unview",
        ],
        ...["producer", "produce", "snapshot", "restore", "drop", "late", "late", "late"],
        ...["frame", "frame", "frame", "frame", "frame", "frame", "frame"],
    ];
    if (draw(2)) {
        log.push("twin");
        void events.twin!();
        log.push("unsurface");
        void events.unsurface!();
    }
    for (let step = 0; step < STEPS; step++) {
        const name = pick(order);
        log.push(name);
        await events[name]!();
    }
    log.push("frame");
    await frame();
}

for (let index = 0; index < WORLDS; index++)
    test(`each frame draws every live instance once, from its pair's record in each view that sees it: ${index + 1} of ${WORLDS}`, async () => {
        const warnings: string[] = [];
        using _warn = spyOn(console, "warn").mockImplementation((message: string) => {
            // The first producer of a running World compiles its passes then, as its warning says.
            if (!/^\[shallot\] Pipeline "shallot-producer-/.test(message)) warnings.push(message);
        });
        await play(subjects()[index]!.world, FIRST + index, warnings);
    });

test("the generated orders reach each path they are for", () => {
    for (const path of PATHS) expect(reached[path] ?? 0, path).toBeGreaterThan(0);
});
