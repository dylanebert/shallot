import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    Camera,
    CameraMode,
    DepthPrepass,
    DirectionalLight,
    detachView,
    PointLight,
    RenderContext,
    RenderLayers,
    RenderTransformHistory,
    readRenderGlobalTransform,
    SpotLight,
    SunDisk,
    type View,
    Views,
    VolumetricLight,
} from "../../core/rendering";
import { resetInterpolation, Transform } from "../../core/transform";
import { lookAtRotation, type World } from "../../engine";
import { probeBuffer } from "../../engine/runtime";
import { octDecodeNormal, srgbToLinear1 } from "../../engine/utils";
import { pointShadowCasters, pointShadowRects, sunShadowParams } from "./atlas";
import {
    CLUSTER_COUNT,
    Clusters,
    clusterAabb,
    clusterCoord,
    clusterView,
    LIGHT_GRID_OFFSET,
    LIGHT_INDICES_OFFSET,
    LightCull,
} from "./cluster";
import {
    Materials,
    MeshMaterial,
    MeshRenderPlugin,
    StandardMaterial,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";
import {
    DirectionalLightGpu,
    LightingGpu,
    PointLightGpu,
    spotParams,
    viewLighting,
} from "./lighting";
import { CASCADE_FLOATS, POINT_CASTER_FLOATS, SUN_PARAMS } from "./shade";
import {
    cascadeCount,
    cascadeCovers,
    cascadeFars,
    cascadeRecvVP,
    cascadeTileRects,
    DirectionalLightShadowMap,
    PointShadows,
    pointAtlasSize,
    pointTileRects,
    sunBias,
    sunCascades,
    sunOverlap,
    sunResolution,
    sunTowardLight,
} from "./shadows";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = 20;
const WORLDS = 5;
const STEPS = 60;
const abort = { create: () => ({ next: false }) };
/** The entities each fixed tick moves, so a draw between two ticks sees them between two places. */
const gliders = { create: () => [] as number[] };
/** What each buffer holds, by the writes the queue was given, and the sides of the live shadow atlases. */
const watched = {
    create(world: World) {
        const uniforms = new Map<GPUBuffer, Uint8Array>();
        const atlases = new Map<string, number[]>();
        const { device } = world.gpu;
        const { queue } = device;
        const write = queue.writeBuffer.bind(queue);
        queue.writeBuffer = ((
            buffer: GPUBuffer,
            offset: number,
            data: ArrayBuffer | Float32Array,
            from = 0,
            size?: number,
        ) => {
            write(buffer, offset, data as ArrayBuffer, from, size);
            const view = ArrayBuffer.isView(data) ? data : new Uint8Array(data);
            const part = view.subarray(from, size === undefined ? undefined : from + size);
            let mirror = uniforms.get(buffer);
            if (!mirror) uniforms.set(buffer, (mirror = new Uint8Array(buffer.size)));
            mirror.set(new Uint8Array(part.buffer, part.byteOffset, part.byteLength), offset);
        }) as GPUQueue["writeBuffer"];
        const createTexture = device.createTexture;
        device.createTexture = (descriptor) => {
            const texture = createTexture.call(device, descriptor);
            const label = descriptor.label ?? "";
            if (!label.endsWith("shadow-atlas")) return texture;
            const sides = atlases.get(label) ?? [];
            atlases.set(label, sides);
            sides.push(texture.width);
            const destroy = texture.destroy.bind(texture);
            texture.destroy = () => {
                sides.splice(sides.indexOf(texture.width), 1);
                destroy();
            };
            return texture;
        };
        return { uniforms, atlases };
    },
};
const subjects = gpuApps(
    import.meta.path,
    Array.from({ length: WORLDS }, () => ({
        defaults: false,
        plugins: [
            {
                name: "Watch",
                initialize(world: World) {
                    world.resource(watched);
                },
            },
            StandardRenderingPlugin,
            MeshRenderPlugin,
            {
                name: "LightOrders",
                recovery: "stateless" as const,
                dependencies: [StandardRenderingPlugin],
                systems: [
                    {
                        group: "fixed" as const,
                        update(world: World) {
                            const { translation, rotation } = world.storage(Transform);
                            for (const eid of world.resource(gliders))
                                if (world.has(eid, Transform)) {
                                    translation.x.set(eid, -translation.x.get(eid) + 0.5);
                                    rotation.x.set(eid, -rotation.x.get(eid));
                                }
                        },
                    },
                    {
                        group: "draw" as const,
                        last: true,
                        update(world: World) {
                            if (world.resource(abort).next) throw new Error("dropped");
                        },
                    },
                ],
            },
        ],
    })),
);

const floats = (of: (light: d.Infer<typeof DirectionalLightGpu>) => unknown) =>
    d.memoryLayoutOf(DirectionalLightGpu, of as never).offset / 4;
const DIRECTION = floats((light) => light.direction);
const COLOR = floats((light) => light.color);
const PARAMS = floats((light) => light.params);
const DISK = floats((light) => light.disk);
const STRIDE = d.sizeOf(DirectionalLightGpu) / 4;
const COUNT = d.memoryLayoutOf(LightingGpu, (lighting) => lighting.directionalCount).offset / 4;
const RECORD = d.sizeOf(PointLightGpu) / 4;
// WGSL lets each float result vary, so a light within this of a cluster's edge may fall either way.
const SLACK = 1e-4;

const reached: Record<string, number> = {};
const reach = (name: string) => {
    reached[name] = (reached[name] ?? 0) + 1;
};

const linear = (hex: number) =>
    [16, 8, 0].map((shift) => srgbToLinear1(((hex >> shift) & 255) / 255));
const maskOf = (world: World, eid: number) =>
    world.has(eid, RenderLayers) ? world.storage(RenderLayers).mask.get(eid) : 1;
function placement(world: World, eid: number) {
    const out = new Float32Array(12);
    readRenderGlobalTransform(world, eid, out);
    const [px, py, pz, , x, y, z, w] = out as unknown as number[];
    return {
        at: [px!, py!, pz!],
        forward: [-2 * (x! * z! + w! * y!), -2 * (y! * z! - w! * x!), -1 + 2 * (x! * x! + y! * y!)],
    };
}

const grids = new Map<string, Float64Array>();
/** Every cluster's bounds under one projection, minimum then maximum. */
function gridOf(world: World, eid: number, view: View): Float64Array {
    const projection = clusterView(world, eid, view.aspect);
    const key = JSON.stringify(projection);
    let grid = grids.get(key);
    if (!grid) {
        grid = new Float64Array(CLUSTER_COUNT * 6);
        for (let cluster = 0; cluster < CLUSTER_COUNT; cluster++) {
            const { x, y, z } = clusterCoord(cluster);
            const { min, max } = clusterAabb(projection, x, y, z);
            grid.set([...min, ...max], cluster * 6);
        }
        grids.set(key, grid);
    }
    return grid;
}

/** Plays one world's cameras, lights, casters and settings in a random order, some draws dropped, and compares
 * what each submitted draw gave its shaders with what the world then holds. */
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
    const where = () => `seed: ${seed} after ${log.slice(-25).join(", ")}`;
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want)) expect(got, `${what}; ${where()}`).toEqual(want);
    };
    const near = (what: string, got: ArrayLike<number>, want: ArrayLike<number>, by = 1e-4) => {
        for (let i = 0; i < want.length; i++)
            if (!(Math.abs(got[i]! - want[i]!) <= by * Math.max(1, Math.abs(want[i]!))))
                check(`${what} at ${i}`, Array.from(got), Array.from(want));
    };

    const { device } = world.gpu;
    const { uniforms, atlases } = world.resource(watched);
    const uniform = (buffer: GPUBuffer) => {
        const bytes = uniforms.get(buffer)!;
        return { f32: new Float32Array(bytes.buffer), u32: new Uint32Array(bytes.buffer) };
    };

    const cameras: number[] = [];
    let lights: number[] = [];
    let image: { world: ReturnType<World["snapshot"]>; lights: number[] } | undefined;
    const camera = world.storage(Camera);
    const transform = world.storage(Transform);
    const caster = world.create();
    const place = (): [number, number, number] => [draw(9) - 4, draw(5) - 2, draw(9) - 4];
    const aim = () => lookAtRotation(0, 0, 0, draw(5) - 2.5, draw(3) - 1, draw(5) - 1.5);
    world.add(caster, Transform);
    world.add(caster, MeshInstance);
    world.add(caster, MeshMaterial, world.resource(Materials).add(StandardMaterial()));

    const suns = () => lights.filter((eid) => world.has(eid, DirectionalLight));
    const bulbs = () =>
        lights.flatMap((eid) => {
            const spot = world.has(eid, SpotLight);
            if (!spot && !world.has(eid, PointLight)) return [];
            const light = world.storage(spot ? SpotLight : PointLight);
            return light.range.get(eid) > 0 ? [{ eid, spot, light }] : [];
        });

    function lighting(eid: number, view: View) {
        const buffer = viewLighting(world, world.resource(RenderContext).viewBuffers[view.slot]!);
        const { f32, u32 } = uniform(buffer);
        const light = world.storage(DirectionalLight);
        const casting = suns()
            .filter((sun) => light.shadowMapsEnabled.get(sun))
            .sort((a, b) => light.illuminance.get(b) - light.illuminance.get(a) || a - b)[0];
        const seen = suns().filter((sun) => maskOf(world, sun) & maskOf(world, eid));
        const count = u32[COUNT]!;
        check(`suns of camera ${eid}`, count, Math.min(10, seen.length));
        if (seen.length > 10) reach("a view sees more suns than fit");
        const rows = Array.from({ length: count }, (_, i) =>
            f32.slice(i * STRIDE, (i + 1) * STRIDE),
        );
        const expected = seen.map((sun) => {
            const row = new Float32Array(STRIDE);
            row.set(placement(world, sun).forward, DIRECTION);
            row.set(linear(light.color.get(sun)), COLOR);
            const disk = world.has(sun, SunDisk) ? world.storage(SunDisk) : undefined;
            row.set(
                [
                    light.illuminance.get(sun),
                    sun === casting ? 1 : 0,
                    world.has(sun, VolumetricLight) ? 1 : 0,
                    disk ? 1 : 0,
                ],
                PARAMS,
            );
            if (disk)
                row.set(
                    [disk.angularSize.get(sun), disk.intensity.get(sun), disk.glow.get(sun)],
                    DISK,
                );
            return row;
        });
        if (casting !== undefined && seen.includes(casting))
            check(`the casting sun is first for ${eid}`, rows[0]![PARAMS + 1], 1);
        // Each row is a different sun the camera sees; which ten is not promised.
        for (const row of rows) {
            const at = expected.findIndex((want) =>
                want.every((v, i) => Math.abs(v - row[i]!) <= 1e-5 * Math.max(1, Math.abs(v))),
            );
            check(`a sun of camera ${eid}: ${[...row]}`, at >= 0, true);
            expected.splice(at, 1);
        }
    }

    function shadows() {
        const main = cameras.find((eid) => camera.active.get(eid));
        const light = world.storage(DirectionalLight);
        const casts = world.has(caster, MeshInstance);
        const sun = main !== undefined && suns().some((eid) => light.shadowMapsEnabled.get(eid));
        const { f32 } = uniform(sunShadowParams(world)!);
        const { cascade, globals } = SUN_PARAMS;
        check("the sun's shadow is on", f32[globals.enabled], sun && casts ? 1 : 0);
        if (sun)
            check("sun atlas", atlases.get("standard-cascade-shadow-atlas"), [
                Math.ceil(Math.sqrt(sunCascades(world))) * sunResolution(world),
            ]);
        if (sun && casts) {
            reach("a sun's shadow is drawn");
            const n = cascadeCount(world);
            check(
                "sun parameters",
                [
                    f32[globals.count],
                    f32[globals.overlap],
                    f32[globals.depthBias],
                    f32[globals.normalBias],
                    ...f32.slice(globals.lightDirection, globals.lightDirection + 3),
                ],
                [n, sunOverlap(world), ...sunBias(world), ...sunTowardLight(world)].map(
                    Math.fround,
                ),
            );
            for (let i = 0; i < n; i++) {
                const at = i * CASCADE_FLOATS;
                const slice = (field: number, length: number) => [
                    ...f32.slice(at + field, at + field + length),
                ];
                check(
                    `cascade ${i}`,
                    [
                        ...slice(cascade.viewProj, 16),
                        ...slice(cascade.rect, 4),
                        ...slice(cascade.far, 1),
                        ...slice(cascade.texelWorld, 1),
                    ],
                    [
                        ...cascadeRecvVP(world).slice(i * 16, i * 16 + 16),
                        ...cascadeTileRects(world).slice(i * 4, i * 4 + 4),
                        cascadeFars(world)[i],
                        Math.fround((2 * cascadeCovers(world)[i]!) / sunResolution(world)),
                    ],
                );
            }
        }
        // With no mesh to draw, an atlas would still hold what last cast into it.
        const casting = casts
            ? bulbs().filter(({ eid, light }) => light.shadowMapsEnabled.get(eid))
            : [];
        const points = uniform(pointShadowCasters(world)!).f32;
        const slots = Array.from({ length: 8 }, (_, slot) =>
            points.slice(slot * POINT_CASTER_FLOATS, (slot + 1) * POINT_CASTER_FLOATS),
        );
        check(
            "casters",
            slots
                .map((slot) => slot[3]!)
                .filter((eid) => eid >= 0)
                .sort(),
            casting.map(({ eid }) => eid).sort(),
        );
        if (!casting.length) return;
        check("point atlas", atlases.get("standard-point-shadow-atlas"), [pointAtlasSize(world)]);
        const rects = pointTileRects(world);
        check(
            "point tiles",
            [...uniform(pointShadowRects(world)!).f32.slice(0, rects.length)],
            [...rects],
        );
        for (const { eid, spot, light } of casting) {
            const slot = slots.find((slot) => slot[3] === eid)!;
            const { at, forward } = placement(world, eid);
            near(`caster ${eid}`, slot, [
                ...at,
                eid,
                light.range.get(eid) / 1000,
                0,
                light.depthBias.get(eid),
                light.shadowNormalBias.get(eid),
            ]);
            check(`caster ${eid} is a cone`, slot[11]! > 0, spot);
            if (!spot) continue;
            const [right, up, axis] = [slot.slice(8, 11), slot.slice(12, 15), slot.slice(16, 19)];
            near(`cone of ${eid}`, axis, forward);
            near(
                `cone basis of ${eid}`,
                [
                    right[1]! * up[2]! - right[2]! * up[1]!,
                    right[2]! * up[0]! - right[0]! * up[2]!,
                    right[0]! * up[1]! - right[1]! * up[0]!,
                ],
                forward.map((v) => -v),
            );
        }
    }

    async function clusters() {
        const { shadeCount } = world.resource(RenderContext);
        const lit = bulbs();
        const [output, bounds] = await Promise.all([
            probeBuffer(world, world.resource(LightCull).lights!, {
                size: LIGHT_GRID_OFFSET + shadeCount * CLUSTER_COUNT * 8,
            }),
            probeBuffer(world, world.resource(Clusters).aabbs!, {
                size: shadeCount * CLUSTER_COUNT * 32,
            }),
        ]);
        const words = new Uint32Array(output.bytes);
        const values = new Float32Array(output.bytes);
        const aabbs = new Float32Array(bounds.bytes);
        check("lights", words[0], lit.length);
        const at = new Map<number, number>();
        for (let i = 0; i < words[0]!; i++) at.set(values[4 + i * RECORD + 7]!, i);
        for (const { eid, spot, light } of lit) {
            const index = at.get(eid);
            if (index === undefined) return check(`light ${eid}`, [...at.keys()], eid);
            const record = values.subarray(4 + index * RECORD, 4 + (index + 1) * RECORD);
            const { at: position, forward } = placement(world, eid);
            const range = light.range.get(eid);
            const candela = light.intensity.get(eid) / (4 * Math.PI);
            near(
                `light ${eid}`,
                record,
                [
                    ...position,
                    1 / (range * range),
                    ...linear(light.color.get(eid)).map((c) => c * candela),
                    eid,
                ],
                1e-3,
            );
            const radius = light.radius.get(eid);
            // A negative radius marks a light the fog scatters.
            near(
                `radius of ${eid}`,
                [record[8]!],
                [world.has(eid, VolumetricLight) ? -Math.max(radius, 1e-4) : radius],
            );
            const cone = spot
                ? spotParams(
                      world.storage(SpotLight).innerAngle.get(eid),
                      world.storage(SpotLight).outerAngle.get(eid),
                  )
                : { scale: 0, offset: 1 };
            check(
                `cone of ${eid}`,
                [record[10], record[11]],
                [Math.fround(cone.scale), Math.fround(cone.offset)],
            );
            if (spot) {
                const axis = octDecodeNormal(words[4 + index * RECORD + 9]!);
                near(`axis of ${eid}`, [axis.x, axis.y, axis.z], forward);
            }
            check(`layers of ${eid}`, words[4 + index * RECORD + 12], maskOf(world, eid));
        }
        let assigned = 0;
        for (const eid of cameras) {
            if (!camera.active.get(eid)) continue;
            const view = world.resource(Views).get(eid)!;
            const grid = gridOf(world, eid, view);
            const first = view.slot * CLUSTER_COUNT;
            for (let cluster = 0; cluster < CLUSTER_COUNT; cluster++)
                for (let axis = 0; axis < 6; axis++) {
                    const want = grid[cluster * 6 + axis]!;
                    const got = aabbs[(first + cluster) * 8 + axis + (axis > 2 ? 1 : 0)]!;
                    if (!(Math.abs(got - want) <= 1e-4 * Math.max(1, Math.abs(want))))
                        check(`bounds ${axis} of cluster ${cluster} for camera ${eid}`, got, want);
                }
            const m = view.viewFromWorld!;
            const seen = lit.map(({ eid: light, light: fields }) => {
                const [x, y, z] = placement(world, light).at as [number, number, number];
                const scale = 1 / world.storage(Transform).scale.x.get(eid);
                return {
                    eid: light,
                    on: (maskOf(world, light) & maskOf(world, eid)) !== 0,
                    center: [0, 1, 2].map(
                        (i) => m[i]! * x + m[4 + i]! * y + m[8 + i]! * z + m[12 + i]!,
                    ),
                    range: fields.range.get(light) * scale,
                };
            });
            const listed: number[] = [];
            for (let cluster = 0; cluster < CLUSTER_COUNT; cluster++) {
                const entry = LIGHT_GRID_OFFSET / 4 + (first + cluster) * 2;
                const [start, length] = [words[entry]!, words[entry + 1]!];
                assigned += length;
                listed.length = 0;
                for (let i = 0; i < length; i++)
                    listed.push(
                        values[4 + words[LIGHT_INDICES_OFFSET / 4 + start + i]! * RECORD + 7]!,
                    );
                if (length > 1 && new Set(listed).size < length)
                    check(`cluster ${cluster} of ${eid} repeats no light`, listed, []);
                for (const { eid: light, on, center, range } of seen) {
                    let square = 0;
                    for (let axis = 0; axis < 3; axis++) {
                        const p = center[axis]!;
                        const lo = grid[cluster * 6 + axis]!;
                        const hi = grid[cluster * 6 + axis + 3]!;
                        square += (Math.min(Math.max(p, lo), hi) - p) ** 2;
                    }
                    const away = Math.sqrt(square) / range;
                    if (listed.includes(light) ? !on || away > 1 + SLACK : on && away < 1 - SLACK)
                        check(
                            `light ${light} at ${away} of its range lists in cluster ${cluster} of camera ${eid}`,
                            listed.includes(light),
                            !listed.includes(light),
                        );
                }
            }
        }
        check(
            "the pool holds every list",
            [words[LIGHT_INDICES_OFFSET / 4], words[LIGHT_INDICES_OFFSET / 4 + 1]],
            [assigned, 0],
        );
        if (assigned) reach("a cluster is lit");
    }

    let crowded = false;
    /** One warning opens each run of draws with more suns than fit, however many views draw them. */
    function crowds() {
        const extra = suns().filter((eid) => maskOf(world, eid)).length - 10;
        const said = warnings
            .splice(0)
            .filter((message) => /directional lights exceed/.test(message));
        check(
            "warnings",
            said,
            extra > 0 && !crowded
                ? [`shallot: ${10 + extra} directional lights exceed the 10 cap; ${extra} ignored`]
                : [],
        );
        crowded = extra > 0;
    }

    const events: Record<string, () => void | Promise<void>> = {
        camera() {
            if (cameras.length > 3) return;
            const eid = world.create();
            log.push(`${log.pop()} ${eid}`);
            const size = draw(3) ? 1 : 2;
            world.add(eid, Transform, {
                translation: place(),
                rotation: aim(),
                scale: [size, size, size],
            });
            world.add(eid, Camera, {
                mode: CameraMode.Perspective,
                near: 0.5,
                far: 40,
            });
            world.add(eid, StandardRenderer);
            if (draw(2)) world.add(eid, RenderLayers, { mask: 1 + draw(3) });
            // A prepass binds the shadow maps before the shadow pass draws them.
            if (draw(2)) world.add(eid, DepthPrepass);
            // Until the next frame, a restore leaves the view of a shadow camera it took the id from.
            detachView(world, eid);
            attachTexture(world, eid, { width: pick([4, 8]), height: 4 });
            cameras.push(eid);
            image = undefined;
        },
        remove() {
            const from = draw(4) ? lights : cameras;
            const eid = pick(from);
            if (eid === undefined) return;
            log.push(`${log.pop()} ${eid}`);
            from.splice(from.indexOf(eid), 1);
            // A camera's target is the page's, so no image brings a destroyed one's back.
            if (from === cameras) image = undefined;
            world.destroy(eid);
        },
        toggle() {
            const eid = pick(cameras);
            if (eid === undefined) return;
            log.push(`${log.pop()} ${eid}`);
            camera.active.set(eid, 1 - camera.active.get(eid));
        },
        lens() {
            const eid = pick(cameras);
            if (eid === undefined) return;
            const change = draw(5);
            log.push(`${log.pop()} ${eid} ${change}`);
            if (change === 0) camera.fov.set(eid, pick([40, 60]));
            if (change === 1) camera.size.set(eid, pick([3, 5]));
            if (change === 2) camera.far.set(eid, pick([20, 40]));
            if (change > 2) {
                const ortho = camera.mode.get(eid) === CameraMode.Perspective;
                camera.mode.set(eid, ortho ? CameraMode.Orthographic : CameraMode.Perspective);
                // Without perspective a view also reaches behind its camera.
                camera.near.set(eid, ortho ? pick([-20, 0, 0.5]) : 0.5);
            }
        },
        light() {
            const kind = draw(5);
            const count = kind === 0 && draw(3) === 0 ? 11 : 1;
            for (let i = 0; i < count; i++) {
                if (lights.length > 16 || (kind && bulbs().length > 5)) return;
                const eid = world.create();
                log.push(`${log.pop()} ${eid}:${kind}`);
                const shared = {
                    color: pick([0xffffff, 0xff8844, 0x0a40ff]),
                    shadowMapsEnabled: draw(2),
                    depthBias: draw(3) / 8,
                };
                world.add(eid, Transform, { translation: place(), rotation: aim() });
                // The renderer samples every placement; this read keeps the same samples from its start.
                world.add(eid, RenderTransformHistory);
                if (kind === 0)
                    world.add(eid, DirectionalLight, {
                        ...shared,
                        illuminance: 100 * (1 + draw(4)),
                        numCascades: 1 + draw(4),
                        maximumDistance: 20,
                        firstCascadeFarBound: 4,
                    });
                const bulb = {
                    ...shared,
                    range: draw(8) ? pick([1, 3, 12]) : 0,
                    radius: draw(2) / 4,
                    intensity: 100 * (1 + draw(4)),
                };
                if (kind === 1 || kind === 2) world.add(eid, PointLight, bulb);
                if (kind > 2)
                    world.add(eid, SpotLight, {
                        ...bulb,
                        innerAngle: pick([0, 0.01, 0.25]),
                        outerAngle: pick([0.02, 0.8, 1.5, 2]),
                    });
                if (draw(3) === 0) world.add(eid, RenderLayers, { mask: draw(4) });
                if (draw(4) === 0) world.add(eid, VolumetricLight);
                lights.push(eid);
            }
        },
        retype() {
            const eid = pick(lights);
            if (eid === undefined) return;
            const kind = draw(6);
            const type = [
                PointLight,
                SpotLight,
                RenderLayers,
                VolumetricLight,
                SunDisk,
                DirectionalLight,
            ][kind]!;
            log.push(`${log.pop()} ${eid}:${kind}`);
            if (world.has(eid, type)) {
                if (type === DirectionalLight && world.has(eid, SunDisk))
                    world.remove(eid, SunDisk);
                world.remove(eid, type);
            } else if (type === RenderLayers) world.add(eid, RenderLayers, { mask: draw(4) });
            else if ((kind > 1 && kind < 4) || kind === 5 || bulbs().length < 6)
                world.add(eid, type);
        },
        edit() {
            const eid = pick(lights);
            if (eid === undefined) return;
            log.push(`${log.pop()} ${eid}`);
            if (world.has(eid, RenderLayers) && draw(2))
                return world.storage(RenderLayers).mask.set(eid, draw(4));
            for (const type of [DirectionalLight, PointLight, SpotLight]) {
                if (!world.has(eid, type)) continue;
                const light = world.storage(type);
                const change = draw(5);
                if (change === 0) light.shadowMapsEnabled.set(eid, draw(2));
                if (change === 1) light.color.set(eid, pick([0xffffff, 0xff8844, 0x0a40ff]));
                if (change < 2 || type === DirectionalLight) continue;
                const bulb = world.storage(type as typeof PointLight);
                if (change === 2) bulb.range.set(eid, pick([0, 1, 3, 12]));
                if (change === 3) bulb.intensity.set(eid, 100 * (1 + draw(4)));
                if (change === 4 && type === SpotLight)
                    world.storage(SpotLight).outerAngle.set(eid, pick([0.02, 0.8, 1.5, 2]));
            }
        },
        move() {
            const eid = pick([...cameras, ...lights]);
            if (eid === undefined) return;
            log.push(`${log.pop()} ${eid}`);
            if (draw(2)) transform.translation.set(eid, ...place());
            else transform.rotation.set(eid, ...aim());
        },
        caster() {
            const on = world.has(caster, MeshInstance);
            log.push(`${log.pop()} ${on ? "off" : "on"}`);
            if (on) world.remove(caster, MeshInstance);
            else world.add(caster, MeshInstance);
        },
        settings() {
            if (draw(2)) world.resource(PointShadows).atlas = pick([512, 1024]);
            else world.resource(DirectionalLightShadowMap).size = pick([256, 512]);
        },
        tick() {
            world.tick();
        },
        snapshot() {
            image = { world: world.snapshot(), lights: [...lights] };
        },
        restore() {
            if (!image) return;
            reach("restore");
            world.restore(image.world);
            lights = [...image.lights];
        },
        /** A change no submitted draw saw, taken back before the next. */
        flicker() {
            const eid = pick(cameras);
            if (eid === undefined) return;
            const far = camera.far.get(eid);
            camera.far.set(eid, 30);
            if (draw(2)) return void [events.drop!(), camera.far.set(eid, far)];
            camera.far.set(eid, far);
            const count = cameras.length;
            events.camera!();
            events.drop!();
            if (cameras.length > count) world.destroy(cameras.pop()!);
        },
        drop() {
            world.resource(abort).next = true;
            try {
                expect(() => world.step(0)).toThrow("dropped");
            } finally {
                world.resource(abort).next = false;
            }
            crowds();
            // How a dropped draw interpolates is core's, held by its history orders.
            for (const eid of [...cameras, ...lights]) resetInterpolation(world, eid);
        },
        async draw() {
            const slide = draw(4) === 0;
            if (slide) world.resource(gliders).push(...cameras, ...lights);
            world.step(slide ? 1.5 / 60 : 0);
            world.resource(gliders).length = 0;
            crowds();
            if (slide && world.time.fixedAlpha > 0) reach("a draw falls between two ticks");
            for (const eid of cameras)
                if (camera.active.get(eid)) lighting(eid, world.resource(Views).get(eid)!);
            shadows();
            if (world.resource(RenderContext).shadeCount) await clusters();
        },
    };
    const Order = [
        "camera",
        "camera",
        "remove",
        "toggle",
        "toggle",
        "lens",
        "lens",
        "light",
        "light",
        "light",
        "light",
        "retype",
        "retype",
        "edit",
        "edit",
        "move",
        "caster",
        "settings",
        "tick",
        "snapshot",
        "snapshot",
        "restore",
        "restore",
        "drop",
        "drop",
        "flicker",
        "flicker",
        "draw",
        "draw",
        "draw",
        "draw",
        "draw",
        "draw",
    ];
    device.pushErrorScope("validation");
    try {
        for (let step = 0; step < STEPS; step++) {
            const event = pick(Order);
            log.push(event);
            try {
                await events[event]!();
            } catch (error) {
                if (error instanceof Error && !error.message.includes("seed:"))
                    error.message = `${where()}\n${error.message}`;
                throw error;
            }
        }
    } finally {
        const error = await device.popErrorScope();
        check("validation", error?.message, undefined);
        for (const eid of [...cameras, ...lights, caster]) world.destroy(eid);
        world.step(0);
    }
}

for (let app = 0; app < WORLDS; app++)
    test(`over generated orders of cameras, lights, casters and settings, some draws dropped, each draw's shaders read what its world holds: ${app + 1} of ${WORLDS}`, async () => {
        const warnings: string[] = [];
        using _warn = spyOn(console, "warn").mockImplementation((message: string) => {
            warnings.push(message);
        });
        for (let seed = app + 1; seed <= SEEDS; seed += WORLDS)
            await play(subjects()[app]!.world, seed, warnings);
    });

test("the generated orders reach each path they are for", () => {
    for (const path of [
        "restore",
        "a draw falls between two ticks",
        "a cluster is lit",
        "a sun's shadow is drawn",
        "a view sees more suns than fit",
    ])
        expect(reached[path], path).toBeGreaterThan(0);
});
