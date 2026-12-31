import { expect, spyOn, test } from "bun:test";
import {
    attachView,
    Camera,
    CameraMode,
    cameraView,
    computeClipFromWorld,
    DirectionalLight,
    detachView,
    PointLight,
    RenderLayers,
    RenderTransformHistoryPlugin,
    readRenderGlobalTransform,
    SpotLight,
    Views,
} from "../../core/rendering";
import { GlobalTransform } from "../../core/transform";
import { createApp, lookAtRotation, type World } from "../../engine";
import {
    cascadeComboEids,
    cascadeCount,
    cascadeCovers,
    cascadeFaceVP,
    cascadeFars,
    cascadeMeta,
    cascadeRecvVP,
    cascadeTileRects,
    commitPointCastersOnSubmit,
    DirectionalLightShadowMap,
    destroyCascades,
    destroyPointShadows,
    type PointShadowFrame,
    PointShadows,
    pointComboEids,
    pointComboMeta,
    pointFaceVP,
    pointTileRects,
    ShadowCamera,
    sunBias,
    sunCascades,
    sunOverlap,
    sunResolution,
    sunTowardLight,
    updateCascades,
    updatePointShadows,
} from "./shadows";

const SEEDS = 100;
const STEPS = 50;

type Vec3 = [number, number, number];
type Four = [number, number, number, number];
const add = (a: Vec3, b: Vec3, k = 1): Vec3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

const unit = (a: Vec3): Vec3 => add([0, 0, 0], a, 1 / Math.hypot(...a));

/** Where a column-major matrix puts a point: normalized device x, y, z, and its w. */
function project(m: Float32Array, at: number, p: Vec3): number[] {
    const row = (i: number) =>
        m[at + i]! * p[0] + m[at + 4 + i]! * p[1] + m[at + 8 + i]! * p[2] + m[at + 12 + i]!;
    const w = row(3);
    return [row(0) / w, row(1) / w, row(2) / w, w];
}

/** An entity's rendered position and its local x, y and -z in the world. */
function pose(world: World, eid: number): { at: Vec3; right: Vec3; up: Vec3; forward: Vec3 } {
    const out = new Float32Array(12);
    readRenderGlobalTransform(world, eid, out);
    const [px, py, pz, , x, y, z, w] = out as unknown as number[];
    return {
        at: [px!, py!, pz!],
        right: [1 - 2 * (y! * y! + z! * z!), 2 * (x! * y! + w! * z!), 2 * (x! * z! - w! * y!)],
        up: [2 * (x! * y! - w! * z!), 1 - 2 * (x! * x! + z! * z!), 2 * (y! * z! + w! * x!)],
        // An integrated rotation drifts from unit length, and a light still points one way.
        forward: unit([
            -2 * (x! * z! + w! * y!),
            -2 * (y! * z! - w! * x!),
            -1 + 2 * (x! * x! + y! * y!),
        ]),
    };
}
const maskOf = (world: World, eid: number) =>
    world.has(eid, RenderLayers) ? world.storage(RenderLayers).mask.get(eid) : 1;
const powerOfTwo = (n: number) =>
    2 ** Math.round(Math.log2(Math.min(4096, Math.max(256, Math.round(n)))));

const reached: Record<string, number> = {};
const reach = (name: string) => {
    reached[name] = (reached[name] ?? 0) + 1;
};

const AXES: Vec3[] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];

/** Plays one world's lights, camera, settings and recovery in a random order. Each draw's casters, cascades,
 * cameras and arrays are what the world then holds asks for, given the casters of the last draw submitted. */
async function play(seed: number, warnings: string[]) {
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
    // A few places, so lights often tie or nearly do.
    const place = (): Vec3 => [draw(3) * 5 - 4.7, draw(2) * 6 + 0.7, draw(3) * 5 - 4.9];
    const aim = () => {
        // Straight down and up are the light basis's degenerate directions.
        const at = pick<Vec3>([
            [0, -1, 0],
            [0, 1, 0],
            [0.1, -1, 0.06],
            place(),
            place(),
            place(),
            place(),
        ]);
        return lookAtRotation(
            0,
            0,
            0,
            at[0],
            draw(3) ? -Math.abs(at[1]) : at[1],
            at[2],
            0,
            at[0] ? 1 : 0,
            1,
        );
    };

    let main = -1;
    let abort = false;
    let onDraw: () => void = () => {};
    const frames: PointShadowFrame[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [
            RenderTransformHistoryPlugin,
            {
                name: "ShadowOrders",
                dependencies: [RenderTransformHistoryPlugin],
                components: [
                    ShadowCamera,
                    Camera,
                    RenderLayers,
                    DirectionalLight,
                    PointLight,
                    SpotLight,
                ],
                recovery: "stateless",
                systems: [{ group: "draw", update: () => onDraw() }],
            },
        ],
    });
    const { world } = app;
    const drift = (turn: number[], by = pick([1, 1, 1.1])) => turn.map((v) => v * by) as Four;
    const camera = world.storage(Camera);
    const transform = world.storage(GlobalTransform);
    const directional = world.storage(DirectionalLight);
    const settings = world.resource(PointShadows);

    const spawnCamera = () => {
        main = world.create();
        const scale = pick<Vec3>([
            [1, 1, 1],
            [1, 1, 1],
            [2, 2, 2],
            [2, 0.5, 1],
        ]);
        world.add(main, GlobalTransform, { translation: place(), rotation: aim(), scale });
        world.add(main, Camera, { near: 0.1, far: 500 });
        // Core drops the view a restore orphaned at the next frame, which this world has none of.
        detachView(world, main);
        attachView(world, main);
    };
    spawnCamera();
    settings.casters = pick([1, 2, 8]);
    settings.atlas = pick([256, 2048]);

    let lights: number[] = [];
    let incumbents = new Set<number>();
    let capped = false;
    let full = false;
    let image: { world: ReturnType<World["snapshot"]>; lights: number[]; main: number } | undefined;

    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed} after ${log.slice(-25).join(", ")}`).toEqual(want);
    };
    const near = (what: string, got: ArrayLike<number>, want: ArrayLike<number>, by: number) => {
        for (let i = 0; i < want.length; i++)
            if (!(Math.abs(got[i]! - want[i]!) <= by))
                check(what, [...Array.from(got)], [...Array.from(want)]);
    };
    /** Whether two matrices put a few points at the same place. */
    const same = (
        what: string,
        got: Float32Array,
        gotAt: number,
        want: Float32Array,
        eye: Vec3,
        forward: Vec3,
        tile?: ArrayLike<number>,
    ) => {
        for (const [x, y, z] of [
            [0, 0, 0],
            [0.3, -0.2, 0.1],
            [-0.1, 0.25, -0.3],
        ] as Vec3[]) {
            const point = add(add(eye, forward, 3), [x, y, z]);
            const [u, v, depth, w] = project(want, 0, point);
            // A tile rectangle is in texture coordinates, whose y runs down.
            const placed = tile
                ? [
                      (tile[0]! + (u! * 0.5 + 0.5) * tile[2]!) * 2 - 1,
                      1 - (tile[1]! + (0.5 - v! * 0.5) * tile[3]!) * 2,
                  ]
                : [u!, v!];
            near(what, project(got, gotAt, point), [...placed, depth!, w!], 1e-4 * Math.max(1, w!));
        }
    };
    const clip = new Float32Array(16);

    function points() {
        const cap = Math.min(8, Math.max(1, Math.round(settings.casters)));
        const side = powerOfTwo(settings.atlas);
        const from = main < 0 ? undefined : pose(world, main).at;
        const ranked = lights
            .filter((eid) => world.has(eid, PointLight) || world.has(eid, SpotLight))
            .map((eid) => {
                const spot = world.has(eid, SpotLight);
                const light = world.storage(spot ? SpotLight : PointLight);
                const { at } = pose(world, eid);
                const range = light.range.get(eid);
                const away = from ? add(at, from, -1) : ([0, 0, 0] as Vec3);
                const importance =
                    (light.intensity.get(eid) * range * range) / Math.max(1, dot(away, away));
                const held = incumbents.has(eid) ? 1 + Math.max(0, settings.hysteresis) : 1;
                return { eid, spot, light, at, range, rank: importance * held, importance };
            })
            .filter(({ eid, light, range }) => light.shadowMapsEnabled.get(eid) && range > 0)
            .sort((a, b) => b.rank - a.rank || a.eid - b.eid);
        const over = ranked.length - cap;
        const casters = ranked.slice(0, cap);
        const wanted = casters.length;
        // Each face needs one of the atlas's 64-pixel tiles at least.
        const faces = () => casters.reduce((sum, { spot }) => sum + (spot ? 1 : 6), 0);
        while (faces() > (side / 64) ** 2) casters.pop();
        const dropped = wanted - casters.length;
        const want: string[] = [];
        if (over > 0 && !capped)
            want.push(
                `standard: ${ranked.length} shadowed point lights exceed the ${cap} caster cap; the ${over} least important cast no shadow (raise PointShadows.casters, max 8)`,
            );
        if (dropped > 0 && !full)
            want.push(
                `standard: ${dropped} shadowed point light(s) dropped — the ${side}×${side} shadow atlas is full (raise PointShadows.atlas or lower PointShadows.casters)`,
            );
        capped = over > 0;
        full = dropped > 0;
        if (over > 0) {
            const plain = ranked.toSorted((a, b) => b.importance - a.importance || a.eid - b.eid);
            if (
                !plain
                    .slice(0, cap)
                    .every(({ eid }) => ranked.slice(0, cap).some((r) => r.eid === eid))
            )
                reach("an incumbent holds off a brighter light");
        }
        if (dropped) reach("the atlas is full");

        const count = updatePointShadows(world, main, frames);
        check("point warnings", warnings.splice(0), want);
        check(
            "casters",
            frames.slice(0, count).map(({ light }) => light),
            casters.map(({ eid }) => eid),
        );
        let tile = side;
        while ((side / tile) ** 2 < faces()) tile /= 2;
        const combos = pointComboEids(world);
        check("point cameras", combos.length, faces());
        const rects = pointTileRects(world);
        const taken = new Set<string>();
        let combo = 0;
        for (const [slot, { eid, spot, light, at, range }] of casters.entries()) {
            const frame = frames[slot]!;
            const { forward } = pose(world, eid);
            const outer = spot ? world.storage(SpotLight).outerAngle.get(eid) : 0;
            const half = spot
                ? Math.tan(
                      Math.max(
                          Math.PI / 180,
                          outer >= Math.PI / 2 ? Math.fround(Math.PI / 2 - 1e-4) : outer,
                      ),
                  )
                : 1;
            // Three texels past the edge on each side hold the filter's footprint.
            const tangent = half + 6 / tile;
            check(
                `caster ${eid}`,
                [
                    frame.slot,
                    frame.spot,
                    frame.tilePx,
                    frame.depthBias,
                    frame.normalBias,
                    frame.far,
                ],
                [
                    slot,
                    spot,
                    tile,
                    light.depthBias.get(eid),
                    light.shadowNormalBias.get(eid),
                    range,
                ],
            );
            near(`caster ${eid} placement`, frame.pos, at, 1e-6);
            near(`caster ${eid} cone`, [frame.coneTanHalf / tangent], [spot ? 1 : 0], 1e-4);
            if (spot) {
                near(`caster ${eid} axis`, frame.fwd, forward, 1e-5);
                near(
                    `caster ${eid} basis`,
                    [
                        dot(frame.right, frame.up),
                        dot(frame.right, frame.fwd),
                        dot(frame.up, frame.fwd),
                        dot(frame.right, frame.right),
                        dot(frame.up, frame.up),
                    ],
                    [0, 0, 0, 1, 1],
                    1e-5,
                );
            }
            for (let face = 0; face < 6; face++) {
                const rect = rects.slice((slot * 6 + face) * 4, (slot * 6 + face) * 4 + 4);
                if (spot && face) {
                    check(`caster ${eid} has no face ${face}`, [...rect], [0, 0, 0, 0]);
                    continue;
                }
                const [u, v, du, dv] = Array.from(rect, (x) => x * side);
                check(`tile size of ${eid}`, [du, dv], [tile, tile]);
                check(`tile grid of ${eid}`, [u! % tile, v! % tile], [0, 0]);
                check(`tile bounds of ${eid}`, u! >= 0 && v! >= 0 && u! < side && v! < side, true);
                check(`tile of ${eid} is its own`, taken.has(`${u},${v}`), false);
                taken.add(`${u},${v}`);
                const cam = combos[combo]!;
                check(
                    `camera of ${eid}`,
                    [
                        !!cameraView(world, cam),
                        camera.mode.get(cam),
                        maskOf(world, cam),
                        camera.near.get(cam),
                        camera.far.get(cam),
                    ],
                    [
                        true,
                        CameraMode.Perspective,
                        maskOf(world, eid),
                        Math.fround(range / 1000),
                        range,
                    ],
                );
                near(
                    `lens of ${eid}`,
                    [camera.fov.get(cam)],
                    [(Math.atan(tangent) * 360) / Math.PI],
                    4e-5,
                );
                const seen = pose(world, cam);
                near(`camera of ${eid} place`, seen.at, at, 1e-6);
                near(`camera of ${eid} aim`, seen.forward, spot ? forward : AXES[face]!, 1e-5);
                if (spot) near(`camera of ${eid} roll`, seen.up, frame.up, 1e-5);
                computeClipFromWorld(world, cam, 1, clip);
                same(
                    `face ${face} of ${eid}`,
                    pointFaceVP(world),
                    combo * 16,
                    clip,
                    at,
                    seen.forward,
                    rect,
                );
                check(
                    `meta of ${eid}`,
                    [...pointComboMeta(world).slice(combo * 4, combo * 4 + 2)],
                    [slot, face],
                );
                combo++;
            }
        }
        const live = rects.slice(casters.length * 24);
        check(
            "no tile past the casters",
            live.some((x) => x !== 0),
            false,
        );
        commitPointCastersOnSubmit(world);
        return casters.map(({ eid }) => eid);
    }

    function sun() {
        const casting = lights
            .filter(
                (eid) => world.has(eid, DirectionalLight) && directional.shadowMapsEnabled.get(eid),
            )
            .sort(
                (a, b) => directional.illuminance.get(b) - directional.illuminance.get(a) || a - b,
            );
        const [light] = casting;
        updateCascades(world, main);
        warnings.length = 0;
        if (light === undefined || main < 0) {
            check("no cascades", cascadeCount(world), 0);
            return;
        }
        const ortho = camera.mode.get(main) === CameraMode.Orthographic;
        const cascades = Math.min(4, Math.max(1, directional.numCascades.get(light)));
        const n = ortho ? 1 : cascades;
        const side = powerOfTwo(world.resource(DirectionalLightShadowMap).size);
        const reachable = directional.maximumDistance.get(light);
        const overlap = Math.max(0, directional.overlapProportion.get(light));
        const down = pose(world, light).forward;
        const toward: Vec3 = [-down[0], -down[1], -down[2]];
        const eids = cascadeComboEids(world);
        check(
            "cascades",
            [cascadeCount(world), eids.length, sunCascades(world), sunResolution(world)],
            [n, n, cascades, side],
        );
        check(
            "bias",
            [...sunBias(world)],
            [directional.depthBias.get(light), directional.shadowNormalBias.get(light)],
        );
        near("overlap", [sunOverlap(world)], [overlap], 1e-6);
        near("toward the light", sunTowardLight(world), toward, 1e-5);
        const eye = pose(world, main);
        const aspect = world.resource(Views).get(main)?.aspect ?? 1;
        const first = directional.firstCascadeFarBound.get(light);
        const bound = (i: number) =>
            i === n - 1 ? reachable : first * (reachable / first) ** (i / (n - 1));
        const columns = n === 1 ? 1 : 2;
        // Boxes are fitted again only for a changed input.
        const covers = cascadeCovers(world);
        const [cover] = covers;
        covers[0] = -1;
        updateCascades(world, main);
        check("an unchanged draw fits no box", covers[0], -1);
        covers[0] = cover!;
        warnings.length = 0;
        for (let i = 0; i < n; i++) {
            const at = i * 16;
            const recv = cascadeRecvVP(world);
            const cover = cascadeCovers(world)[i]!;
            const rect = cascadeTileRects(world).slice(i * 4, i * 4 + 4);
            check(
                `tile ${i}`,
                [...rect],
                [
                    (i % columns) / columns,
                    Math.floor(i / columns) / columns,
                    1 / columns,
                    1 / columns,
                ],
            );
            check(`meta ${i}`, cascadeMeta(world)[i * 4], i);
            // A scaled camera sees each axis by its scale, and in perspective by that over the depth's.
            const { x: sx, y: sy, z: sz } = transform.scale;
            const [wide, tall, deep] = [sx, sy, sz].map((s) => s.get(main)) as Vec3;
            const half = camera.size.get(main);
            const tan = Math.tan((camera.fov.get(main) * Math.PI) / 360);
            const from = i ? bound(i - 1) * (1 - overlap) : camera.near.get(main);
            const to = bound(i);
            // A first bound past the last makes the later slices empty, and no depth selects them.
            const empty = !ortho && from >= to;
            if (empty) reach("a slice is empty");
            const level = ortho && eye.forward[1] >= -1e-3;
            const corners: Vec3[] = [];
            if (ortho) {
                check("one box for every depth", cascadeFars(world)[0]! >= 1e9, true);
                for (const x of [-1, 1])
                    for (const y of [-1, 1]) {
                        const edge = add(
                            add(eye.at, eye.right, x * half * aspect * wide),
                            eye.up,
                            y * half * tall,
                        );
                        const t = -edge[1] / eye.forward[1];
                        // A level camera sees no ground, so its box surrounds the point ahead of it.
                        corners.push(
                            eye.forward[1] < -1e-3
                                ? add(edge, eye.forward, t)
                                : add(
                                      add(add(eye.at, eye.forward, reachable), eye.right, x),
                                      eye.up,
                                      y,
                                  ),
                        );
                    }
            } else {
                near(`far bound ${i}`, [cascadeFars(world)[i]! / to], [1], 1e-5);
                for (const depth of [from, to])
                    for (const x of [-1, 1])
                        for (const y of [-1, 1])
                            corners.push(
                                add(
                                    add(
                                        add(eye.at, eye.forward, depth),
                                        eye.right,
                                        (x * depth * tan * aspect * wide) / deep,
                                    ),
                                    eye.up,
                                    (y * depth * tan * tall) / deep,
                                ),
                            );
                const longest = Math.max(
                    Math.hypot(...add(corners[7]!, corners[0]!, -1)),
                    Math.hypot(...add(corners[7]!, corners[4]!, -1)),
                );
                if (!empty)
                    near(
                        `the box of ${i} is as wide as its slice is long`,
                        [(cover * 2) / longest],
                        [1],
                        1e-4,
                    );
            }
            for (const corner of empty ? [] : corners)
                for (const lift of [0, reachable]) {
                    // Snapping moves the box half a texel, and lifts reach what casts from above it.
                    const [x, y, z] = project(recv, at, add(corner, toward, lift));
                    check(
                        `slice ${i} is in its box: ${[x, y, z]}`,
                        Math.abs(x!) < 1 + 2 / side &&
                            Math.abs(y!) < 1 + 2 / side &&
                            z! > -1e-4 &&
                            z! < 1 + 1e-4,
                        true,
                    );
                }
            for (const axis of [0, 1]) {
                const across = corners.map((corner) => project(recv, at, corner)[axis]!);
                const middle = (Math.min(...across) + Math.max(...across)) / 2;
                if (!empty && !level) near(`the middle of ${i}`, [middle], [0], 2 / side);
            }
            const origin = project(recv, at, [0, 0, 0]);
            for (const axis of [0, 1]) {
                const texel = (origin[axis]! * side) / 2;
                near(`texels of ${i} hold still`, [Math.abs(texel - Math.round(texel))], [0], 0.02);
            }
            const cam = eids[i]!;
            check(
                `camera ${i}`,
                [
                    !!cameraView(world, cam),
                    camera.mode.get(cam),
                    camera.near.get(cam),
                    maskOf(world, cam),
                ],
                [true, CameraMode.Orthographic, 0, maskOf(world, light)],
            );
            computeClipFromWorld(world, cam, 1, clip);
            same(`cascade ${i} culls the box it draws`, recv, at, clip, eye.at, eye.forward);
            same(
                `cascade ${i} in its tile`,
                cascadeFaceVP(world),
                at,
                recv.slice(at, at + 16),
                eye.at,
                eye.forward,
                rect,
            );
        }
    }

    const events: Record<string, () => void> = {
        spawn() {
            if (lights.length > 11) return;
            const eid = world.create();
            const kind = pick(["sun", "point", "point", "spot", "spot"] as const);
            log.push(`${log.pop()} ${eid} ${kind}`);
            world.add(eid, GlobalTransform, { translation: place(), rotation: drift(aim()) });
            const shared = {
                shadowMapsEnabled: draw(5) ? 1 : 0,
                depthBias: draw(4) / 4,
                shadowNormalBias: draw(4) / 2,
            };
            if (kind === "sun")
                world.add(eid, DirectionalLight, {
                    ...shared,
                    illuminance: pick([1000, 1000, 5000]),
                    maximumDistance: pick([8, 50, 150]),
                    numCascades: draw(6),
                    firstCascadeFarBound: pick([2, 10]),
                    overlapProportion: pick([-1, 0, 0.25]),
                });
            else if (kind === "point")
                world.add(eid, PointLight, {
                    ...shared,
                    range: draw(9) ? pick([5, 20]) : 0,
                    intensity: pick([100, 110, 120, 400]),
                });
            else
                world.add(eid, SpotLight, {
                    ...shared,
                    range: pick([5, 20]),
                    intensity: pick([100, 110, 120, 400]),
                    outerAngle: pick([0, 0.4, Math.PI / 4, 1.5, 2]),
                });
            if (draw(4) === 0) world.add(eid, RenderLayers, { mask: draw(4) });
            lights.push(eid);
        },
        destroy() {
            const eid = pick(lights);
            if (eid === undefined) return;
            log.push(`${log.pop()} ${eid}`);
            lights = lights.filter((other) => other !== eid);
            world.destroy(eid);
        },
        retype() {
            const eid = pick(lights);
            if (eid === undefined) return;
            const kind = draw(4);
            const type = [PointLight, SpotLight, DirectionalLight, RenderLayers][kind]!;
            log.push(`${log.pop()} ${eid} ${kind}`);
            if (world.has(eid, type)) world.remove(eid, type);
            else if (type === RenderLayers) world.add(eid, RenderLayers, { mask: draw(4) });
            else world.add(eid, type, { shadowMapsEnabled: 1 });
        },
        edit() {
            const eid = pick(lights);
            if (eid === undefined) return;
            log.push(`${log.pop()} ${eid}`);
            if (world.has(eid, DirectionalLight)) {
                const change = draw(7);
                if (change === 0) directional.shadowMapsEnabled.set(eid, draw(2));
                if (change === 1) directional.maximumDistance.set(eid, pick([8, 50, 150]));
                if (change === 2) directional.numCascades.set(eid, draw(6));
                if (change === 3) directional.firstCascadeFarBound.set(eid, pick([2, 10]));
                if (change === 4) directional.overlapProportion.set(eid, pick([-1, 0, 0.25]));
                if (change === 5) directional.illuminance.set(eid, pick([1000, 5000]));
                if (change === 6) directional.depthBias.set(eid, draw(4) / 4);
                return;
            }
            for (const type of [PointLight, SpotLight]) {
                if (!world.has(eid, type)) continue;
                const light = world.storage(type);
                const change = draw(5);
                if (change === 0) light.shadowMapsEnabled.set(eid, draw(2));
                if (change === 1) light.range.set(eid, pick([5, 20]));
                if (change === 2) light.intensity.set(eid, pick([100, 110, 120, 400]));
                if (change === 3) light.shadowNormalBias.set(eid, draw(4) / 2);
                if (change === 4 && type === SpotLight)
                    world.storage(SpotLight).outerAngle.set(eid, pick([0, 0.4, 1.5, 2]));
            }
        },
        move() {
            const eid = pick([...lights, main]);
            if (eid < 0) return;
            log.push(`${log.pop()} ${eid}`);
            if (draw(2)) transform.translation.set(eid, ...place());
            else transform.rotation.set(eid, ...drift(aim(), eid === main ? 1 : undefined));
        },
        lens() {
            if (main < 0) return;
            const change = draw(7);
            log.push(`${log.pop()} ${change}`);
            if (change === 6)
                transform.scale.set(
                    main,
                    ...pick<Vec3>([
                        [1, 1, 1],
                        [2, 2, 2],
                        [2, 0.5, 1],
                        [1, 1, 3],
                    ]),
                );
            if (change === 0)
                camera.mode.set(main, draw(2) ? CameraMode.Orthographic : CameraMode.Perspective);
            if (change === 1) camera.fov.set(main, pick([30, 60, 100]));
            if (change === 2) camera.size.set(main, pick([3, 8]));
            if (change === 3) camera.near.set(main, pick([0.1, 1]));
            if (change === 4) world.resource(Views).get(main)!.aspect = pick([0.5, 1, 2]);
            if (change === 5)
                transform.rotation.set(main, ...pick([lookAtRotation(0, 0, 0, 1, 0, 2), aim()]));
        },
        eye() {
            if (main < 0) return spawnCamera();
            if (draw(2)) return;
            detachView(world, main);
            world.destroy(main);
            main = -1;
        },
        settings() {
            const change = draw(4);
            if (change === 0) settings.casters = pick([0, 1, 1, 2, 3, 8, 9]);
            if (change === 1) settings.atlas = pick([100, 256, 300, 1000, 9000]);
            if (change === 2) settings.hysteresis = pick([-1, 0, 0.25, 2]);
            if (change === 3)
                world.resource(DirectionalLightShadowMap).size = pick([100, 500, 2048, 9000]);
            log.push(`${log.pop()} ${JSON.stringify(settings)}`);
        },
        /** Something else takes the ids a restore or a smaller pool gave back. */
        stranger() {
            world.add(world.create(), GlobalTransform);
        },
        tick() {
            world.tick();
        },
        snapshot() {
            image = { world: world.snapshot(), lights: [...lights], main };
        },
        restore() {
            if (!image) return;
            world.restore(image.world);
            ({ main } = image);
            lights = [...image.lights];
            if (main >= 0 && !cameraView(world, main)) attachView(world, main);
        },
        teardown() {
            if (draw(3)) return;
            destroyCascades(world);
            destroyPointShadows(world);
            check("a torn down pool", [...world.query([ShadowCamera])].length, 0);
        },
        draw() {
            let casters: number[] = [];
            abort = draw(5) === 0;
            onDraw = () => {
                casters = points();
                sun();
                // Cascade cameras wait for the next casting sun, restored ones included.
                const kind = world.storage(ShadowCamera).kind;
                const pools = [cascadeComboEids(world), pointComboEids(world)];
                for (const k of cascadeCount(world) ? [0, 1] : [1])
                    check(
                        "no shadow camera is outside its pool",
                        [...world.query([ShadowCamera])]
                            .filter((eid) => kind.get(eid) === k)
                            .sort(),
                        [...pools[k]!].sort(),
                    );
                if (abort) throw new Error("dropped");
            };
            if (abort) {
                expect(() => world.step(0)).toThrow("dropped");
                if (casters.some((eid) => !incumbents.has(eid)))
                    reach("a dropped draw picks a new caster");
            } else {
                world.step(0);
                incumbents = new Set(casters);
            }
        },
    };
    const Order = [
        "spawn",
        "spawn",
        "spawn",
        "spawn",
        "destroy",
        "retype",
        "edit",
        "edit",
        "edit",
        "move",
        "move",
        "move",
        "lens",
        "lens",
        "eye",
        "settings",
        "settings",
        "stranger",
        "tick",
        "snapshot",
        "restore",
        "restore",
        "teardown",
        "draw",
        "draw",
        "draw",
        "draw",
        "draw",
        "draw",
        "draw",
        "draw",
    ];
    try {
        for (let step = 0; step < STEPS; step++) {
            const event = pick(Order);
            log.push(event);
            try {
                events[event]!();
            } catch (error) {
                if (error instanceof Error && !error.message.includes("seed:"))
                    error.message = `seed: ${seed} after ${log.slice(-25).join(", ")}\n${error.message}`;
                throw error;
            }
        }
    } finally {
        app.dispose();
    }
}

test("over generated orders of lights, camera, settings and recovery, each draw's shadow cameras, tiles and boxes are those its world asks for", async () => {
    const warnings: string[] = [];
    using _warn = spyOn(console, "warn").mockImplementation((message: string) => {
        warnings.push(message);
    });
    for (let seed = 1; seed <= SEEDS; seed++) await play(seed, warnings);
    for (const path of [
        "a slice is empty",
        "a dropped draw picks a new caster",
        "an incumbent holds off a brighter light",
        "the atlas is full",
    ])
        expect(reached[path], path).toBeGreaterThan(1);
});

test("a cascade camera moved along any one axis goes back to its box", async () => {
    const app = await createApp({ defaults: false, plugins: [RenderTransformHistoryPlugin] });
    const { world } = app;
    const { translation } = world.storage(GlobalTransform);
    const main = world.create();
    world.add(main, GlobalTransform, { translation: [1, 2, 3] });
    world.add(main, Camera, { near: 0.1, fov: 60 });
    const sun = world.create();
    world.add(sun, GlobalTransform, { rotation: lookAtRotation(0, 0, 0, 0.2, -1, 0.3) });
    world.add(sun, DirectionalLight, {
        shadowMapsEnabled: 1,
        maximumDistance: 20,
        numCascades: 1,
    });
    updateCascades(world, main);
    const [camera] = cascadeComboEids(world);
    for (const axis of ["x", "y", "z"] as const) {
        const at = translation[axis].get(camera!);
        translation[axis].set(camera!, at + 1);
        updateCascades(world, main);
        expect(translation[axis].get(camera!), axis).toBe(at);
    }
    app.dispose();
});
