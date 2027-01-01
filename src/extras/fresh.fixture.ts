import { afterAll, expect, test } from "bun:test";
import { gpuApps } from "../../scripts/gpu.fixture";
import { randomFrom } from "../../scripts/random.fixture";
import {
    attachTexture,
    Camera,
    captureTexture,
    DebandDither,
    detachView,
    RenderLayers,
    Tonemapping,
    TonemappingMethod,
} from "../core/rendering";
import { Transform } from "../core/transform";
import type { Component, Plugin, World } from "../engine";
import { rawDevice } from "../engine/runtime";

const SEEDS = Number(process.env.FRESH_ORDERS ?? 6);
const FIRST = Number(process.env.FRESH_ORDERS_FROM ?? 1);
const STEPS = 30;

type Value = number | readonly number[];
/** A component an order may add, with the values each of its fields takes. */
export interface Part {
    name: string;
    component: Component;
    fields: Record<string, readonly Value[]>;
    /** Added to every entity of its kind and never removed. */
    always?: true;
}
type Parts = Map<Part, Record<string, Value>>;
interface Entity {
    eid: number;
    parts: Parts;
    /** An item's place, which no other living item shares. */
    place: number;
    /** A camera's target: its size, and the camera below it on the same one. */
    size: (typeof SIZES)[number];
    below?: Entity;
}

const LAYERS: Part = { name: "RenderLayers", component: RenderLayers, fields: { mask: [1, 2, 3] } };
const CAMERA: Part = {
    name: "Camera",
    component: Camera,
    fields: { antialias: [0, 1], clearColor: [0x204060, 0x808080] },
    always: true,
};
const SIZES = [
    { width: 16, height: 16 },
    { width: 24, height: 16 },
    { width: 16, height: 24 },
];
const PLACES = [
    [-1.2, 1.2, -1],
    [1.2, 1.2, 0],
    [-1.2, -1.2, 1],
    [1.2, -1.2, 2],
] as const;

/**
 * Tests that one World's items and cameras, through random creation, removal, recycling, replacement and field edits,
 * draw what a World just emptied and given the same entities draws, so nothing an earlier frame left behind shows; and
 * that, emptied again after an order it has played before, it holds no more textures and buffers than the last time.
 * `prepare` returns any entities it makes, which go before the first order.
 */
export function freshOrders(
    path: string,
    claim: string,
    plugins: readonly Plugin[],
    parts: { items: readonly Part[]; cameras: readonly Part[] },
    prepare?: (world: World) => number[],
) {
    const seeded: Entity[][] = [];
    const itemParts = [...parts.items, LAYERS];
    const cameraParts = [CAMERA, ...parts.cameras, LAYERS];

    function fill(world: World, entity: Entity, camera: boolean) {
        const { eid } = entity;
        world.add(eid, Transform, {
            translation: camera ? [0, 0, 6] : [...PLACES[entity.place]!],
        });
        if (camera) {
            world.add(eid, Tonemapping, { method: TonemappingMethod.None });
            world.add(eid, DebandDither, { enabled: 0 });
        }
        for (const [part, values] of entity.parts) world.add(eid, part.component, values as never);
        if (camera) attach(world, entity);
    }
    function attach(world: World, entity: Entity, below = entity.below) {
        const texture = below && targets.get(world)!.get(below.eid);
        const attached = texture
            ? attachTexture(world, entity.eid, texture)
            : attachTexture(world, entity.eid, entity.size);
        targets.get(world)!.set(entity.eid, attached);
    }
    const targets = new WeakMap<World, Map<number, GPUTexture>>();

    /** Cameras of each sample count, alone and stacked, so that every pipeline is made before the first frame. */
    const start = (world: World) => {
        targets.set(world, new Map());
        const entities: Entity[] = (prepare?.(world) ?? []).map((eid) => ({
            eid,
            parts: new Map(),
            place: 0,
            size: SIZES[0]!,
        }));
        for (const antialias of [0, 1])
            for (const stacked of [false, true]) {
                const entity: Entity = {
                    eid: world.create(),
                    parts: new Map([
                        [CAMERA, { antialias, clearColor: 0, order: stacked ? 1 : 0 }],
                        ...parts.cameras
                            .filter((part) => part.always)
                            .map((part) => [part, {}] as const),
                    ]),
                    place: 0,
                    size: SIZES[0]!,
                    below: stacked ? entities.at(-1) : undefined,
                };
                entities.push(entity);
                fill(world, entity, true);
            }
        seeded.push(entities);
    };
    const apps = gpuApps(
        path,
        [0, 1].map(() => ({
            defaults: false,
            plugins: [
                ...plugins,
                { name: "FreshOrders", dependencies: [...plugins], initialize: start },
            ],
        })),
    );
    const restores: (() => void)[] = [];
    afterAll(() => {
        for (const restore of restores) restore();
    });
    let live: Set<GPUTexture>;

    async function play(seed: number, counts: Record<string, number>) {
        const draw = randomFrom(seed);
        const pick = <T>(values: readonly T[]) => values[draw(values.length)]!;
        const world = apps()[0]!.world;
        const reference = apps()[1]!.world;
        const log: string[] = [];
        const did = (what: string, detail: unknown = "") => {
            counts[what] = (counts[what] ?? 0) + 1;
            log.push(`${what} ${detail}`);
        };
        const empty = (world: World, entities: Entity[]) => {
            for (const { eid } of entities) world.destroy(eid);
            targets.get(world)!.clear();
            world.step(0);
        };
        if (seeded.length) {
            for (const [i, app] of apps().entries()) empty(app.world, seeded[i]!);
            seeded.length = 0;
            live = new Set();
            // Attached textures come from the native device, the rest from the World's.
            for (const device of [world.gpu.device, rawDevice(world.gpu.device)])
                for (const kind of ["createTexture", "createBuffer"] as const) {
                    const create = device[kind] as (descriptor: never) => GPUTexture;
                    const methods = device as unknown as Record<string, unknown>;
                    methods[kind] = (descriptor: never) => {
                        const made = create.call(device, descriptor);
                        live.add(made);
                        const destroy = made.destroy.bind(made);
                        made.destroy = () => {
                            live.delete(made);
                            destroy();
                        };
                        return made;
                    };
                    restores.push(() => {
                        methods[kind] = create;
                    });
                }
        }
        let items: Entity[] = [];
        let cameras: Entity[] = [];
        const choose = (part: Part) =>
            Object.fromEntries(
                Object.entries(part.fields).map(([field, values]) => [field, pick(values)]),
            );
        const alone = () =>
            cameras.filter((c) => !c.below && !cameras.some((other) => other.below === c));
        const create = (camera: boolean) => {
            const own: Parts = new Map();
            for (const part of camera ? cameraParts : itemParts)
                if (part.always || draw(2)) own.set(part, choose(part));
            const free = PLACES.map((_, i) => i).filter(
                (place) => !items.some((item) => item.place === place),
            );
            const below = camera && alone().length && draw(2) ? pick(alone()) : undefined;
            if (camera) own.get(CAMERA)!.order = below ? 1 : 0;
            const entity = {
                eid: world.create(),
                parts: own,
                place: camera ? 0 : pick(free),
                size: below?.size ?? pick(SIZES),
                below,
            };
            (camera ? cameras : items).push(entity);
            fill(world, entity, camera);
            did(camera ? "camera" : "item", entity.eid);
        };
        const destroy = (entity: Entity, camera: boolean) => {
            did("destroy", entity.eid);
            // A camera above goes with its target's first camera, so the two Worlds stack alike.
            const gone = [entity, ...cameras.filter((c) => camera && c.below === entity)];
            for (const { eid } of gone) world.destroy(eid);
            items = items.filter((other) => !gone.includes(other));
            cameras = cameras.filter((other) => !gone.includes(other));
        };
        const change = () => {
            const camera = draw(2) === 0;
            const kind = camera ? cameras : items;
            const limit = camera ? 3 : PLACES.length;
            const action = draw(8);
            if (!kind.length || (action === 0 && kind.length < limit)) return create(camera);
            const entity = pick(kind);
            if (action === 1) {
                destroy(entity, camera);
                if (draw(2)) create(camera);
                return;
            }
            if (action === 2 && camera && !entity.below) {
                did("resize", entity.eid);
                entity.size = pick(SIZES);
                const stack = [entity, ...cameras.filter((c) => c.below === entity)];
                for (const { eid } of stack) detachView(world, eid);
                for (const member of stack) {
                    member.size = entity.size;
                    attach(world, member);
                }
                return;
            }
            const part = pick(camera ? cameraParts : itemParts);
            const values = entity.parts.get(part);
            const name = `${part.name} of ${entity.eid}`;
            if (!values || (action < 5 && !part.always)) {
                if (values) {
                    did("remove", name);
                    world.remove(entity.eid, part.component);
                    entity.parts.delete(part);
                    if (draw(2)) return;
                }
                did("add", name);
                const next = choose(part);
                world.add(entity.eid, part.component, next as never);
                entity.parts.set(part, next);
                return;
            }
            const fields = Object.keys(part.fields);
            if (!fields.length) return;
            const field = pick(fields);
            const value = pick(part.fields[field]!);
            did("edit", `${field} of ${name} to ${value}`);
            values[field] = value;
            const column = (world.storage(part.component) as Record<string, unknown>)[field] as {
                set(eid: number, ...values: number[]): void;
            };
            column.set(entity.eid, ...(typeof value === "number" ? [value] : value));
        };

        for (let step = 0; step < STEPS; step++) {
            for (let n = 1 + draw(3); n > 0; n--) change();
            world.step(0);
            if (step % 3) continue;
            // Equal depths and outlines order by entity, so the reference gets its own in the same order.
            const copies = new Map<Entity, Entity>();
            for (const entity of [...items, ...cameras].sort((a, b) => a.eid - b.eid))
                copies.set(entity, { ...entity, eid: reference.create() });
            for (const entity of [...items, ...cameras]) {
                const copy = copies.get(entity)!;
                copy.below = entity.below && copies.get(entity.below);
                fill(reference, copy, cameras.includes(entity));
            }
            reference.step(0);
            for (const camera of cameras) {
                if (camera.below) continue;
                const [got, want] = await Promise.all([
                    captureTexture(world, camera.eid),
                    captureTexture(reference, copies.get(camera)!.eid),
                ]);
                // Items blend in the order they were added, which may round apart by one.
                let worst = 0;
                for (let i = 0; i < want.rgba.length; i++)
                    worst = Math.max(worst, Math.abs(want.rgba[i]! - got.rgba[i]!));
                const colors = new Set(new Uint32Array(want.rgba.buffer)).size;
                if (colors > 1) counts.drawn = (counts.drawn ?? 0) + 1;
                expect(
                    worst,
                    `camera ${camera.eid}; seed ${seed}, after ${log.slice(-16).join(", ")}`,
                ).toBeLessThanOrEqual(1);
            }
            empty(reference, [...copies.values()]);
        }
        empty(world, [...items, ...cameras]);
        await world.gpu.device.queue.onSubmittedWorkDone();
        // The readback pool's size follows how soon the GPU answers.
        return [...live].filter(({ label }) => label !== "shallot-readback-staging").length;
    }

    test(claim, async () => {
        const counts: Record<string, number> = {};
        let held = 0;
        for (let seed = FIRST; seed < FIRST + SEEDS; seed++) held = await play(seed, counts);
        for (const path of ["drawn", "destroy", "resize", "remove", "edit"])
            expect(counts[path], path).toBeGreaterThan(0);
        expect(await play(FIRST, counts), "textures and buffers held").toBeLessThanOrEqual(held);
    });
}
