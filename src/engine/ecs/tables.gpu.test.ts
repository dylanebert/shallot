import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuApps } from "../../../scripts/gpu.fixture";
import type { createApp, Plugin } from "../app";
import { f32, u32 } from "../index";
import { probeBuffer } from "../runtime";
import { type Component, component } from "./component";
import type { World } from "./world";

setDefaultTimeout(TIMEOUT.gpu);

type App = Awaited<ReturnType<typeof createApp>>;
interface Subject {
    app: App;
    world: World;
    table: ReturnType<World["table"]>;
}

const configs: Parameters<typeof createApp>[0][] = [];
const apps = gpuApps(import.meta.path, configs, { warmFrame: false });

/** Declare one independent world, built in the file's beforeAll; its table is declared at initialize. */
function subject(
    name: string,
    components: Component[],
    declare?: (world: World) => ReturnType<World["table"]>,
): () => Subject {
    const index = configs.length;
    const current = {} as Subject;
    const plugin: Plugin = {
        name,
        components,
        initialize(world) {
            current.world = world;
            if (declare) current.table = declare(world);
        },
    };
    configs.push({ defaults: false, plugins: [plugin] });
    return () => {
        current.app = apps()[index];
        return current;
    };
}

async function stepAndValidate(world: World, label: string): Promise<void> {
    const device = world.gpu.device;
    device.pushErrorScope("validation");
    world.step(0);
    await device.queue.onSubmittedWorkDone();
    const error = await device.popErrorScope();
    if (error) throw new Error(`${label}: ${error.message}`);
}

const Record = d.struct({ amount: d.f32, tag: d.u32 });
const Rows = { amount: f32, tag: u32 };

const ObservedRows = component("ObservedRows", { ...Rows });
const observedRows = subject("ObservedRows", [ObservedRows], (world) => {
    const table = world.table("observed-rows", Record);
    table.bindComponent(ObservedRows, { amount: "amount", tag: "tag" });
    return table;
});

test("row observers report changed rows and membership, not the enclosing upload span", () => {
    const { world, table } = observedRows();
    const eids = Array.from({ length: 3 }, () => {
        const eid = world.create();
        world.add(eid, ObservedRows);
        return eid;
    });
    world.step(0);
    const rows = eids.map((eid) => table.rowIndex(eid));
    const events: [number, boolean][] = [];
    const stop = table.observeRows((row, present) => events.push([row, present]));
    try {
        world.storage(ObservedRows).amount.set(eids[0]!, 1);
        world.storage(ObservedRows).tag.set(eids[2]!, 2);
        world.step(0);
        expect(events).toEqual([
            [rows[0]!, true],
            [rows[2]!, true],
        ]);
        events.length = 0;
        world.storage(ObservedRows).amount.set(eids[0]!, 1);
        world.step(0);
        expect(events).toEqual([]);
        world.remove(eids[1]!, ObservedRows);
        expect(events).toEqual([[rows[1]!, false]]);
        events.length = 0;
        table.markRange(rows[0]!, 1);
        expect(events).toEqual([[rows[0]!, true]]);
    } finally {
        stop();
    }
});

const mapped = subject("Mapped", [], (world) => world.table("mapped", Record));

test("an uploaded eid-to-row map has an entry for every entity, not only up to the last one with a row", async () => {
    const { world, table } = mapped();
    table.enableEidLookup();
    const row = table.acquire(world.create());
    for (let i = 0; i < 100; i++) world.create();
    table.upload();
    const map = table.eidToRowBuffer!;
    const words = new Uint32Array((await probeBuffer(world, map, { size: map.size })).bytes);
    expect(words.length).toBeGreaterThanOrEqual(world.entityHighWater);
    expect([...words].filter(Boolean)).toEqual([row + 1]);
    // Entities without a row are not written again with each change.
    table.acquire(2);
    table.upload();
    expect(table.lastMapUploadBytes).toBeLessThan(5 * 4);
    table.upload();
    expect(table.lastMapUploadBytes).toBe(0);
});

const sharedRows = subject("SharedRows", [], (world) => world.table("row-owner", Record));

test("GPU-only records share one row assignment and metadata across growth, reuse and disposal", async () => {
    const { world, table: source } = sharedRows();
    const previous = world.table("row-previous", Record, { gpuOnly: true, rowSource: source });
    const output = world.table("row-output", Record, { gpuOnly: true, rowSource: source });
    const first = source.acquire(7);
    output.enableEidLookup();
    let mapGeneration = -1;
    let activeGeneration = -1;
    const unsubscribeMap = output.subscribeMap((buffer, generation) => {
        expect(buffer).toBe(source.eidToRowBuffer!);
        mapGeneration = generation;
    });
    const unsubscribeActive = output.subscribeActiveRows((buffer, generation) => {
        expect(buffer).toBe(source.activeRowsBuffer!);
        activeGeneration = generation;
    });
    world.gpu.device.queue.writeBuffer(
        previous.buffer,
        first * source.rowBytes,
        new Float32Array([17, 0]),
    );
    const generation = previous.generation;
    for (let i = 0; i < 65; i++) source.acquire(100 + i);
    source.release(7);
    expect(source.acquire(1000)).toBe(first);
    source.deactivate(100);
    source.upload();
    for (const follower of [previous, output]) {
        expect(follower.capacity).toBe(source.capacity);
        expect(follower.highWater).toBe(source.highWater);
        expect(follower.count).toBe(source.count);
        expect(follower.activeRowsBuffer).toBe(source.activeRowsBuffer);
        expect(follower.activeRowsTyped).toBe(source.activeRowsTyped);
        expect(follower.eidToRowBuffer).toBe(source.eidToRowBuffer);
        expect(follower.eidToRowTyped).toBe(source.eidToRowTyped);
        expect(follower.activeGeneration).toBe(activeGeneration);
        expect(follower.mapGeneration).toBe(mapGeneration);
        expect(follower.rowIndex(7)).toBe(-1);
        expect(follower.rowIndex(1000)).toBe(first);
        expect(() => follower.acquire(2)).toThrow("row membership belongs");
        expect(() => follower.release(1000)).toThrow("row membership belongs");
        expect(() => follower.bindMembership(Rows)).toThrow("row membership belongs");
    }
    expect(previous.generation).toBeGreaterThan(generation);
    const bytes = (await probeBuffer(world, previous.buffer, { size: previous.buffer.size })).bytes;
    expect(new Float32Array(bytes)[first * 2]).toBe(17);
    const map = new Uint32Array(
        (await probeBuffer(world, output.eidToRowBuffer!, { size: output.eidToRowBuffer!.size }))
            .bytes,
    );
    expect(map[7]).toBe(0);
    expect(map[1000]).toBe(first + 1);
    const rows = new Uint32Array(
        (await probeBuffer(world, output.activeRowsBuffer!, { size: source.count * 8 })).bytes,
    );
    expect(rows.length).toBe(source.count * 2);
    for (let i = 0; i < source.count; i++) {
        expect(rows[i * 2]).not.toBe(100);
        expect(rows[i * 2 + 1]).toBe(source.rowIndex(rows[i * 2]!));
    }
    unsubscribeMap();
    unsubscribeActive();
    previous.dispose();
    output.dispose();
    source.acquire(2000);
    source.upload();
    expect((await probeBuffer(world, source.activeRowsBuffer!, { size: 8 })).bytes.byteLength).toBe(
        8,
    );
});

const Reconciled = component("ReconciledUpload", { amount: f32 });
const reconciliation = { create: () => ({ eid: 0, calls: 0 }) };
const reconciledUpload = subject("ReconciledUpload", [Reconciled], (world) => {
    const table = world.table("reconciled", d.struct({ amount: d.f32 }));
    table.setUploadPreparation((owner) => {
        const state = owner.resource(reconciliation);
        state.calls++;
        owner.storage(Reconciled).amount.set(state.eid, state.calls);
    });
    table.bindComponent(Reconciled, { amount: "amount" });
    return table;
});

test("table preparation reconciles fields before gathering, once per prepared upload", () => {
    const { world, table } = reconciledUpload();
    const state = world.resource(reconciliation);
    state.eid = world.create();
    world.add(state.eid, Reconciled);
    const row = table.rowIndex(state.eid)!;
    const amount = () => new DataView(table.bytes.buffer).getFloat32(row * table.rowBytes, true);
    table.prepareUpload();
    expect(state.calls).toBe(1);
    expect(amount()).toBe(1);
    table.upload();
    expect(state.calls).toBe(1);
    world.clearChanges();
    world.uploadTables();
    expect(state.calls).toBe(2);
    expect(amount()).toBe(2);
    table.prepareUpload();
    expect(state.calls).toBe(3);
    expect(amount()).toBe(3);
    table.upload();
    expect(state.calls).toBe(3);
    table.dispose();
    table.prepareUpload();
    table.upload();
    expect(state.calls).toBe(3);
});

for (const range of ["unchanged", "sparse", "partial", "full"] as const) {
    const upload = subject("TableUploadProbe", [component("Rows", Rows)], (world) =>
        world.table("table-upload-probe", Record),
    );
    test(`dense tables upload ${range} ranges with writeBuffer and skip unchanged rows`, async () => {
        const { world, table } = upload();

        const count = range === "full" ? 1000 : 100;
        const eids = Array.from({ length: count }, () => world.create());
        const slots = eids.map((eid) => table.acquire(eid));
        expect(table.eidToRowBuffer).toBeUndefined();
        await stepAndValidate(world, "unchanged table upload");
        expect(table.lastUploadPath).toBe("none");
        if (range === "unchanged") return;

        const columns = world.storage(Rows);
        const tableView = new DataView(table.bytes.buffer);
        const write = (eid: number, value: number) => {
            columns.amount.set(eid, value);
            columns.tag.set(eid, eid);
            const offset = slots[eid - eids[0]] * table.rowBytes;
            tableView.setFloat32(offset, columns.amount.get(eid), true);
            tableView.setUint32(offset + 4, columns.tag.get(eid), true);
        };
        if (range === "sparse") {
            write(eids[0], 17.25);
            table.markRange(slots[0], 1);
            await stepAndValidate(world, "sparse record range upload");
            expect(table.lastUploadPath).toBe("writeBuffer");
            const sparseRows = await probeBuffer(world, table.buffer, {
                offset: slots[0] * table.rowBytes,
                size: table.rowBytes,
                label: "table-range-write-proof",
            });
            const sparseData = new DataView(sparseRows.bytes);
            expect(sparseData.getFloat32(0, true)).toBe(17.25);
            expect(sparseData.getUint32(4, true)).toBe(eids[0]);
            return;
        }

        if (range === "partial") {
            for (let i = 1; i < 100; i++) write(eids[i], i + 0.5);
            table.markRange(slots[1], 99);
            await stepAndValidate(world, "partial record range upload");
            expect(table.lastUploadPath).toBe("writeBuffer");
            return;
        }

        for (let i = 0; i < eids.length; i++) write(eids[i], i + 1000);
        table.markRange(slots[0], eids.length);
        await stepAndValidate(world, "full table range upload");
        expect(table.lastUploadPath).toBe("writeBuffer");
        const readRows = await probeBuffer(world, table.buffer, {
            offset: 0,
            size: eids.length * d.sizeOf(Record),
            label: "table-full-upload-proof",
        });
        const actual = new DataView(readRows.bytes);
        for (let i = 0; i < eids.length; i++) {
            expect(actual.getFloat32(i * 8, true)).toBe(columns.amount.get(eids[i]));
            expect(actual.getUint32(i * 8 + 4, true)).toBe(columns.tag.get(eids[i]));
        }
    });
}

const Core = { x: f32 };
const Optional = { y: f32 };
const Flag = {};
const presence = subject(
    "TablePresenceProbe",
    [component("Core", Core), component("Optional", Optional), component("Flag", Flag)],
    (world) => {
        const table = world.table(
            "table-presence-probe",
            d.struct({ x: d.f32, y: d.f32, flags: d.u32 }),
        );
        table.bindComponent(Core, { x: "x" });
        table.bindFields(Optional, { y: "y" });
        table.bindMembership(Optional);
        table.bindPresence(Optional, "flags", 1);
        table.bindPresence(Flag, "flags", 2);
        return table;
    },
);

test("tables combine source fields, optional presence, and several row owners", async () => {
    const { world, table } = presence();
    const eid = world.create();
    world.add(eid, Core);
    world.add(eid, Optional);
    world.add(eid, Flag);
    world.storage(Core).x.set(eid, 4.5);
    world.storage(Optional).y.set(eid, 8.25);
    world.step(0);
    const row = table.rowIndex(eid);
    expect(row).toBeGreaterThanOrEqual(0);
    expect(table.count).toBe(1);
    const bytes = new DataView(table.bytes.buffer);
    expect(bytes.getFloat32(row * table.rowBytes, true)).toBe(4.5);
    expect(bytes.getFloat32(row * table.rowBytes + 4, true)).toBe(8.25);
    expect(bytes.getUint32(row * table.rowBytes + 8, true)).toBe(3);

    world.remove(eid, Optional);
    expect(table.rowIndex(eid)).toBe(row);
    expect(table.count).toBe(1);
    expect(bytes.getUint32(row * table.rowBytes + 8, true)).toBe(2);
    world.remove(eid, Flag);
    expect(bytes.getUint32(row * table.rowBytes + 8, true)).toBe(0);
    world.remove(eid, Core);
    expect(table.rowIndex(eid)).toBe(-1);
    expect(table.count).toBe(0);
});

const Bound = { x: f32, y: f32 };
const bound = subject("BoundTableProbe", [component("Bound", Bound)], (world) => {
    const table = world.table("bound-table-probe", d.struct({ x: d.f32, y: d.f32 }));
    table.bindComponent(Bound, { x: "x", y: "y" });
    return table;
});

test("component fields bulk-upload through a dense struct table and release their slots", async () => {
    const { world, table } = bound();

    const eid = world.create();
    world.add(eid, Bound);
    const columns = world.storage(Bound);
    columns.x.set(eid, 12.5);
    columns.y.set(eid, -4.25);
    expect(table.count).toBe(1);
    await stepAndValidate(world, "component-bound struct upload");
    const record = await probeBuffer(world, table.buffer, {
        size: table.rowBytes,
        label: "component-bound-table-proof",
    });
    const data = new DataView(record.bytes);
    expect(data.getFloat32(0, true)).toBe(12.5);
    expect(data.getFloat32(4, true)).toBe(-4.25);

    world.remove(eid, Bound);
    expect(table.count).toBe(0);
    world.add(eid, Bound);
    expect(table.count).toBe(1);
    columns.x.set(eid, 7.5);
    await stepAndValidate(world, "reused component-bound row upload");
    const reused = await probeBuffer(world, table.buffer, {
        size: table.rowBytes,
        label: "component-bound-table-reuse-proof",
    });
    expect(new DataView(reused.bytes).getFloat32(0, true)).toBe(7.5);
    world.destroy(eid);
    expect(table.count).toBe(0);
});

const tickUpload = subject("TickUploadProbe", [Bound], (world) => {
    const table = world.table("tick-upload", d.struct({ x: d.f32 }));
    table.bindComponent(Bound, { x: "x" });
    return table;
});

test("tick field writes survive until the next draw upload without advancing GPU frames", async () => {
    const { world, table } = tickUpload();
    const eid = world.create();
    world.add(eid, Bound);
    await stepAndValidate(world, "initial tick table upload");
    const frame = world.gpu.frame;
    const x = world.storage(Bound).x;
    const system = { group: "fixed" as const, update: () => x.set(eid, 42) };
    world.addSystem(system);
    world.tick();
    expect(world.gpu.frame).toBe(frame);
    world.removeSystem(system);
    await stepAndValidate(world, "tick table upload");
    const record = await probeBuffer(world, table.buffer, { size: table.rowBytes });
    expect(new DataView(record.bytes).getFloat32(0, true)).toBe(42);
});

const dense = subject("DenseTableProbe", [], (world) =>
    world.table("dense-table-probe", d.struct({ value: d.u32 })),
);

test("dense tables reuse free-list slots, lazily publish eid mappings, and expose active rows", async () => {
    const { world, table } = dense();

    let recordBinds = 0;
    let mapBinds = 0;
    let activeBinds = 0;
    expect(table.eidToRowBuffer).toBeUndefined();
    table.subscribe(() => recordBinds++);
    table.subscribeMap(() => mapBinds++);
    table.subscribeActiveRows(() => activeBinds++);
    const first = world.create();
    const second = world.create();
    const third = world.create();
    expect(mapBinds).toBe(1);
    const firstRow = table.acquire(first);
    const secondRow = table.acquire(second);
    expect(mapBinds).toBe(3);
    expect([firstRow, secondRow]).toEqual([0, 1]);
    expect(recordBinds).toBe(2);
    expect(activeBinds).toBe(2);
    const values = new Uint32Array(table.bytes.buffer);
    values[firstRow] = 111;
    values[secondRow] = 222;
    table.markRange(firstRow, 2);
    await stepAndValidate(world, "initial dense-table upload");
    expect(table.lastUploadPath).toBe("writeBuffer");

    table.release(first);
    const reusedRow = table.acquire(third);
    expect(reusedRow).toBe(firstRow);
    expect(table.rowIndex(first)).toBe(-1);
    expect(table.rowIndex(second)).toBe(secondRow);
    expect(table.rowIndex(third)).toBe(reusedRow);
    expect([recordBinds, mapBinds, activeBinds]).toEqual([2, 3, 2]);
    values[reusedRow] = 333;
    table.markRange(reusedRow, 1);
    await stepAndValidate(world, "dense-table free-list reuse");

    const map = await probeBuffer(world, table.eidToRowBuffer!, {
        offset: second * 4,
        size: 8,
        label: "dense-table-eid-map-proof",
    });
    expect(Array.from(new Uint32Array(map.bytes))).toEqual([secondRow + 1, reusedRow + 1]);
    const active = await probeBuffer(world, table.activeRowsBuffer!, {
        size: table.count * 8,
        label: "dense-table-active-rows-proof",
    });
    expect(Array.from(new Uint32Array(active.bytes))).toEqual([
        second,
        secondRow,
        third,
        reusedRow,
    ]);
    const data = await probeBuffer(world, table.buffer, {
        size: table.capacity * table.rowBytes,
        label: "dense-table-records-proof",
    });
    expect(Array.from(new Uint32Array(data.bytes))).toEqual([333, 222]);
});

const retainedUploads = subject("RetainedSubmissionUploads", [], (world) =>
    world.table("retained-submission-uploads", Record),
);
test("two in-flight submissions retain distinct upload ranges until their existing fences complete", async () => {
    const { world, table } = retainedUploads();
    table.reserveSlots((64 * 1024) / table.rowBytes);
    table.acquire(world.create());
    const device = world.gpu.device;
    const observations = [11, 22].map(() =>
        device.createBuffer({
            size: table.rowBytes,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        }),
    );
    for (const buffer of observations) world.own(buffer);
    const bytes = new DataView(table.bytes.buffer);
    let nextValue = 0;
    let nextObservation: GPUBuffer | undefined;
    world.addSystem({
        group: "draw",
        update(world) {
            bytes.setFloat32(0, nextValue, true);
            table.markRange(0, table.capacity);
            table.upload();
            if (nextObservation)
                world
                    .frameEncoder()!
                    .copyBufferToBuffer(table.buffer, 0, nextObservation, 0, table.rowBytes);
        },
    });
    const record = (value: number, observation?: GPUBuffer) => {
        nextValue = value;
        nextObservation = observation;
        world.step(0);
        nextObservation = undefined;
        return world.frameFence!;
    };
    const first = record(11, observations[0]);
    const second = record(22, observations[1]);
    await Promise.all([first, second]);
    for (let i = 0; i < observations.length; i++) {
        const observation = observations[i];
        await observation.mapAsync(GPUMapMode.READ);
        expect(new DataView(observation.getMappedRange()).getFloat32(0, true)).toBe([11, 22][i]);
        observation.unmap();
    }
    const own = world.own;
    const ownBound = own.bind(world);
    let allocations = 0;
    world.own = (resource) => {
        allocations++;
        ownBound(resource);
    };
    try {
        await record(33);
        expect(allocations).toBe(0);
    } finally {
        world.own = own;
    }
});

const steppedRecycling = subject("SteppedUploadRecycling", [], (world) =>
    world.table("stepped-upload-recycling", Record),
);
test("a stepped World reclaims frame staging on its own fence without runApp or manual sync", async () => {
    const { world, table } = steppedRecycling();
    table.reserveSlots((64 * 1024) / table.rowBytes);
    const bytes = new ArrayBuffer(64 * 1024);
    world.addSystem({
        group: "draw",
        update() {
            world.uploadGpuTable(table.buffer, 0, bytes, bytes.byteLength);
        },
    });
    world.step(0);
    (await world.frameFence) ?? Promise.resolve();
    const originalOwn = world.own;
    const own = originalOwn.bind(world);
    let allocations = 0;
    world.own = (resource) => {
        allocations++;
        own(resource);
    };
    try {
        for (let i = 0; i < 8; i++) {
            world.step(0);
            (await world.frameFence) ?? Promise.resolve();
        }
        expect(allocations).toBe(0);
    } finally {
        world.own = originalOwn;
    }
});

const recycledUploads = subject("RecycledUploads", [], (world) =>
    world.table("recycled-uploads", Record),
);
test("completed upload chunks recycle without allocating buffers and a single frame exceeding its budget refuses", async () => {
    const { world, table } = recycledUploads();
    table.acquire(world.create());
    const device = world.gpu.device;
    const bytes = new DataView(table.bytes.buffer);
    let value = 0;
    let exceedBudget = false;
    world.addSystem({
        group: "draw",
        update(world) {
            if (exceedBudget) {
                expect(() =>
                    world.uploadGpuTable(
                        table.buffer,
                        0,
                        new ArrayBuffer(0),
                        device.limits.maxBufferSize + 4,
                    ),
                ).toThrow("budget");
                return;
            }
            for (let i = 0; i < 3; i++) {
                bytes.setFloat32(0, ++value, true);
                table.markRange(0, 1);
                table.upload();
            }
        },
    });
    world.step(0);
    await world.frameFence!;
    const own = world.own;
    const ownBound = own.bind(world);
    let allocations = 0;
    world.own = (resource) => {
        allocations++;
        ownBound(resource);
    };
    try {
        for (let i = 0; i < 8; i++) {
            world.step(0);
            await world.frameFence!;
        }
        expect(allocations).toBe(0);
        exceedBudget = true;
        const before = world.gpu.fences.issued;
        world.step(0);
        expect(world.frameFence).toBeUndefined();
        expect(world.gpu.fences.issued).toBe(before);
        expect(allocations).toBe(0);
    } finally {
        world.own = own;
    }
});

for (const phase of ["fixed-growth", "draw"] as const) {
    const uploads = subject(`OrderedUploads-${phase}`, [], (world) =>
        world.table(`ordered-uploads-${phase}`, Record),
    );
    test(`${phase} uploads retain their own bytes across an intervening GPU copy`, async () => {
        const { world, table } = uploads();
        table.acquire(world.create());
        table.upload();
        const observation = world.gpu.device.createBuffer({
            size: table.rowBytes,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        });
        world.own(observation);
        const write = (value: number) => {
            new DataView(table.bytes.buffer).setFloat32(0, value, true);
            table.markRange(0, 1);
            table.upload();
        };
        if (phase === "fixed-growth")
            world.addSystem({
                group: "fixed",
                update() {
                    table.reserveSlots(table.capacity + 1);
                    write(11);
                },
            });
        world.addSystem({
            group: "draw",
            update(world) {
                if (phase === "draw") write(11);
                world
                    .frameEncoder()!
                    .copyBufferToBuffer(table.buffer, 0, observation, 0, table.rowBytes);
                write(22);
            },
        });
        world.step(1 / 60);
        await observation.mapAsync(GPUMapMode.READ);
        expect(new DataView(observation.getMappedRange()).getFloat32(0, true)).toBe(11);
        observation.unmap();
        const result = await probeBuffer(world, table.buffer, { size: table.rowBytes });
        expect(new DataView(result.bytes).getFloat32(0, true)).toBe(22);
    });
}

const steppedGrowth = subject("SteppedTableGrowth", [], (world) =>
    world.table("stepped-table-growth", Record),
);
test("a non-placement table submits pre-frame growth in queue order and preserves subsequent uploads", async () => {
    const { world, table } = steppedGrowth();
    const eid = world.create();
    table.acquire(eid);
    new DataView(table.bytes.buffer).setFloat32(0, 7, true);
    table.markRange(0, 1);
    table.upload();
    const initial = table.buffer;
    let submissions = 0;
    const queue = world.gpu.device.queue;
    const submit = queue.submit.bind(queue);
    const descriptor = Object.getOwnPropertyDescriptor(queue, "submit");
    Object.defineProperty(queue, "submit", {
        configurable: true,
        value: (buffers: GPUCommandBuffer[]) => {
            submissions++;
            submit(buffers);
        },
    });
    world.addSystem({
        group: "fixed",
        update() {
            table.reserveSlots(table.capacity + 1);
            expect(submissions).toBe(1);
            expect(world.owns(initial)).toBe(false);
            new DataView(table.bytes.buffer).setFloat32(0, 19, true);
            table.markRange(0, 1);
            table.upload();
        },
    });
    try {
        world.step(1 / 60);
        expect(submissions).toBe(1);
        const result = await probeBuffer(world, table.buffer, { size: table.rowBytes });
        expect(new DataView(result.bytes).getFloat32(0, true)).toBe(19);
        expect(world.owns(initial)).toBe(false);
    } finally {
        if (descriptor) Object.defineProperty(queue, "submit", descriptor);
        else Reflect.deleteProperty(queue, "submit");
    }
});

const growthAfterThrow = subject("GrowthAfterThrow", [], (world) =>
    world.table("growth-after-throw", Record),
);
test("a propagated draw throw submits only table-copy replay and retains grown contents", async () => {
    const { world, table } = growthAfterThrow();
    table.acquire(world.create());
    const device = world.gpu.device;
    const bytes = new DataView(table.bytes.buffer);
    bytes.setFloat32(0, 17, true);
    bytes.setUint32(4, 29, true);
    table.markRange(0, 1);
    table.upload();
    const cleared = device.createBuffer({
        size: 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    world.own(cleared);
    device.queue.writeBuffer(cleared, 0, new Uint32Array([53]));
    await device.queue.onSubmittedWorkDone();

    const initial = table.buffer;
    const queue = device.queue;
    const submit = queue.submit.bind(queue);
    const descriptor = Object.getOwnPropertyDescriptor(queue, "submit");
    let submissions = 0;
    Object.defineProperty(queue, "submit", {
        configurable: true,
        value: (buffers: GPUCommandBuffer[]) => {
            submissions++;
            submit(buffers);
        },
    });
    let fail = true;
    let uploadAgain = false;
    let allocations = 0;
    const own = world.own.bind(world);
    world.own = (resource) => {
        allocations++;
        own(resource);
    };
    const frame = world.gpu.frame;
    const issued = world.gpu.fences.issued;
    world.addSystem({
        group: "draw",
        update(world) {
            if (fail) {
                world.frameEncoder()!.clearBuffer(cleared);
                table.reserveSlots(table.capacity + 1);
                new DataView(table.bytes.buffer).setFloat32(table.rowBytes, 37, true);
                table.markRange(1, 1);
                table.upload();
                throw new Error("discard grown table frame");
            }
            if (uploadAgain) {
                new DataView(table.bytes.buffer).setFloat32(0, 41, true);
                table.markRange(0, 1);
                table.upload();
            } else {
                world.frameEncoder();
            }
        },
    });

    try {
        expect(() => world.step(0)).toThrow("discard grown table frame");
        expect(submissions).toBe(1);
        expect(world.frameFence).toBeDefined();
        expect(world.gpu.fences.issued).toBe(issued + 1);
        expect(world.gpu.frame).toBe(frame);
        expect(world.owns(initial)).toBe(false);
        await world.frameFence;
        const result = await probeBuffer(world, table.buffer, { size: table.rowBytes * 2 });
        const view = new DataView(result.bytes);
        expect(view.getFloat32(0, true)).toBe(17);
        expect(view.getUint32(4, true)).toBe(29);
        expect(view.getFloat32(table.rowBytes, true)).toBe(37);
        const clearResult = await probeBuffer(world, cleared);
        expect(new Uint32Array(clearResult.bytes)[0]).toBe(53);

        const replayAllocations = allocations;
        fail = false;
        uploadAgain = true;
        world.step(0);
        await world.frameFence;
        expect(allocations).toBe(replayAllocations);
        const reused = await probeBuffer(world, table.buffer, { size: table.rowBytes });
        expect(new DataView(reused.bytes).getFloat32(0, true)).toBe(41);
    } finally {
        if (descriptor) Object.defineProperty(queue, "submit", descriptor);
        else Reflect.deleteProperty(queue, "submit");
        world.own = own;
    }
});

const growth = subject("TableGrowthProbe", [], (world) =>
    world.table("table-growth-probe", Record),
);

test("table growth changes generation and refuses beyond the named device limit", async () => {
    const { app, table } = growth();

    let reboundBuffer: GPUBuffer | undefined;
    let reboundGeneration = 0;
    let binds = 0;
    table.subscribe((buffer, generation) => {
        reboundBuffer = buffer;
        reboundGeneration = generation;
        binds++;
    });
    const generation = table.generation;
    table.reserveSlots(table.capacity + 1);
    expect(table.generation).toBeGreaterThan(generation);
    expect(reboundGeneration).toBe(table.generation);
    expect(reboundBuffer).toBe(table.buffer);
    expect(binds).toBe(2);
    expect(table.buffer.size).toBe(table.capacity * d.sizeOf(Record));

    expect(() => table.reserveSlots(table.maxRows + 1)).toThrow(
        `maxStorageBufferBindingSize (${app.world.gpu.device.limits.maxStorageBufferBindingSize} bytes)`,
    );
});

const Changed = { sparse: f32, uploaded: f32 };
const changeMarks = subject("WorldChangeMarkProbe", [component("Changed", Changed)]);

test("frame change marks clear at the world upload point", async () => {
    const { world } = changeMarks();
    const eid = world.create();
    world.add(eid, Changed);
    const storage = world.storage(Changed);
    storage.sparse.set(eid, 1);
    storage.uploaded.set(eid, 2);

    world.step(0);
    expect(
        ["sparse", "uploaded"].map((name) =>
            Array.from(world.fieldStorage(Changed, name).dirty).some((word) => word !== 0),
        ),
    ).toEqual([false, false]);

    let writeAfterUpload = false;
    const lateWriter = {
        group: "draw" as const,
        update(current: World) {
            if (writeAfterUpload) current.storage(Changed).uploaded.set(eid, 9);
        },
    };
    world.addSystem(lateWriter);
    writeAfterUpload = true;
    world.step(0);
    expect(world.fieldStorage(Changed, "uploaded").dirty[0]).not.toBe(0);

    writeAfterUpload = false;
    world.step(0);
    expect(world.fieldStorage(Changed, "uploaded").dirty[0]).toBe(0);
});

const FastWord = { value: f32 };
const fastWord = subject("FastWordTableProbe", [component("FastWord", FastWord)], (world) => {
    const table = world.table("fast-word-table-probe", d.struct({ value: d.f32 }));
    table.bindComponent(FastWord, { value: "value" });
    return table;
});

test("bound table uploads a changed eid from a later dirty word", async () => {
    const { world, table } = fastWord();
    const eids = Array.from({ length: 40 }, () => world.create());
    for (const eid of eids) world.add(eid, FastWord);
    await stepAndValidate(world, "seed fast-word table rows");

    const eid = eids[eids.length - 1];
    const row = table.rowIndex(eid);
    expect(eid).toBeGreaterThanOrEqual(32);
    world.storage(FastWord).value.set(eid, 41.5);
    table.prepareUpload();
    expect(table.pendingUploadSize).toBe(table.rowBytes);
    table.upload();

    expect(table.lastUploadPath).toBe("writeBuffer");
    expect(table.lastUploadOffset).toBe(row * table.rowBytes);
    expect(new DataView(table.bytes.buffer).getFloat32(row * table.rowBytes, true)).toBe(41.5);
    const uploaded = await probeBuffer(world, table.buffer, {
        offset: row * table.rowBytes,
        size: table.rowBytes,
        label: "later-dirty-word-table-row",
    });
    expect(new DataView(uploaded.bytes).getFloat32(0, true)).toBe(41.5);
});

const PrimaryOwner = { value: f32 };
const SecondaryOwner = {};
const twoOwners = subject(
    "TwoOwnerFastPathTableProbe",
    [component("PrimaryOwner", PrimaryOwner), component("SecondaryOwner", SecondaryOwner)],
    (world) => {
        const table = world.table("two-owner-fast-path-table-probe", d.struct({ value: d.f32 }));
        table.bindComponent(PrimaryOwner, { value: "value" });
        table.bindMembership(SecondaryOwner);
        return table;
    },
);

test("bound table skips a marked field when another component owns the row", async () => {
    const { world, table } = twoOwners();
    const eid = world.create();
    world.add(eid, SecondaryOwner);
    const row = table.rowIndex(eid);
    expect(row).toBeGreaterThanOrEqual(0);
    expect(world.has(eid, PrimaryOwner)).toBe(false);
    await stepAndValidate(world, "seed secondary-owned row");

    const bytes = new DataView(table.bytes.buffer);
    const before = bytes.getFloat32(row * table.rowBytes, true);
    world.storage(PrimaryOwner).value.set(eid, 73.25);
    table.prepareUpload();
    expect(table.pendingUploadSize).toBe(0);
    table.upload();

    expect(bytes.getFloat32(row * table.rowBytes, true)).toBe(before);
    expect(table.lastUploadPath).toBe("none");
});

const InactiveOwner = { value: f32 };
const inactive = subject(
    "InactiveFastPathTableProbe",
    [component("InactiveOwner", InactiveOwner)],
    (world) => {
        const table = world.table("inactive-fast-path-table-probe", d.struct({ value: d.f32 }));
        table.bindComponent(InactiveOwner, { value: "value" });
        return table;
    },
);

test("bound table skips a marked field for an inactive row", async () => {
    const { world, table } = inactive();
    const eid = world.create();
    world.add(eid, InactiveOwner);
    const row = table.rowIndex(eid);
    await stepAndValidate(world, "seed row before deactivation");

    table.deactivate(eid);
    const bytes = new DataView(table.bytes.buffer);
    const before = bytes.getFloat32(row * table.rowBytes, true);
    world.storage(InactiveOwner).value.set(eid, 96.5);
    table.prepareUpload();
    expect(table.pendingUploadSize).toBe(0);
    table.upload();

    expect(bytes.getFloat32(row * table.rowBytes, true)).toBe(before);
    expect(table.lastUploadPath).toBe("none");
});

const SeedSource = { value: f32 };
const SeedOwner = {};
const SeedOther = {};
const seeded = subject(
    "SeededRowTableProbe",
    [
        component("SeedSource", SeedSource),
        component("SeedOwner", SeedOwner),
        component("SeedOther", SeedOther),
    ],
    (world) => {
        const table = world.table("seeded-row-table-probe", d.struct({ value: d.f32 }));
        table.bindFields(SeedSource, { value: "value" });
        table.bindMembership(SeedOwner);
        return table;
    },
);

test("a row acquired after its fields were written gathers them, visiting only that row", async () => {
    const { world, table } = seeded();
    for (let i = 0; i < 1000; i++) {
        const eid = world.create();
        world.add(eid, SeedSource, { value: i });
        world.add(eid, SeedOwner);
    }
    await stepAndValidate(world, "fill resident rows");
    const late = world.create();
    world.add(late, SeedSource, { value: 7.5 });
    await stepAndValidate(world, "clear the late entity's marks");

    world.add(late, SeedOwner);
    const has = world.has.bind(world);
    let visits = 0;
    world.has = (eid, component) => {
        visits++;
        return has(eid, component);
    };
    try {
        table.prepareUpload();
    } finally {
        delete (world as { has?: unknown }).has;
    }

    const row = table.rowIndex(late);
    expect(table.view.getFloat32(row * table.rowBytes, true)).toBe(7.5);
    expect(table.pendingUploadSize).toBe(table.rowBytes);
    expect(visits).toBeLessThan(10);
    table.upload();
});

const SeedPrimary = { value: f32 };
const SeedSecondary = {};
const seededOwners = subject(
    "SeededOwnerTableProbe",
    [component("SeedPrimary", SeedPrimary), component("SeedSecondary", SeedSecondary)],
    (world) => {
        const table = world.table("seeded-owner-table-probe", d.struct({ value: d.f32 }));
        table.bindComponent(SeedPrimary, { value: "value" });
        table.bindMembership(SeedSecondary);
        return table;
    },
);

test("a seeded row skips the fields of a row owner it does not hold", async () => {
    const { world, table } = seededOwners();
    const eid = world.create();
    world.storage(SeedPrimary).value.set(eid, 73.25);
    world.add(eid, SeedSecondary);
    table.prepareUpload();

    expect(table.view.getFloat32(table.rowIndex(eid) * table.rowBytes, true)).toBe(0);
    table.upload();
});

const SeedInactive = { value: f32 };
const seededInactive = subject(
    "SeededInactiveTableProbe",
    [component("SeedInactive", SeedInactive)],
    (world) => {
        const table = world.table("seeded-inactive-table-probe", d.struct({ value: d.f32 }));
        table.bindComponent(SeedInactive, { value: "value" });
        return table;
    },
);

test("a row deactivated before its seed fills on reactivation", async () => {
    const { world, table } = seededInactive();
    const eid = world.create();
    world.add(eid, SeedInactive, { value: 5 });
    table.deactivate(eid);
    await stepAndValidate(world, "upload with the seeded row inactive");
    const row = table.rowIndex(eid);
    expect(table.view.getFloat32(row * table.rowBytes, true)).toBe(0);

    table.activate(eid);
    table.prepareUpload();
    expect(table.view.getFloat32(row * table.rowBytes, true)).toBe(5);
    expect(table.pendingUploadSize).toBe(table.rowBytes);
    table.upload();
});

test("row churn without an upload keeps pending seeds within the table's rows", () => {
    const { world } = seeded();
    const table = world.table("seed-churn-unbound", d.struct({ value: d.f32 }));
    const gpuOnly = world.table("seed-churn-gpu-only", d.struct({ value: d.f32 }), {
        gpuOnly: true,
    });
    const bound = world.table("seed-churn-with-fields", d.struct({ value: d.f32 }));
    bound.bindFields(SeedSource, { value: "value" });
    const pending = (subject: ReturnType<World["table"]>) =>
        (subject as unknown as { _seedCount: number })._seedCount;
    for (let cycle = 0; cycle < 100; cycle++) {
        for (const subject of [table, gpuOnly, bound]) {
            subject.acquire(cycle % 3);
            subject.release(cycle % 3);
        }
    }
    expect(pending(table)).toBe(0);
    expect(pending(gpuOnly)).toBe(0);
    expect(pending(bound)).toBeLessThanOrEqual(bound.capacity);
    for (const subject of [table, gpuOnly, bound]) subject.dispose();
});

const SharedEarlier = { value: f32 };
const SharedLater = { value: f32 };
const sharedField = subject(
    "SharedFieldTableProbe",
    [component("SharedEarlier", SharedEarlier), component("SharedLater", SharedLater)],
    (world) => {
        const table = world.table("shared-field-table-probe", d.struct({ value: d.f32 }));
        table.bindComponent(SharedEarlier, { value: "value" });
        table.bindComponent(SharedLater, { value: "value" });
        return table;
    },
);

test("a field bound by two row owners takes the later one the entity holds", () => {
    const { world, table } = sharedField();
    const eid = world.create();
    const read = () => {
        world.step(0);
        return table.view.getFloat32(table.rowIndex(eid) * table.rowBytes, true);
    };
    world.add(eid, SharedEarlier, { value: 1 });
    world.add(eid, SharedLater, { value: 2 });
    const values = [read()];
    world.storage(SharedEarlier).value.set(eid, 3);
    values.push(read());
    world.storage(SharedLater).value.set(eid, 4);
    values.push(read());
    world.remove(eid, SharedLater);
    values.push(read());
    expect(values).toEqual([2, 2, 4, 3]);
});

function readRow(world: World, table: ReturnType<World["table"]>, eid: number): number {
    world.step(0);
    return table.view.getFloat32(table.rowIndex(eid) * table.rowBytes, true);
}

test("a reactivated row takes a field written while it was inactive", () => {
    const { world, table } = seededInactive();
    const eid = world.create();
    world.add(eid, SeedInactive, { value: 1 });
    const values = [readRow(world, table, eid)];
    table.deactivate(eid);
    world.storage(SeedInactive).value.set(eid, 9);
    readRow(world, table, eid);
    table.activate(eid);
    values.push(readRow(world, table, eid));
    expect(values).toEqual([1, 9]);
});

test("a reactivated row takes a shared field written while it was inactive", () => {
    const { world, table } = sharedField();
    const eid = world.create();
    world.add(eid, SharedEarlier, { value: 1 });
    world.add(eid, SharedLater, { value: 2 });
    const values = [readRow(world, table, eid)];
    table.deactivate(eid);
    world.storage(SharedLater).value.set(eid, 9);
    readRow(world, table, eid);
    table.activate(eid);
    values.push(readRow(world, table, eid));
    expect(values).toEqual([2, 9]);
});

const GatherValue = component("GatherValue", { value: f32 });
const GatherShadow = component("GatherShadow", { value: f32 });
const gathered = subject("GatherClockProbe", [GatherValue, GatherShadow]);

function gatherTable(world: World, name: string) {
    const table = world.table(name, d.struct({ value: d.f32 }));
    table.bindComponent(GatherValue, { value: "value" });
    return table;
}

function gatheredValue(table: ReturnType<World["table"]>, eid: number): number {
    return table.view.getFloat32(table.rowIndex(eid) * table.rowBytes, true);
}

test("a seeded gather advances the tick for a second write before marks clear", () => {
    const { world } = gathered();
    const table = gatherTable(world, "gather-second-write");
    const eid = world.create();
    world.add(eid, GatherValue, { value: 1 });
    const field = world.storage(GatherValue).value;
    table.upload();
    expect(gatheredValue(table, eid)).toBe(1);
    field.set(eid, 2);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(2);
});

test("a row observer's write during a seeded gather remains newer than its latch", () => {
    const { world } = gathered();
    const table = gatherTable(world, "gather-observer-write");
    const eid = world.create();
    world.add(eid, GatherValue, { value: 1 });
    let gathering = false;
    const target = table.rowIndex(eid);
    const stop = table.observeRows((row) => {
        if (gathering && row === target) world.storage(GatherValue).value.set(eid, 2);
    });
    try {
        gathering = true;
        table.upload();
    } finally {
        stop();
    }
    expect(gatheredValue(table, eid)).toBe(1);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(2);
});

test("preparation is included in this gather and newer than another table's earlier gather", () => {
    const { world } = gathered();
    const earlier = gatherTable(world, "gather-before-hook");
    const prepared = gatherTable(world, "gather-own-hook");
    const eid = world.create();
    world.add(eid, GatherValue, { value: 1 });
    earlier.upload();
    prepared.upload();
    const field = world.storage(GatherValue).value;
    prepared.setUploadPreparation(() => field.set(eid, 2));
    const latch = world.changeClock.tick;
    prepared.upload();
    expect(gatheredValue(prepared, eid)).toBe(2);
    expect(world.fieldStorage(GatherValue, "value").changeTick).toBe(latch);
    expect(gatheredValue(earlier, eid)).toBe(1);
    earlier.upload();
    expect(gatheredValue(earlier, eid)).toBe(2);
});

test("reactivation seeds a row whose write was consumed while inactive", () => {
    const { world } = gathered();
    const table = gatherTable(world, "gather-reactivate");
    const eid = world.create();
    world.add(eid, GatherValue, { value: 1 });
    table.upload();
    table.deactivate(eid);
    world.storage(GatherValue).value.set(eid, 9);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(1);
    table.activate(eid);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(9);
});

test("a newly membership-owned binding reseeds rows it no longer shadows", () => {
    const { world } = gathered();
    const table = gatherTable(world, "gather-unshadow");
    table.bindFields(GatherShadow, { value: "value" });
    const eid = world.create();
    world.add(eid, GatherValue, { value: 1 });
    world.storage(GatherShadow).value.set(eid, 2);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(2);
    world.storage(GatherValue).value.set(eid, 3);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(2);
    table.bindMembership(GatherShadow);
    table.upload();
    expect(gatheredValue(table, eid)).toBe(3);
});

test("a gather retries unread writes after a row observer throws", () => {
    const { world } = gathered();
    const table = gatherTable(world, "gather-retry");
    const first = world.create();
    const second = world.create();
    world.add(first, GatherValue, { value: 1 });
    world.add(second, GatherValue, { value: 2 });
    table.upload();

    const field = world.storage(GatherValue).value;
    field.set(first, 3);
    field.set(second, 4);
    const stop = table.observeRows(() => {
        throw new Error("interrupt gather");
    });
    try {
        expect(() => table.upload()).toThrow("interrupt gather");
    } finally {
        stop();
    }
    expect(gatheredValue(table, first)).toBe(3);
    expect(gatheredValue(table, second)).toBe(2);
    table.upload();
    expect(gatheredValue(table, second)).toBe(4);
});
