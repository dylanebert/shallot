import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { randomFrom } from "../../../scripts/random.fixture";
import { DiagnosticsStore } from "../../engine";
import { FrameTimings } from "./frames";
import { ProfilePlugin } from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = Number(process.env.RECORD_ORDERS ?? 10);
const FIRST = Number(process.env.RECORD_ORDERS_FROM ?? 1);
const config = { defaults: false, plugins: [ProfilePlugin] };
const apps = gpuApps(import.meta.path, [config, config]);

interface Request {
    bytes?: ArrayBuffer;
    settle?: (result: { bytes: ArrayBuffer }) => void;
}

test("GPU rows hold every sampled frame in order, however late its timestamps, and count the rest", () => {
    const { world } = apps()[0]!;
    if (!world.gpu.device.features.has("timestamp-query")) {
        expect(world.gpu.span!("a")).toBeUndefined();
        return;
    }
    const store = world.resource(DiagnosticsStore);
    const reference = new DiagnosticsStore();
    const want = new FrameTimings(reference);
    const clock = new Float64Array(1);
    // The warm frame and the next hold no spans.
    want.finish(clock);
    want.finish(clock);
    world.step(1 / 60);
    let time = store.get("fps")!.measurement()!.time;
    const { request } = world.readback;
    let pending: Request[] = [];
    // A request its order settles at once, where a promise would wait for a microtask.
    world.readback.request = () =>
        ({
            // biome-ignore lint/suspicious/noThenProperty: it stands in for a promise
            then(settle: Request["settle"]) {
                pending.at(-1)!.settle = settle;
            },
        }) as unknown as ReturnType<typeof request>;
    const counts = { unsampled: 0, overtaken: 0, empty: 0 };
    try {
        for (let seed = FIRST; seed < FIRST + SEEDS; seed++) {
            const draw = randomFrom(seed);
            let spans: [label: string, ms: number][] = [];
            const step = (delta: number) => {
                while (pending[0]?.bytes) pending.shift();
                clock[0] = time;
                if (spans.length && pending.length === 4) counts.unsampled++;
                else {
                    for (const [label, ms] of spans) want.add(`render/${label}/elapsed_gpu`, ms);
                    if (spans.length) {
                        want.add(
                            "frame/elapsed_gpu",
                            spans.reduce((sum, [, ms]) => sum + ms, 0),
                        );
                        pending.push({});
                    } else counts.empty++;
                    want.finish(clock);
                }
                world.step(delta);
                time += delta;
            };
            const settle = (request: Request, durations: number[]) => {
                const times = new BigUint64Array(durations.length * 2);
                let at = 7n;
                durations.forEach((ms, i) => {
                    times[i * 2] = at;
                    times[i * 2 + 1] = at += BigInt(ms) * 1_000_000n;
                    at += 5n;
                });
                if (pending.some((other) => other !== request && !other.bytes)) counts.overtaken++;
                request.bytes = times.buffer;
                request.settle!({ bytes: times.buffer });
            };
            const durations = new Map<Request, number[]>();
            const settleSome = (n: number) => {
                for (; n > 0; n--) {
                    const open = pending.filter((request) => !request.bytes);
                    if (!open.length) return;
                    const request = open[draw(open.length)]!;
                    settle(request, durations.get(request)!);
                }
            };
            for (let frame = 0; frame < 80; frame++) {
                const before = pending.at(-1);
                step([1 / 60, 1 / 144][draw(2)]!);
                const made = pending.at(-1);
                if (made && made !== before)
                    durations.set(
                        made,
                        spans.map(([, ms]) => ms),
                    );
                spans = Array.from({ length: draw(4) }, () => ["abc"[draw(3)]!, 1 + draw(6)]);
                for (const [label] of spans) world.gpu.span!(label);
                if (draw(3) === 0) settleSome(1 + draw(4));
            }
            const before = pending.at(-1);
            step(1 / 60);
            if (pending.at(-1) !== before)
                durations.set(
                    pending.at(-1)!,
                    spans.map(([, ms]) => ms),
                );
            spans = [];
            settleSome(4);
            step(1 / 60);
            for (const path of ["a", "b", "c"]
                .map((label) => `render/${label}/elapsed_gpu`)
                .concat("frame/elapsed_gpu")) {
                const got = store.get(path)!;
                const row = reference.get(path)!;
                expect([...got.measurements()], `${path}, seed ${seed}`).toEqual([
                    ...row.measurements(),
                ]);
                expect(got.smoothed()!).toBeCloseTo(row.smoothed()!, 9);
            }
            expect(store.get("render/gpu_unsampled_frames")!.value()).toBe(counts.unsampled);
        }
    } finally {
        world.readback.request = request;
        pending = [];
    }
    for (const [path, count] of Object.entries(counts)) expect(count, path).toBeGreaterThan(0);
});

test("memory totals and rows count the buffers and textures now alive", () => {
    const { world } = apps()[1]!;
    const { device } = world.gpu;
    const store = world.resource(DiagnosticsStore);
    const total = (kind: string) => store.get(`memory/${kind}Bytes`)?.value() ?? 0;
    const rows = () =>
        [...store.iter()].filter(({ path }) => path.path.startsWith("memory/allocations/")).length;
    const base = { buffer: total("buffer"), texture: total("texture"), rows: rows() };
    for (let seed = FIRST; seed < FIRST + SEEDS; seed++) {
        const draw = randomFrom(seed);
        let live: { made: { destroy(): void }; kind: "buffer" | "texture"; bytes: number }[] = [];
        for (let step = 0; step < 60; step++) {
            const action = draw(5);
            const label = ["", "a/b", "#1"][draw(3)]!;
            const size = 1 + draw(8);
            if (action < 2)
                live.push({
                    made: device.createBuffer({
                        label,
                        size: size * 4,
                        usage: GPUBufferUsage.COPY_DST,
                    }),
                    kind: "buffer",
                    bytes: size * 4,
                });
            else if (action === 2)
                live.push({
                    made: device.createTexture({
                        label,
                        size: [size, 2],
                        format: "rg8unorm",
                        usage: GPUTextureUsage.COPY_DST,
                    }),
                    kind: "texture",
                    bytes: size * 4,
                });
            else if (live.length) {
                const entry = live[draw(live.length)]!;
                entry.made.destroy();
                if (draw(2)) entry.made.destroy();
                live = live.filter((other) => other !== entry);
            }
            const sum = (kind: string) =>
                live.filter((entry) => entry.kind === kind).reduce((n, { bytes }) => n + bytes, 0);
            expect(
                [
                    total("buffer") - base.buffer,
                    total("texture") - base.texture,
                    rows() - base.rows,
                ],
                `seed ${seed}, step ${step}`,
            ).toEqual([sum("buffer"), sum("texture"), live.length]);
        }
        for (const { made } of live) made.destroy();
    }
});
