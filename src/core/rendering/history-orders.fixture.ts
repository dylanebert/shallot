import { expect } from "bun:test";
import { component, type createApp, type EntityRef, probeBuffer, Time } from "../../engine";
import { GlobalTransform, resetInterpolation } from "../transform";
import {
    globalTransformTable,
    observeRenderTransformHistory,
    RenderTransformHistory,
    readRenderGlobalTransform,
    retainRenderTransformHistory,
} from "./global-transform";
import { VisualCorrection } from "./visual-correction";

type App = Awaited<ReturnType<typeof createApp>>;

/** Translation, unit xyzw rotation and scale. */
type Pose = number[];

/** What a presentation reader keeps of one placement: the pose at the start and end of the last fixed tick. */
interface History {
    previous: Pose;
    current: Pose;
    /** The pose is drawn as it stands until the next tick: it was cut, written by a frame, or never sampled. */
    snapped: boolean;
}

interface Placement {
    eid: number;
    ref: EntityRef;
    pose?: Pose;
    marked: boolean;
    owned: boolean;
    leases: Set<object>;
    correction?: { move: number[]; turn: number[] };
    /** Present while a CPU reader is enrolled. */
    cpu?: History;
    /** The renderer keeps every placement. */
    gpu?: History;
}

/** A component whose holders own a history lease, as cameras and lights do. */
export const HistoryOwner = component("HistoryOwner", {});

export interface Paths {
    [path: string]: number;
}

const LANES = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10];

function multiply(a: readonly number[], b: readonly number[]): number[] {
    const [ax, ay, az, aw] = a as [number, number, number, number];
    const [bx, by, bz, bw] = b as [number, number, number, number];
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ];
}

function blend(from: Pose, to: Pose, alpha: number): Pose {
    const mixed = from.map((v, i) => v * (1 - alpha) + to[i]! * alpha);
    const near = [3, 4, 5, 6].reduce((sum, i) => sum + from[i]! * to[i]!, 0) < 0 ? -1 : 1;
    const turn = [3, 4, 5, 6].map((i) => near * from[i]! * (1 - alpha) + to[i]! * alpha);
    const length = Math.hypot(...turn);
    return [...mixed.slice(0, 3), ...turn.map((v) => v / length), ...mixed.slice(7)];
}

/**
 * Plays one World's placements through `steps` random spawns, writes, cuts, enrollments, ticks, frames, restores and
 * clock jumps, inside and outside its systems, comparing each rendered pose with the last fixed tick's two samples.
 * A World with a renderer also compares its GPU rows after each frame, some of which a system aborts.
 */
export async function playHistory(app: App, seed: number, steps: number, paths: Paths) {
    let state = seed + 1;
    const random = () => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
    const draw = (n: number) => Math.floor(random() * n);
    const world = app.world;
    const log: string[] = [];
    const did = (path: string, detail: string | number = "") => {
        paths[path] = (paths[path] ?? 0) + 1;
        log.push(`${path} ${detail}`);
    };
    const near = (what: string, got: ArrayLike<number>, want: readonly number[]) => {
        const lanes = LANES.map((lane) => got[lane]!);
        if (!want.every((v, i) => Math.abs(v - lanes[i]!) < 1e-3))
            expect(lanes, `${what}; seed: ${seed}, after ${log.slice(-16).join(", ")}`).toEqual([
                ...want,
            ]);
    };

    const table = world.gpuIfAvailable ? globalTransformTable(world) : undefined;
    observeRenderTransformHistory(world, HistoryOwner);
    const storage = world.storage(GlobalTransform);
    let placed: Placement[] = [];
    const handles: { release: () => void; owner: Placement; lease: object }[] = [];
    let saved: { image: ReturnType<typeof world.snapshot>; placed: Placement[] } | undefined;
    const out = new Float32Array(12);

    const enrolled = (p: Placement) => p.pose && (p.marked || p.owned || p.leases.size > 0);
    /** Samples start on enrollment and end with the last reader. */
    function enroll(p: Placement) {
        if (!enrolled(p)) p.cpu = undefined;
        else p.cpu ??= { previous: p.pose!, current: p.pose!, snapped: true };
    }
    function rendered(p: Placement, history: History | undefined): Pose {
        const pose =
            history && !history.snapped
                ? blend(history.previous, history.current, world.time.fixedAlpha)
                : p.pose!;
        if (!p.correction) return pose;
        return [
            ...pose.slice(0, 3).map((v, i) => v + p.correction!.move[i]!),
            ...multiply(p.correction.turn, pose.slice(3, 7)),
            ...pose.slice(7),
        ];
    }
    function snap(p: Placement) {
        if (p.cpu) p.cpu.snapped = true;
        if (p.gpu) p.gpu.snapped = true;
    }
    function turn(): number[] {
        const q = Array.from({ length: 4 }, () => random() - 0.5);
        const length = Math.hypot(...q);
        return q.map((v) => v / length);
    }
    let writes = 0;
    function write(p: Placement) {
        const place = [draw(400) / 8 - 25, draw(400) / 8 - 25, draw(400) / 8 - 25];
        const next = [...place, ...turn(), 1 + draw(8) / 4, 1 + draw(8) / 4, 1 + draw(8) / 4];
        // Half the writes move one lane of a placement, which still ends its interpolation. Its value is
        // new each time: a frame that puts a sampled pose back is not told from one that wrote nothing.
        const lane = [0, 1, 2, 7, 8, 9][draw(12)];
        p.pose = p.pose && lane !== undefined ? p.pose.with(lane, 1 + ++writes / 256) : next;
        storage.translation.set(p.eid, p.pose[0]!, p.pose[1]!, p.pose[2]!);
        storage.rotation.set(p.eid, p.pose[3]!, p.pose[4]!, p.pose[5]!, p.pose[6]!);
        storage.scale.set(p.eid, p.pose[7]!, p.pose[8]!, p.pose[9]!);
    }
    function place(p: Placement) {
        world.add(p.eid, GlobalTransform);
        write(p);
        p.gpu = { previous: p.pose!, current: p.pose!, snapped: true };
        enroll(p);
    }
    function displace(p: Placement) {
        p.pose = p.gpu = undefined;
        p.leases.clear();
        enroll(p);
    }
    function read(p: Placement) {
        const want = rendered(p, p.cpu);
        readRenderGlobalTransform(world, p.eid, out);
        near(`the rendered pose of ${p.eid}`, out, want);
        did(p.cpu && !p.cpu.snapped ? "read a blend" : "read a pose", p.eid);
        if (!enrolled(p)) {
            p.leases.add({});
            enroll(p);
        }
    }

    /** One change a producer or a reader makes. */
    function change(ticking: boolean) {
        const p = placed[draw(placed.length)];
        const kind = draw(14);
        if (!p || (kind === 0 && placed.length < 40)) {
            // A crowd outgrows the renderer's tables.
            const count = draw(8) ? 1 : 50;
            did(count > 1 ? "spawn a crowd" : "spawn");
            for (let n = 0; n < count; n++) {
                const eid = world.create();
                const next: Placement = {
                    eid,
                    ref: world.ref(eid),
                    marked: false,
                    owned: false,
                    leases: new Set(),
                };
                placed.push(next);
                if (draw(5)) place(next);
            }
        } else if (kind === 1) {
            if (draw(3)) return;
            did("destroy", p.eid);
            world.destroy(p.eid);
            displace(p);
            placed = placed.filter((other) => other !== p);
        } else if (!p.pose) {
            did("place", p.eid);
            place(p);
        } else if (kind === 2) {
            did("displace", p.eid);
            world.remove(p.eid, GlobalTransform);
            displace(p);
        } else if (kind === 3) {
            p.marked = !p.marked;
            did(p.marked ? "mark" : "unmark", p.eid);
            if (p.marked) world.add(p.eid, RenderTransformHistory);
            else world.remove(p.eid, RenderTransformHistory);
            enroll(p);
        } else if (kind === 4) {
            p.owned = !p.owned;
            did(p.owned ? "own" : "disown", p.eid);
            if (p.owned) world.add(p.eid, HistoryOwner);
            else world.remove(p.eid, HistoryOwner);
            enroll(p);
        } else if (kind === 5) {
            did("retain", p.eid);
            const lease = {};
            handles.push({ release: retainRenderTransformHistory(world, p.eid), owner: p, lease });
            p.leases.add(lease);
            enroll(p);
        } else if (kind === 6 && handles.length) {
            const { release, owner, lease } = handles.at(-1 - draw(Math.min(6, handles.length)))!;
            did(owner.leases.has(lease) ? "release" : "release again", owner.eid);
            release();
            owner.leases.delete(lease);
            enroll(owner);
        } else if (kind === 7) {
            did("cut", p.eid);
            resetInterpolation(world, p.eid);
            snap(p);
        } else if (kind === 8) {
            if (p.correction) {
                did("uncorrect", p.eid);
                world.remove(p.eid, VisualCorrection);
                p.correction = undefined;
            } else {
                did("correct", p.eid);
                p.correction = { move: [draw(9) - 4, draw(9) - 4, draw(9) - 4], turn: turn() };
                world.add(p.eid, VisualCorrection, {
                    translation: p.correction.move as [number, number, number],
                    rotation: p.correction.turn as [number, number, number, number],
                });
            }
        } else if (ticking) {
            did("tick write", p.eid);
            write(p);
        } else if (kind < 11) {
            did("frame write", p.eid);
            write(p);
            snap(p);
        } else read(p);
    }

    let drawn: { ref: EntityRef; eid: number; want: Pose }[] = [];
    let abort = false;
    world.addSystem(
        {
            group: "fixed",
            update() {
                did("tick", world.time.fixedTick);
                const histories = placed.flatMap((p) => [p.cpu, p.gpu].map((h) => [p, h] as const));
                for (const [p, history] of histories)
                    if (history) Object.assign(history, { previous: p.pose, snapped: false });
                for (let n = draw(6); n > 0; n--) change(true);
                for (const p of placed)
                    for (const history of [p.cpu, p.gpu]) if (history) history.current = p.pose!;
            },
        },
        "HistoryOrders",
    );
    world.addSystem({
        group: "simulation",
        update() {
            for (let n = draw(3); n > 0; n--) change(false);
            drawn = placed.flatMap((p) =>
                p.pose ? [{ ref: p.ref, eid: p.eid, want: rendered(p, p.gpu) }] : [],
            );
        },
    });
    world.addSystem({
        group: "draw",
        update() {
            for (let n = draw(3); n > 0; n--) change(false);
            // A cut made after the renderer took this frame's belongs to the next.
            const moving = placed.filter((p) => p.gpu && !p.gpu.snapped);
            const late = draw(2) ? undefined : moving[draw(moving.length)];
            if (late) {
                did("late cut", late.eid);
                resetInterpolation(world, late.eid);
                snap(late);
            }
            if (!abort) return;
            throw new Error("abort this draw");
        },
    });

    for (let step = 0; step < steps; step++) {
        const kind = draw(12);
        if (kind < 4) change(false);
        else if (kind === 4) world.tick();
        else if (kind === 5) {
            did("jump");
            world.jumpToTick(draw(500));
            placed.forEach(snap);
        } else if (kind === 6 && !saved) {
            did("snapshot");
            saved = {
                image: world.snapshot(),
                placed: placed.map((p) => ({ ...p, leases: new Set<object>() })),
            };
        } else if (kind === 7 && saved) {
            did("restore");
            world.restore(saved.image);
            const live = new Map(placed.map((p) => [p.eid, p]));
            placed = saved.placed.map((then) => {
                let p = live.get(then.eid);
                live.delete(then.eid);
                if (p && p.ref !== then.ref) {
                    // A restore announces no change of membership when one entity takes another's eid, so
                    // the requests on the placement pass to it. What presentation holds does not.
                    p.ref = then.ref;
                    p.marked = false;
                    p.correction = undefined;
                }
                p ??= { ...then, marked: false, correction: undefined, cpu: undefined };
                if (!then.pose) displace(p);
                else {
                    p.pose = then.pose;
                    p.gpu = { previous: p.pose, current: p.pose, snapped: true };
                    p.owned = then.owned;
                    enroll(p);
                    snap(p);
                }
                p.owned = then.owned;
                return p;
            });
            live.forEach(displace);
            // Read before anything else moves them, as the next frame would.
            for (const p of placed) if (p.cpu) read(p);
            if (draw(2)) saved = undefined;
        } else {
            abort = table !== undefined && draw(4) === 0;
            const delta = [0, 0.25, 0.5, 1, 1.5, 2.5][draw(6)]! * Time.FIXED_DT;
            did(abort ? "abort" : "step", delta / Time.FIXED_DT);
            if (abort) expect(() => world.step(delta)).toThrow("abort this draw");
            else {
                world.step(delta);
                // A frame no one read in must still leave each reader what it drew.
                if (draw(2)) for (const p of placed) if (p.cpu) read(p);
                if (!table || !world.gpu.frame) continue;
                const { bytes } = await probeBuffer(world, table.buffer, {
                    size: table.buffer.size,
                });
                const rows = new Float32Array(bytes);
                for (const { ref, eid, want } of drawn)
                    if (world.resolve(ref) && world.has(eid, GlobalTransform))
                        near(
                            `the GPU row of ${eid}`,
                            rows.subarray(table.rowIndex(eid) * 12, table.rowIndex(eid) * 12 + 12),
                            want,
                        );
            }
        }
    }
}
