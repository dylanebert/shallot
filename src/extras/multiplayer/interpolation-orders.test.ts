import { expect, test } from "bun:test";
import { readRenderGlobalTransform, VisualCorrection } from "../../core/rendering";
import { GlobalTransform } from "../../core/transform";
import { createApp, type EntityRef, Time } from "../../engine";
import { ClientInterpolation, InterpolationPlugin, InterpolationTarget } from ".";
import { seededRandom } from "./link";

interface Sample {
    tick: number;
    place: number[];
    turn: number[];
}

/** Plays one client's confirmed timeline through `steps` random confirmations, frames and switches, comparing each
 * drawn pose with the confirmed path at the delayed display tick. */
async function play(seed: number, steps: number) {
    const random = seededRandom(seed);
    const draw = (n: number) => Math.floor(random() * n);
    const log: string[] = [];
    const check = (what: string, got: unknown, want: unknown) => {
        if (!Bun.deepEquals(got, want))
            expect(got, `${what}; seed: ${seed}, after ${log.slice(-12).join(", ")}`).toEqual(want);
    };
    const near = (what: string, got: ArrayLike<number>, want: readonly number[]) => {
        if (!want.every((v, i) => Math.abs(v - got[i]!) < 1e-3))
            check(what, [...want.map((_, i) => got[i])], want);
    };

    const app = await createApp({ defaults: false, plugins: [InterpolationPlugin] });
    const world = app.world;
    const excluded = new Set<number>();
    const client = new ClientInterpolation(world, (eid) => excluded.has(eid));
    const pose = world.storage(GlobalTransform);
    const alive: number[] = [];
    /** Each interpolated entity's confirmed path, back to where it was last not interpolated. */
    const paths = new Map<EntityRef, Sample[]>();
    let tick = draw(4);
    let last = -1;
    let arrival = 0;
    /** The latest display tick yet drawn. Samples behind it are gone. */
    let reached = Number.NEGATIVE_INFINITY;

    const selected = (eid: number) =>
        !excluded.has(eid) &&
        world.has(eid, InterpolationTarget) &&
        world.storage(InterpolationTarget).enabled.get(eid) !== 0;

    function place(eid: number) {
        pose.translation.set(eid, draw(20) - 10, draw(20) - 10, draw(20) - 10);
        const turn = Array.from({ length: 4 }, () => random() - 0.5);
        const length = Math.hypot(...turn);
        pose.rotation.set(
            eid,
            ...(turn.map((v) => v / length) as [number, number, number, number]),
        );
        pose.scale.set(eid, 1 + draw(3), 1, 1);
    }

    function confirm() {
        const listed = alive.filter(() => draw(12) > 0);
        for (const eid of listed) if (draw(3)) place(eid);
        client.confirm(tick, listed);
        const sampled = new Set<EntityRef>();
        for (const eid of listed) {
            if (!selected(eid)) continue;
            const ref = world.ref(eid);
            sampled.add(ref);
            const { translation, rotation } = world.get(eid, GlobalTransform)!;
            paths.set(ref, [
                ...(paths.get(ref) ?? []),
                { tick, place: [...translation], turn: [...rotation] },
            ]);
        }
        for (const ref of paths.keys()) if (!sampled.has(ref)) paths.delete(ref);
        last = tick;
        arrival = world.time.elapsed;
        reached = Math.max(reached, tick - client.delay / Time.FIXED_DT);
        check("the delay is capped", client.delay <= 126 * Time.FIXED_DT, true);
        let refused = false;
        try {
            client.confirm(tick, []);
        } catch {
            refused = true;
        }
        check("a tick confirms once", refused, true);
        tick += draw(3) ? 1 : 1 + draw(6);
    }

    /** The confirmed path at a display tick, held at its ends. */
    function at(path: Sample[], target: number) {
        const next = path.findIndex((sample) => sample.tick > target);
        const b = path[next < 0 ? path.length - 1 : next]!;
        const a = path[next < 0 ? path.length - 1 : Math.max(0, next - 1)]!;
        const alpha = a === b ? 0 : (target - a.tick) / (b.tick - a.tick);
        const dot = a.turn.reduce((sum, v, i) => sum + v * b.turn[i]!, 0);
        const turn = a.turn.map(
            (v, i) => v * (1 - alpha) + b.turn[i]! * alpha * (dot < 0 ? -1 : 1),
        );
        const length = Math.hypot(...turn);
        return {
            place: a.place.map((v, i) => v + (b.place[i]! - v) * alpha),
            turn: turn.map((v) => v / length),
        };
    }

    /** The tangent of half the angle a visual offset turns an entity by, about z. */
    const turn = (eid: number) => {
        const [, , z, w] = world.get(eid, VisualCorrection)?.rotation ?? [0, 0, 0, 1];
        return z! / w!;
    };

    const out = new Float32Array(12);
    function frame(delta: number) {
        const errors = new Map(
            alive
                .filter((eid) => world.has(eid, VisualCorrection) && !paths.has(world.ref(eid)))
                .map((eid) => [eid, world.get(eid, VisualCorrection)!.translation]),
        );
        const turns = new Map([...errors.keys()].map((eid) => [eid, turn(eid)]));
        world.step(delta);
        const target = last + (world.time.elapsed - arrival - client.delay) / Time.FIXED_DT;
        for (const [ref] of paths) {
            const eid = world.resolve(ref);
            if (!eid || !selected(eid)) paths.delete(ref);
        }
        for (const eid of alive) {
            const path = paths.get(world.ref(eid));
            readRenderGlobalTransform(world, eid, out);
            check("scale is the latest confirmed", out[8], pose.scale.x.get(eid));
            if (path) {
                // A delay that grew can point behind what was already dropped, which only holds.
                if (target < reached) continue;
                const want = at(path, target);
                near("an entity is drawn on its confirmed path", out.subarray(0, 3), want.place);
                const dot = want.turn.reduce((sum, v, i) => sum + v * out[4 + i]!, 0);
                near("an entity is turned on its confirmed path", [Math.abs(dot)], [1]);
                continue;
            }
            const error = errors.get(eid);
            const turned = turns.get(eid) ?? 0;
            if (delta && turned)
                check("an error's turn shrinks", turn(eid) >= 0 && turn(eid) < turned, true);
            if (!world.has(eid, VisualCorrection))
                check("only a small turn is dropped", turned < 0.01, true);
            const left = world.get(eid, VisualCorrection)?.translation ?? [0, 0, 0];
            near(
                "an entity with no path decays its error",
                left,
                (error ?? [0, 0, 0]).map((v) => v * Math.exp(-20 * world.time.deltaTime)),
            );
        }
        reached = Math.max(reached, target);
    }

    try {
        for (let i = 0; i < steps; i++) {
            const op = draw(12);
            log.push(`${op}`);
            const eid = alive[draw(Math.max(1, alive.length))];
            if (op < 3) confirm();
            else if (op < 7) frame([0, 0.25, 1, 1.5, 3][draw(5)]! * Time.FIXED_DT);
            else if (op === 7 && alive.length < 5) {
                const next = world.create();
                world.add(next, GlobalTransform);
                if (draw(5)) world.add(next, InterpolationTarget);
                place(next);
                alive.push(next);
            } else if (eid === undefined) continue;
            else if (op === 8 && draw(2)) {
                world.destroy(eid);
                excluded.delete(eid);
                alive.splice(alive.indexOf(eid), 1);
            } else if (op === 9) {
                if (!excluded.delete(eid)) excluded.add(eid);
            } else if (op === 10 && world.has(eid, InterpolationTarget)) {
                const { enabled } = world.storage(InterpolationTarget);
                enabled.set(eid, enabled.get(eid) ? 0 : 1);
            } else if (op === 11 && !paths.has(world.ref(eid)) && !world.has(eid, VisualCorrection))
                world.add(eid, VisualCorrection, {
                    translation: [draw(5), -draw(5), 1],
                    // Each sign of a quaternion is the same turn, and decays the same way.
                    rotation: draw(2) ? [0, 0, 0.6, 0.8] : [0, 0, -0.6, -0.8],
                });
        }
    } finally {
        app.dispose();
    }
}

test("every order of confirmations, frames, switches and departures draws each entity on its confirmed path", async () => {
    for (let seed = 1; seed <= 40; seed++) await play(seed, 120);
});
