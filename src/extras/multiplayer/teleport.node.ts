import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { Body, BodyType, Shape } from "../../core/physics";
import {
    RenderTransformHistory,
    readRenderGlobalTransform,
    VisualCorrection,
} from "../../core/rendering";
import { GlobalTransform, Transform } from "../../core/transform";
import { createApp, Time, type World } from "../../engine";
import { setTransform } from "../../standard/physics";
import {
    ClientPrediction,
    markTeleported,
    PredictionMotion,
    PredictionPlugin,
    PredictionTarget,
    Replicate,
    ReplicationSender,
    seededLink,
    Teleported,
} from ".";

setDefaultTimeout(TIMEOUT.node);
const schema = [Transform, GlobalTransform, Body, Shape, PredictionMotion, Teleported];

function spawn(world: World, x: number) {
    const eid = world.create();
    world.add(eid, Transform, { translation: [x, 0, 0] });
    world.add(eid, Body, { type: BodyType.Dynamic, gravityScale: 0 });
    world.add(eid, Shape);
    world.add(eid, Teleported);
    return eid;
}

test.each([
    ["on-time teleport", 30, 0, undefined],
    ["lost teleport packet", 51, 1, undefined],
    ["matching owner prediction", 30, 0, 100],
    ["different destination at the same count", 30, 0, 50],
    ["rejected client-only teleport", 30, 0, 50],
    ["late joiner's first disclosure", 0, 0, undefined],
] as const)("rendered placement: %s", async (label, teleport, lost, predictedX) => {
    const predicts = predictedX !== undefined;
    const rejected = label === "rejected client-only teleport";
    const late = teleport === 0;
    const plugins = [PredictionPlugin];
    const authority = await createApp({ defaults: false, plugins });
    const client = await createApp({ defaults: false, plugins });
    try {
        const source = [spawn(authority.world, 0), spawn(authority.world, 10)];
        for (const eid of source) authority.world.add(eid, Replicate);
        const local = [spawn(client.world, 0), spawn(client.world, 10)];
        authority.world.tick();
        const moveAuthority = () => {
            for (const [i, eid] of source.entries()) {
                setTransform(authority.world, eid, [100 + i * 10, 0, 0], [0, 0, 0, 1]);
                markTeleported(authority.world, eid);
            }
        };
        if (late) {
            moveAuthority();
            for (let tick = 0; tick < 40; tick++) authority.world.tick();
            client.world.add(local[0]!, PredictionTarget);
        }
        client.world.tick();
        // Three fixed ticks each way: 100 ms round trip.
        const link = seededLink(812, { minDelay: 3, maxDelay: 3, loss: 0.02, duplication: 0 });
        const sender = new ReplicationSender(
            authority.world,
            schema,
            [new Map([[1, schema]])],
            1,
            link.a,
        );
        let predictedMoves = 0;
        const prediction = new ClientPrediction(
            client.world,
            schema,
            link.b,
            () => local[0],
            (world, tick) => {
                if (!predicts || tick !== teleport + 1) return;
                const eid = local[0]!;
                setTransform(world, eid, [predictedX, 0, 0], [0, 0, 0, 1]);
                markTeleported(world, eid);
                predictedMoves++;
            },
        );
        prediction.receiver.entities.set(1, local[0]!);
        prediction.receiver.entities.set(2, local[1]!);
        const pose = new Float32Array(12);
        let cutFrame: number | undefined;
        let predictedFrame: number | undefined;
        let priorOffset = 2;
        let rejectedX = predictedX ?? 0;
        let laterConfirmation = false;
        for (let frame = 1; frame <= 75; frame++) {
            link.advance(frame);
            if (frame === teleport && !rejected) moveAuthority();
            authority.world.tick();
            sender.record(authority.world.time.fixedTick);
            const dropped = link.counts.dropped;
            sender.flush();
            if (frame === teleport) expect(link.counts.dropped).toBe(dropped + lost);
            if (frame === 20)
                for (const eid of local) client.world.add(eid, RenderTransformHistory);
            const staleFrame = late ? 2 : predicts ? 20 : teleport - 1;
            const snappedFrame = predicts ? predictedFrame : cutFrame;
            if (frame === staleFrame || frame === (snappedFrame ?? Infinity) + 1)
                client.world.add(local[0]!, VisualCorrection, { translation: [0, 2, 0] });
            const previous = prediction.receiver.confirmed;
            client.world.step(Time.FIXED_DT);
            const confirmed = prediction.receiver.confirmed;
            const localMove = predicts && client.world.time.fixedTick > teleport;
            for (const [i, eid] of local.entries()) {
                readRenderGlobalTransform(client.world, eid, pose);
                if (rejected && i === 0 && confirmed > teleport) {
                    expect(client.world.get(eid, Teleported)?.count).toBe(0);
                    expect(client.world.get(eid, GlobalTransform)!.translation[0]).toBe(0);
                    if (cutFrame === undefined) expect(pose[0]).toBeGreaterThan(0);
                    expect(pose[0]).toBeLessThanOrEqual(rejectedX);
                    rejectedX = pose[0]!;
                } else {
                    const x =
                        confirmed > teleport && !rejected
                            ? 100
                            : i === 0 && localMove
                              ? predictedX!
                              : 0;
                    expect(
                        pose[0],
                        `frame ${frame}, confirmation ${confirmed}, body ${i}`,
                    ).toBeCloseTo(x + i * 10);
                }
                if (!rejected && cutFrame === undefined && confirmed > teleport)
                    expect(client.world.get(eid, Teleported)?.count).toBe(1);
                if (frame >= 20) expect(client.world.has(eid, RenderTransformHistory)).toBe(true);
                if (i === 0 && localMove && predictedFrame === undefined) {
                    expect(confirmed).toBeLessThanOrEqual(teleport);
                    expect(client.world.get(eid, Teleported)?.count).toBe(1);
                    expect(pose[1], "stale offset on the predicted teleport frame").toBe(0);
                }
                if (
                    i === 0 &&
                    predictedFrame !== undefined &&
                    cutFrame === undefined &&
                    (confirmed <= teleport || predictedX === 100 || rejected)
                ) {
                    // Both a replay of the move and its confirmation must leave a fresh
                    // correction in place, decaying normally rather than popping to zero.
                    expect(pose[1], `fresh offset on frame ${frame}`).toBeGreaterThan(0);
                    expect(pose[1]).toBeLessThan(priorOffset);
                    priorOffset = pose[1]!;
                } else if (confirmed > teleport && cutFrame === undefined) {
                    expect(pose[1]).toBe(0);
                }
                // Later confirmations must not replay the cut and delete a fresh correction.
                if (
                    i === 0 &&
                    !predicts &&
                    cutFrame !== undefined &&
                    !laterConfirmation &&
                    confirmed > previous
                ) {
                    expect(pose[1]).toBeGreaterThan(0);
                    laterConfirmation = true;
                }
            }
            if (localMove) predictedFrame ??= frame;
            if (confirmed > teleport) cutFrame ??= frame;
        }
        if (lost) expect(cutFrame).toBeGreaterThan(teleport + 3);
        else expect(cutFrame).toBe(late ? 4 : teleport + 3);
        if (predicts) {
            expect(predictedFrame).toBeLessThan(cutFrame!);
            if (predictedX === 100) expect(predictedMoves).toBeGreaterThan(1);
        } else expect(laterConfirmation).toBe(true);
        if (rejected) expect(rejectedX).toBeCloseTo(0);
    } finally {
        client.dispose();
        authority.dispose();
    }
});
