import { VisualCorrection } from "../../core/rendering";
import { GlobalTransform, resetInterpolation } from "../../core/transform";
import { type ComponentRecord, component, type EntityRef, u32, type World } from "../../engine";
import type { ClientInterpolation } from "./interpolation";

/** Clients show the entity at its new place at once instead of sliding it there.
 * PredictionPlugin registers this count. Include it in the replication schema and
 * disclose it alongside placement; clients that do not receive it do not see the cut.
 * The count persists so a later image carries the teleport even if a packet is lost. */
export const Teleported = component("Teleported", { count: u32 });

/** Clients show the entity at its new place at once instead of sliding it there.
 * Call after moving it, in the same fixed tick, on the authority and in any game
 * code that predicts the move. This does not move the entity. Without Teleported
 * in the schema and the peer's disclosure rules, the peer gets no teleport signal. */
export function markTeleported(world: World, eid: number): void {
    if (!world.has(eid, Teleported)) world.add(eid, Teleported);
    const count = world.storage(Teleported).count;
    count.set(eid, (count.get(eid) + 1) >>> 0);
    resetInterpolation(world, eid);
    world.remove(eid, VisualCorrection);
}

type Placement = ComponentRecord<typeof GlobalTransform>;
/** @internal Speculative moves captured at the latest confirmation's restored tick. */
export type PredictedTeleports = ReadonlyMap<EntityRef, { count: number; pose: Placement }>;

/** @internal Tracks accepted teleport counts separately from rollback state. */
export class ClientTeleports {
    private _confirmed = new Map<number, number>();
    private _world: World;
    private _predicts: (eid: number) => boolean;
    readonly cuts = new Set<EntityRef>();

    constructor(world: World, predicts: (eid: number) => boolean) {
        this._world = world;
        this._predicts = predicts;
    }

    capture(entities: ReadonlyMap<number, number>): PredictedTeleports | undefined {
        const counts = this._world.storage(Teleported).count;
        let predicted: Map<EntityRef, { count: number; pose: Placement }> | undefined;
        for (const id of entities.keys()) {
            const eid = entities.get(id)!;
            if (!this._predicts(eid) || !this._world.has(eid, Teleported)) continue;
            const count = counts.get(eid);
            if (count === (this._confirmed.get(id) ?? 0)) continue;
            const pose = this._world.get(eid, GlobalTransform);
            if (pose) (predicted ??= new Map()).set(this._world.ref(eid), { count, pose });
        }
        return predicted;
    }

    confirm(
        entities: ReadonlyMap<number, number>,
        interpolation: ClientInterpolation,
        predicted?: PredictedTeleports,
    ): void {
        const confirmed = this._confirmed;
        for (const id of confirmed.keys()) if (!entities.has(id)) confirmed.delete(id);
        const counts = this._world.storage(Teleported).count;
        for (const id of entities.keys()) {
            const eid = entities.get(id)!;
            if (!this._world.has(eid, Teleported)) {
                confirmed.delete(id);
                continue;
            }
            const count = counts.get(eid);
            if (count === (confirmed.get(id) ?? 0)) continue;
            this.cuts.add(this._world.ref(eid));
            interpolation.discardSamples(eid);
            if (count) confirmed.set(id, count);
            else confirmed.delete(id);
        }
        // A burst can first disclose the count before its latest image. Only the latest
        // image has a prediction restored at the same tick to compare against.
        if (predicted)
            for (const ref of this.cuts) {
                const prior = predicted.get(ref);
                const eid = this._world.resolve(ref);
                if (
                    !prior ||
                    !eid ||
                    !this._predicts(eid) ||
                    !this._world.has(eid, Teleported) ||
                    counts.get(eid) !== prior.count
                )
                    continue;
                const pose = this._world.get(eid, GlobalTransform);
                if (pose && placementMatches(prior.pose, pose)) this.cuts.delete(ref);
            }
    }
}

function placementMatches(a: Placement, b: Placement): boolean {
    return (["translation", "rotation", "scale"] as const).every((field) =>
        a[field].every((value, i) => value === b[field][i]),
    );
}
