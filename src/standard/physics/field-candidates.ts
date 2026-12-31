import type { World } from "../../engine";

export interface FieldCandidates {
    eids: number[];
    /** Queue slot plus one; zero means absent. */
    positions: Uint32Array;
    fieldMarks: Uint32Array;
    count: number;
    tombstones: number;
    /** The change tick of this queue's last capture; later captures latch only words marked since. */
    lastRun: number;
}

export interface FieldCandidateBinding {
    index: number;
    dirty: ReturnType<World["fieldStorage"]>[];
}

export function createFieldCandidates(): FieldCandidates {
    return {
        eids: [],
        positions: new Uint32Array(16),
        fieldMarks: new Uint32Array(16),
        count: 0,
        tombstones: 0,
        lastRun: 0,
    };
}

function ensureCandidateCapacity(candidates: FieldCandidates, eid: number): void {
    if (eid < candidates.positions.length) return;
    let capacity = candidates.positions.length;
    while (capacity <= eid) capacity *= 2;
    const positions = new Uint32Array(capacity);
    positions.set(candidates.positions);
    candidates.positions = positions;
    const fieldMarks = new Uint32Array(capacity);
    fieldMarks.set(candidates.fieldMarks);
    candidates.fieldMarks = fieldMarks;
}

/** Removes a queued candidate and its field marks, leaving a tombstone in its slot. */
export function dropFieldCandidate(candidates: FieldCandidates, eid: number): void {
    const position = candidates.positions[eid] ?? 0;
    if (position === 0) return;
    candidates.eids[position - 1] = 0;
    candidates.positions[eid] = 0;
    candidates.fieldMarks[eid] = 0;
    candidates.tombstones++;
}

export function markFieldCandidate(
    candidates: FieldCandidates,
    eid: number,
    fieldIndex?: number,
): void {
    ensureCandidateCapacity(candidates, eid);
    if (candidates.positions[eid] === 0) {
        candidates.eids[candidates.count++] = eid;
        candidates.positions[eid] = candidates.count;
    }
    // Components wider than one mask word fall back to comparing every field, never alias a low bit.
    if (fieldIndex !== undefined)
        candidates.fieldMarks[eid] |= fieldIndex < 32 ? 1 << fieldIndex : 0xffffffff;
}

/** Moves a candidate to the queue's end without losing field marks; zero slots are tombstones. */
export function requeueFieldCandidate(candidates: FieldCandidates, eid: number): void {
    const position = candidates.positions[eid] ?? 0;
    if (position !== 0) {
        if (position === candidates.count) return;
        candidates.eids[position - 1] = 0;
        candidates.positions[eid] = 0;
        candidates.tombstones++;
    }
    markFieldCandidate(candidates, eid);
    // Charge each stable compaction to the tombstones accumulated since the last one.
    if (candidates.tombstones > candidates.count - candidates.tombstones) {
        let live = 0;
        for (let i = 0; i < candidates.count; i++) {
            const queued = candidates.eids[i];
            if (queued === 0) continue;
            candidates.eids[live++] = queued;
            candidates.positions[queued] = live;
        }
        candidates.count = live;
        candidates.tombstones = 0;
    }
}

// A capture's changed fields, their marks in the word it queues, and the eids any of them marked, zeroed
// again as it ends.
const changed: number[] = [];
const wordMarks: number[] = [];
let marked = new Uint32Array(64);

/** Queues each entity a field marked since the last capture, in eid order whichever field it was. */
export function captureFieldCandidate(
    world: World,
    candidates: FieldCandidates,
    binding: FieldCandidateBinding,
): void {
    const words = (world.entityHighWater + 31) >>> 5;
    const since = candidates.lastRun;
    candidates.lastRun = world.incrementChangeTick();
    const fields = binding.dirty;
    let count = 0;
    let first = words;
    let last = -1;
    for (let i = 0; i < fields.length; i++) {
        const field = fields[i];
        if (field.changeTick <= since) continue;
        changed[count++] = i;
        if (marked.length < words) marked = new Uint32Array(words * 2);
        const { dirty, changeTicks } = field;
        for (let word = 0; word < Math.min(dirty.length, words); word++) {
            if (changeTicks[word] <= since) continue;
            marked[word] |= dirty[word];
            if (word < first) first = word;
            if (word > last) last = word;
        }
    }
    for (let word = first; word <= last; word++) {
        let bits = marked[word];
        marked[word] = 0;
        if (bits === 0) continue;
        for (let i = 0; i < count; i++) {
            const field = fields[changed[i]];
            wordMarks[i] = field.changeTicks[word] > since ? field.dirty[word] : 0;
        }
        while (bits !== 0) {
            const low = bits & -bits;
            bits ^= low;
            const eid = (word << 5) | (31 - Math.clz32(low));
            for (let i = 0; i < count; i++)
                if ((wordMarks[i] & low) !== 0) markFieldCandidate(candidates, eid, changed[i]);
        }
    }
}

/** Puts the queue in eid order, dropping tombstones. A restore marks every field again, so which capture
 * queued an entity differs between a World and its replay; its eid does not. */
export function sortFieldCandidates(candidates: FieldCandidates): void {
    let last = 0;
    for (let i = 0; i < candidates.count; i++) {
        if (candidates.eids[i] > last) {
            last = candidates.eids[i];
            continue;
        }
        const live = candidates.eids.slice(0, candidates.count).filter((eid) => eid !== 0);
        live.sort((a, b) => a - b);
        for (let at = 0; at < live.length; at++) {
            candidates.eids[at] = live[at];
            candidates.positions[live[at]] = at + 1;
        }
        candidates.count = live.length;
        candidates.tombstones = 0;
        return;
    }
}

export function captureFieldCandidates(
    world: World,
    candidates: readonly FieldCandidates[],
    bindings: readonly FieldCandidateBinding[],
): void {
    for (let bindingIndex = 0; bindingIndex < bindings.length; bindingIndex++) {
        const binding = bindings[bindingIndex];
        const target = candidates[binding.index];
        if (target) captureFieldCandidate(world, target, binding);
    }
}

export function clearFieldCandidates(candidates: FieldCandidates): void {
    for (let i = 0; i < candidates.count; i++) {
        const eid = candidates.eids[i];
        candidates.positions[eid] = 0;
        candidates.fieldMarks[eid] = 0;
    }
    candidates.count = 0;
    candidates.tombstones = 0;
}
