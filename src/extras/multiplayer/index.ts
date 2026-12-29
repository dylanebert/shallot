import {
    type Component,
    component,
    type EntityRef,
    entity,
    type FieldType,
    type Plugin,
    type TypedArray,
    u32,
    type World,
} from "../../engine";
import { encodeText, fields, readText, writeText } from "../../engine/ecs";
import { reportStartup } from "../../engine/runtime";

export {
    type ClientId,
    ClientOf,
    client,
    type Game,
    local,
    type PlayerId,
    RoomBot,
    RoomLeader,
    ServerSession,
    server,
    type ThinClient,
} from "./game";
export { ClientInterpolation, InterpolationPlugin, InterpolationTarget } from "./interpolation";
export { type Connection, type LinkFaults, MAX_MESSAGE_BYTES, seededLink } from "./link";
export {
    ClientPrediction,
    contactOutputKey,
    FixedOutputs,
    PredictionMotion,
    PredictionPlugin,
    PredictionTarget,
} from "./prediction";
export {
    type RecordingCall,
    type RecordingOptions,
    replaySession,
    type SessionRecording,
    sessionRecording,
} from "./recording";
export { RoomBots, RoomModeration } from "./room-host";
export {
    ROOM_AUTH_REFUSED_CLOSE_CODE,
    ROOMS_LIST_HEADER,
    ROOMS_LIST_VERSION,
    SERVER_FULL_CLOSE_CODE,
} from "./room-protocol";
export type { ServerMessage } from "./server-message";
export { markTeleported, Teleported } from "./teleport";
export { LEAVE_CLOSE_CODE, WebSocketConnection } from "./websocket";

import { requireCanonical } from "./canonical";
import { diagnosticKind, networkDiagnostics } from "./diagnostics";
import {
    type AcceptedIntent,
    decodeAccepted,
    encodeIntent,
    IntentMessageKind,
    validateAccepted,
} from "./intent";
import type { Connection } from "./link";
import { failServerConnection, serverConnectionFailed } from "./link";
import { PredictionRecording } from "./recording-hooks";
import { decodeOneOffMessage, type ServerMessage, ServerMessageKind } from "./server-message";

export {
    type AcceptedIntent,
    type InputRecord,
    IntentMessageKind,
    IntentReceiver,
    type IntentRecord,
    IntentSender,
    type OperationRecord,
    type TickInput,
} from "./intent";

/** Selects a disclosure rule. Only entities holding this component can be sent. */
export const Replicate = component("Replicate", { rule: u32 });
/** Registers replication disclosure. Sessions record end-local diagnostics in DiagnosticsStore.
 * Client paths use network/ and are removed when the transport closes; a replacement upstream
 * starts fresh histories and counters. Server paths use network/connections/<server-eid>/ and
 * disappear on leave. bytes_sent/bytes_received (B) and messages_sent/messages_received (counts) are
 * cumulative payload counters, including ping/pong, retries and received duplicates, before
 * transport framing and compression. Derive rates from their timed histories, not from smoothed
 * counter values.
 * round_trip (ms) is ping send-to-pong receipt minus the remote receipt-to-reply hold time;
 * transport receipt timestamps exclude local drain scheduling. Pings run every 100 ms when
 * polled, including idle and thin clients. No RTT sample exists until a matching pong arrives.
 * time_since_receive (ms) ages from transport receipt, or session observation start before any
 * receipt. confirmed_tick_lag (ticks) is latest sent minus acknowledged on the server, newest
 * received minus contiguous confirmed on the client; it cannot observe an unseen server tick.
 * network/peer_count counts admitted server connections. Prediction adds client-only
 * network/replayed_ticks (cumulative ticks actually replayed), network/correction_translation
 * (world units) and network/correction_rotation (rad): the largest incremental visual correction
 * across predicted entities in each reconciliation, translation length and shortest rotation angle.
 * Histories and smoothing use Diagnostic defaults. No overlay or ProfilePlugin is required.
 */
export const MultiplayerPlugin: Plugin = { name: "Multiplayer", components: [Replicate] };

/** Rules are indexed by Replicate.rule; an absent recipient receives nothing. */
export type ReplicationRules = readonly ReadonlyMap<number, readonly Component[]>[];
/** Both ends must use the same ordered component schemas and engine version. */
export type ReplicationSchema = readonly Component[];
type ReplicatedValue = number | string;
export type ReplicatedRows = Map<number, Map<number, ReplicatedValue[]>>;
interface Version {
    tick: number;
    rows: ReplicatedRows;
}
interface Packet extends Version {
    commandAge?: number;
    base: number;
    /** Tick of the frame sent before this one; an image's own tick. */
    previous: number;
    image: boolean;
    intents: readonly AcceptedIntent[];
}

/** Little-endian u32 replication kinds. flush returns other kinds unchanged for routing.
 * An Acknowledgement carries the confirmed tick, then a u32 whose bit i reports that the
 * receiver holds tick confirmed + 1 + i. */
export const ReplicationMessageKind = { Image: 1, Frame: 2, Acknowledgement: 3 } as const;

/** @internal The two u32 payload words have no alternate encoding. */
export function encodeAcknowledgement(tick: number, held: number): Uint8Array {
    const bytes = new Uint8Array(12);
    const view = new DataView(bytes.buffer);
    view.setUint32(0, ReplicationMessageKind.Acknowledgement, true);
    view.setUint32(4, tick, true);
    view.setUint32(8, held, true);
    return bytes;
}

function wireLanes(field: FieldType): number {
    return field.byteCapacity === undefined ? (field.components ?? field.lanes) : 1;
}

function layout(schema: ReplicationSchema) {
    return schema.map((c) =>
        fields(c).flatMap(({ field }) =>
            Array<FieldType>(wireLanes(field)).fill(field === entity ? u32 : field),
        ),
    );
}

function writeField(view: DataView, offset: number, field: FieldType, value: number) {
    const raw = field.encode ? field.encode(value) : value;
    switch (field.ctor) {
        case Float32Array:
            view.setFloat32(offset, raw, true);
            break;
        case Float64Array:
            view.setFloat64(offset, raw, true);
            break;
        case Int32Array:
            view.setInt32(offset, raw, true);
            break;
        case Uint32Array:
            view.setUint32(offset, raw, true);
            break;
        case Uint16Array:
            view.setUint16(offset, raw, true);
            break;
        case Uint8Array:
            view.setUint8(offset, raw);
            break;
    }
}

function readField(view: DataView, offset: number, field: FieldType): number {
    let raw: number;
    switch (field.ctor) {
        case Float32Array:
            raw = view.getFloat32(offset, true);
            break;
        case Float64Array:
            raw = view.getFloat64(offset, true);
            break;
        case Int32Array:
            raw = view.getInt32(offset, true);
            break;
        case Uint32Array:
            raw = view.getUint32(offset, true);
            break;
        case Uint16Array:
            raw = view.getUint16(offset, true);
            break;
        case Uint8Array:
            raw = view.getUint8(offset);
            break;
        default:
            throw new Error("Unsupported replicated field type");
    }
    return field.decode ? field.decode(raw) : raw;
}

/** The declared fields one World stores for a component, in wire order. A plain field's stored
 * lanes are its values. */
type Columns = readonly {
    column: ReturnType<World["fieldStorage"]>;
    field: FieldType;
    lanes: number;
    plain: boolean;
}[];

/** One component's lanes that differ from previous, or undefined when none do; all of them
 * without previous. */
function changedLanes(
    columns: Columns,
    eid: number,
    ids: ReadonlyMap<number, number>,
    previous: readonly ReplicatedValue[] | null | undefined,
): ReplicatedValue[] | undefined {
    let changed: ReplicatedValue[] | undefined = previous ? undefined : [];
    let offset = 0;
    for (const { column, field, lanes, plain } of columns) {
        const array = column.column;
        const at = eid * field.lanes;
        for (let lane = 0; lane < lanes; lane++, offset++) {
            let value: ReplicatedValue;
            if (plain) value = array[at + lane] ?? 0;
            else if (field.byteCapacity !== undefined) value = column.getText(eid);
            else {
                value = column.get(eid, lane);
                if (field === entity) value = ids.get(value) ?? 0;
            }
            if (previous && Object.is(value, previous[offset])) continue;
            changed ??= [];
            changed[offset] = value;
        }
    }
    return changed;
}

/** Captures the declared fields that differ from base, or all of them without one; references
 * outside the recipient's disclosure become null. */
function capture(
    world: World,
    indices: ReadonlyMap<Component, number>,
    columns: Columns[],
    rules: ReplicationRules,
    recipient: number,
    identities: Map<EntityRef, number>,
    next: { value: number },
    base: ReplicatedRows | undefined,
): Changes<ReplicatedValue> {
    const selected = new Map<number, readonly Component[]>();
    const ids = new Map<number, number>();
    const policy = world.storage(Replicate);
    for (const eid of world.query([Replicate])) {
        const components = rules[policy.rule.get(eid)]?.get(recipient);
        if (!components) continue;
        const ref = world.ref(eid);
        let id = identities.get(ref);
        if (id === undefined) {
            id = next.value++;
            identities.set(ref, id);
        }
        ids.set(eid, id);
        selected.set(eid, components);
    }
    const changes: Changes<ReplicatedValue> = new Map();
    const held = new Set<number>();
    let kept = 0;
    for (const [eid, components] of selected) {
        const id = ids.get(eid)!;
        const before = base?.get(id);
        if (before) kept++;
        let row: Map<number, ReplicatedValue[] | null> | undefined;
        held.clear();
        for (const c of components) {
            const index = indices.get(c);
            if (index === undefined)
                throw new Error("Disclosure component missing from replication schema");
            if (!world.has(eid, c)) continue;
            held.add(index);
            const previous = before?.get(index);
            columns[index] ??= fields(c).map(({ name, field }) => ({
                column: world.fieldStorage(c, name),
                field,
                lanes: wireLanes(field),
                plain: !field.decode && field.byteCapacity === undefined && field !== entity,
            }));
            const lanes = changedLanes(columns[index]!, eid, ids, previous);
            if (lanes) {
                row ??= new Map();
                row.set(index, lanes);
            }
        }
        for (const index of before?.keys() ?? [])
            if (!held.has(index)) {
                row ??= new Map();
                row.set(index, null);
            }
        if (row || !before) changes.set(id, row ?? new Map());
    }
    if (base && kept < base.size) {
        const present = new Set(ids.values());
        for (const id of base.keys()) if (!present.has(id)) changes.set(id, null);
    }
    return changes;
}

// An entity record with this component count removes the entity from the baseline.
const Removed = 0xffffffff;
// A component record is its schema index, then one bit per lane, set when the lane's value
// follows. This bit on the index instead removes the component, and no lane bits follow.
const RemovedComponent = 0x80000000;

type Changes<T> = Map<number, Map<number, T[] | null> | null>;
type WireFrame = Omit<Packet, "rows"> & { changes: Changes<ReplicatedValue> };
/** Lanes are the byte offsets of their encoded values in source. */
type DecodedFrame = Omit<Packet, "rows"> & { changes: Changes<number>; source: DataView };

/** Bytes a lane's encoded value takes at offset in source. */
function encodedSize(source: DataView, offset: number, field: FieldType): number {
    return field.byteCapacity === undefined
        ? field.ctor.BYTES_PER_ELEMENT
        : 2 + source.getUint16(offset, true);
}

/** @internal Encode a sparse delta in schema-lane order. A decoded frame's values are copied from
 * its source, keeping bits a conversion could lose. */
export function encodeFrame(packet: WireFrame | DecodedFrame, types: FieldType[][]): Uint8Array {
    const source = "source" in packet ? packet.source : undefined;
    const words: number[] = [
        packet.image ? ReplicationMessageKind.Image : ReplicationMessageKind.Frame,
        packet.tick,
        packet.image ? packet.tick : packet.base,
        packet.changes.size,
        packet.commandAge === undefined ? 0x80000000 : Math.round(packet.commandAge * 256),
        packet.image ? packet.tick : packet.previous,
    ];
    const values: (number | Uint8Array)[] = [];
    const valueTypes: FieldType[] = [];
    let valueBytes = 0;
    for (const [id, row] of packet.changes) {
        if (!row && packet.image) throw new Error("An image cannot remove an entity");
        words.push(id, row?.size ?? Removed);
        if (!row) continue;
        for (const [c, lanes] of row) {
            const fields = types[c]!;
            if (lanes === null) {
                if (packet.image) throw new Error("An image cannot remove a component");
                words.push(c + RemovedComponent);
                continue;
            }
            words.push(c);
            const maskOffset = words.length;
            for (let i = 0; i < fields.length; i += 32) words.push(0);
            let count = 0;
            for (let i = 0; i < lanes.length; i++) {
                const lane = lanes[i];
                if (lane === undefined) continue;
                count++;
                words[maskOffset + (i >>> 5)]! |= 1 << (i & 31);
                const field = fields[i]!;
                valueTypes.push(field);
                if (typeof lane === "string") {
                    const text = encodeText(lane, field.byteCapacity!);
                    const bytes = new Uint8Array(2 + text.length);
                    writeText(new DataView(bytes.buffer), 0, text);
                    values.push(bytes);
                    valueBytes += bytes.length;
                } else {
                    values.push(lane);
                    valueBytes += source
                        ? encodedSize(source, lane, field)
                        : field.ctor.BYTES_PER_ELEMENT;
                }
            }
            if (packet.image ? count !== fields.length : !count && fields.length)
                throw new Error("Incomplete replication fields");
        }
    }
    const intents = packet.intents.length
        ? encodeIntent(IntentMessageKind.Accepted, packet.intents)
        : new Uint8Array();
    const bytes = new Uint8Array(4 + words.length * 4 + valueBytes + intents.length);
    const view = new DataView(bytes.buffer);
    view.setUint32(0, words[0]!, true);
    view.setUint32(4, words.length, true);
    for (let i = 1; i < words.length; i++) view.setUint32(4 + i * 4, words[i]!, true);
    let offset = 4 + words.length * 4;
    for (let i = 0; i < values.length; i++) {
        const lane = values[i]!;
        const field = valueTypes[i]!;
        if (typeof lane !== "number") {
            bytes.set(lane, offset);
            offset += lane.length;
        } else if (source) {
            const end = lane + encodedSize(source, lane, field);
            for (let from = lane; from < end; from++) bytes[offset++] = source.getUint8(from);
        } else {
            writeField(view, offset, field, lane);
            offset += field.ctor.BYTES_PER_ELEMENT;
        }
    }
    bytes.set(intents, offset);
    return bytes;
}

/** Decode independently of the baseline: an early or out-of-order frame must already be valid. */
function decodeFrame(bytes: Uint8Array, types: FieldType[][]): DecodedFrame {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const kind = view.getUint32(0, true);
    const count = view.getUint32(4, true);
    let offset = 8;
    let valueOffset = 4 + count * 4;
    const word = () => {
        const v = view.getUint32(offset, true);
        offset += 4;
        return v;
    };
    const tick = word(),
        base = word(),
        entities = word();
    const age = word();
    const previous = word();
    const commandAge = age === 0x80000000 ? undefined : (age | 0) / 256;
    if (kind !== ReplicationMessageKind.Image && kind !== ReplicationMessageKind.Frame)
        throw new Error("Invalid replication packet");
    if (kind === ReplicationMessageKind.Frame && (base > previous || previous >= tick))
        throw new Error("Replication baseline and previous frame must precede their frame");
    const updates: Changes<number> = new Map();
    for (let e = 0; e < entities; e++) {
        const id = word(),
            components = word();
        if (components === Removed) {
            updates.set(id, null);
            continue;
        }
        const row = new Map<number, number[] | null>();
        for (let c = 0; c < components; c++) {
            const record = word();
            const index = record & ~RemovedComponent;
            const componentTypes = types[index];
            if (componentTypes === undefined) throw new Error("Unknown replicated component");
            if (record >= RemovedComponent) {
                row.set(index, null);
                continue;
            }
            const values: number[] = [];
            let mask = 0;
            for (let lane = 0; lane < componentTypes.length; lane++) {
                if (lane % 32 === 0) mask = word();
                if (!((mask >>> (lane & 31)) & 1)) continue;
                const field = componentTypes[lane]!;
                values[lane] = valueOffset;
                if (field.byteCapacity === undefined) {
                    valueOffset += field.ctor.BYTES_PER_ELEMENT;
                    if (valueOffset > bytes.length) throw new Error("Truncated replication field");
                } else {
                    readText(view, valueOffset, field.byteCapacity);
                    valueOffset += 2 + view.getUint16(valueOffset, true);
                }
            }
            row.set(index, values);
        }
        updates.set(id, row);
    }
    if (offset !== 4 + count * 4 || valueOffset > bytes.length)
        throw new Error("Invalid replication size");
    const intents =
        valueOffset < bytes.length ? decodeAccepted(bytes.subarray(valueOffset)).records : [];
    return {
        tick,
        base,
        previous,
        changes: updates,
        source: view,
        intents,
        commandAge,
        image: kind === ReplicationMessageKind.Image,
    };
}

function applyFrame(
    frame: DecodedFrame,
    baseline: ReplicatedRows | undefined,
    types: FieldType[][],
): ReplicatedRows {
    const rows: ReplicatedRows = new Map(baseline);
    for (const [id, updates] of frame.changes) {
        if (updates === null) {
            rows.delete(id);
            continue;
        }
        const previous = baseline?.get(id);
        const row = new Map(previous);
        for (const [index, changes] of updates) {
            if (changes === null) {
                row.delete(index);
                continue;
            }
            const fields = types[index]!;
            const values =
                previous?.get(index)?.slice() ??
                fields.map((field) => (field.byteCapacity === undefined ? 0 : ""));
            for (let lane = 0; lane < changes.length; lane++) {
                const offset = changes[lane];
                if (offset === undefined) continue;
                const field = fields[lane]!;
                values[lane] =
                    field.byteCapacity === undefined
                        ? readField(frame.source, offset, field)
                        : readText(frame.source, offset, field.byteCapacity);
            }
            row.set(index, values);
        }
        rows.set(id, row);
    }
    return rows;
}

/** @internal Fully validate a server message before queueing or routing it. */
export function decodeServerMessage(
    bytes: Uint8Array,
    types: FieldType[][],
): DecodedFrame | ServerMessage | undefined {
    if (diagnosticKind(bytes)) return;
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const kind = view.getUint32(0, true);
    if (kind === ServerMessageKind) return decodeOneOffMessage(bytes, view);
    if (kind === ReplicationMessageKind.Image || kind === ReplicationMessageKind.Frame) {
        const frame = decodeFrame(bytes, types);
        requireCanonical(bytes, encodeFrame(frame, types));
        return frame;
    }
    validateAccepted(bytes);
}

/** Retransmission timeout bounds in ticks of `Time.FIXED_DT` (1/60 s). The initial timeout is
 * RFC 6298's 1 s, used until a first sample. The floor is KCP's 100 ms minimum: RFC 6298's 1 s
 * floor allows for delayed acknowledgements, which ReplicationReceiver never sends, and 100 ms
 * keeps a short, steady round trip from retrying after one late client step. The ceiling is
 * RFC 6298's 60 s. */
const RTO = { initial: 60, floor: 6, ceiling: 3600 } as const;
/** Ticks after the confirmed tick an acknowledgement reports as held, one bit each. */
const AckWindow = 32;
/** Later frames reported held before an unheld frame is resent without waiting for its timeout:
 * KCP's fastresend of 2. RFC 5681's threshold of three measured slower here. */
const FastResend = 2;

interface PendingFrame {
    /** Tick of the state bytes was encoded against. */
    base: number;
    bytes: Uint8Array;
    /** Tick of the latest send; -1 until first sent. */
    sent: number;
    /** Tick of the first send. */
    first: number;
    /** Whether an acknowledgement could report this frame held at its latest send. */
    reportable: boolean;
    /** Current timeouts to wait before the next timeout retry; doubles per timeout. */
    backoff: number;
    /** Reported held by the receiver; never retried again. */
    held: boolean;
}

/** One recipient's acknowledged history. record starts at any nonnegative tick and may skip ticks
 * thereafter; the receiver applies every recorded tick in order. The latest recorded tick is the
 * default retransmission clock. flush sends each new frame once and
 * retries a frame the receiver has not reported holding once later frames are reported held
 * (fast retransmit) or after the retransmission timeout, which doubles after each timeout and
 * starts over once the frame is within AckWindow ticks of the acknowledged one, where it can be
 * reported. The timeout follows RFC 6298 within the RTO bounds, from round trips of newly
 * reported frames that never timed out: Karn's algorithm (RFC 6298 section 3), except that a
 * frame resent because the receiver reported it missing is a sample, since a client far behind
 * may offer no other. So a reliable link whose round trip is steady and shorter than the initial
 * timeout resends almost nothing, and a lossy one still recovers. A pending frame retains only
 * its bytes; an acknowledgement decodes them against their base, as the receiver did, so the
 * baseline is the receiver's state. */
export class ReplicationSender {
    private _identities = new Map<EntityRef, number>();
    private _next = { value: 1 };
    private _acknowledged: Version | undefined;
    /** Newest frame tick acknowledged by this recipient, or -1 before its first acknowledgement. */
    get acknowledged(): number {
        return this._acknowledged?.tick ?? -1;
    }
    private _pending = new Map<number, PendingFrame>();
    /** Exactly the states some pending frame names as its base, plus the acknowledged state the
     * next record encodes against; before the first acknowledgement, only the image. */
    private _bases = new Map<number, ReplicatedRows>();
    private readonly _layout: FieldType[][];
    private readonly _indices = new Map<Component, number>();
    private readonly _columns: Columns[] = [];
    private _last = -1;
    private _smoothed = -1;
    private _variance = 0;
    private _rto: number = RTO.initial;
    readonly world: World;
    readonly schema: ReplicationSchema;
    readonly rules: ReplicationRules;
    readonly recipient: number;
    readonly connection: Connection;
    constructor(
        world: World,
        schema: ReplicationSchema,
        rules: ReplicationRules,
        recipient: number,
        connection: Connection,
    ) {
        this.world = world;
        this.schema = schema;
        this.rules = rules;
        this.recipient = recipient;
        this.connection = connection;
        this._layout = layout(schema);
        for (const [index, c] of schema.entries())
            if (!this._indices.has(c)) this._indices.set(c, index);
    }
    /** Include this recipient's accepted operations through tick. Inputs never enter frames.
     * commandAge is the server's smoothed tick minus newest received input tick, in fixed ticks;
     * encoded as signed 1/256 ticks in each frame header, including the initial image. */
    record(tick: number, intents: readonly AcceptedIntent[] = [], commandAge?: number) {
        if (!Number.isInteger(tick) || tick < 0 || tick >= 0xffffffff || tick <= this._last)
            throw new Error("Replication ticks must be increasing nonnegative integers");
        const image = this._last < 0;
        const base = image ? tick : (this._acknowledged?.tick ?? this._bases.keys().next().value!);
        const changes = capture(
            this.world,
            this._indices,
            this._columns,
            this.rules,
            this.recipient,
            this._identities,
            this._next,
            image ? undefined : this._bases.get(base)!,
        );
        // An image's changes are its whole rows. Until it is acknowledged subsequent frames use
        // them, not an empty baseline.
        if (image) this._bases.set(tick, changes as ReplicatedRows);
        const packet = {
            tick,
            image,
            intents: intents.filter((r) => r.kind === "operation" && r.tick <= tick),
            commandAge,
            base,
            previous: this._last,
        };
        const bytes = encodeFrame({ ...packet, changes }, this._layout);
        this._pending.set(tick, {
            base,
            bytes,
            sent: -1,
            first: -1,
            reportable: false,
            backoff: 1,
            held: false,
        });
        this._last = tick;
    }
    /** Sends new frames, retries timed-out ones and returns non-acknowledgement messages for
     * application routing. now is the retransmission clock in ticks, by default the latest
     * recorded tick; a caller that flushes on ticks it does not record passes its tick. */
    flush(now = this._last): Uint8Array[] {
        const unhandled: Uint8Array[] = [];
        for (const bytes of this.connection.receive()) {
            const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
            if (
                bytes.length !== 12 ||
                view.getUint32(0, true) !== ReplicationMessageKind.Acknowledgement
            ) {
                unhandled.push(bytes);
                continue;
            }
            const tick = view.getUint32(4, true);
            const held = view.getUint32(8, true);
            let sample: PendingFrame | undefined;
            let oldest: PendingFrame | undefined;
            let gap = held !== 0;
            for (const [frameTick, frame] of this._pending) {
                const offset = frameTick - tick - 1;
                if (
                    frame.held ||
                    (offset >= 0 && (offset >= AckWindow || !((held >>> offset) & 1)))
                )
                    continue;
                frame.held = true;
                oldest ??= frame;
                if (frame.sent !== frame.first) gap = true;
                // Past the window a frame waits to be reported, so only a send within it times
                // the link. One resent on a report that it was missing counts, short if the
                // original was only late; one resent on a timeout does not.
                if (frame.reportable && frame.backoff === 1) sample ??= frame;
            }
            // Without a resend or a reported gap, the oldest frame is a sample even from past
            // the window; it can read long, by what an earlier unreported frame delayed it.
            if (!gap) sample = oldest;
            if (sample) this._sample(now - sample.sent);
            const frame = this._pending.get(tick);
            if (!frame) continue;
            const decoded = decodeFrame(frame.bytes, this._layout);
            const rows = applyFrame(
                decoded,
                decoded.image ? undefined : this._bases.get(decoded.base),
                this._layout,
            );
            this._acknowledged = { tick, rows };
            this._bases.set(tick, rows);
            for (const old of this._pending.keys()) if (old <= tick) this._pending.delete(old);
            const named = new Set([tick]);
            for (const pending of this._pending.values()) named.add(pending.base);
            for (const old of this._bases.keys()) if (!named.has(old)) this._bases.delete(old);
        }
        // First sends of held frames, newest first. A frame is fast-resent once FastResend frames
        // first sent after its latest send are held, so it never fires on an in-order link that loses nothing.
        const later: number[] = [];
        // The last tick an acknowledgement can report held: the image until it is confirmed.
        const last = this._acknowledged
            ? this._acknowledged.tick + AckWindow
            : this._pending.keys().next().value!;
        for (const [tick, frame] of [...this._pending].reverse()) {
            if (frame.held) {
                later.push(frame.first);
                continue;
            }
            const reportable = tick <= last;
            // Timeouts past the window are no evidence of loss, so they do not slow the resends
            // that decide when a client far behind catches up.
            const backoff = reportable && !frame.reportable ? 1 : frame.backoff;
            if (frame.sent < 0) frame.first = now;
            else if (now - frame.sent >= Math.min(this._rto * backoff, RTO.ceiling))
                frame.backoff = backoff * 2;
            else if (later.length >= FastResend && later[FastResend - 1]! > frame.sent)
                frame.backoff = backoff;
            else continue;
            frame.sent = now;
            frame.reportable = reportable;
            this.connection.send(frame.bytes);
        }
        networkDiagnostics(this.world, this.connection)?.record(
            "confirmed_tick_lag",
            Math.max(0, this._last - this.acknowledged),
        );
        return unhandled;
    }
    /** RFC 6298 section 2 with alpha 1/8, beta 1/4, K = 4 and a clock granularity of one tick. */
    private _sample(rtt: number) {
        if (this._smoothed < 0) {
            this._smoothed = rtt;
            this._variance = rtt / 2;
        } else {
            this._variance = 0.75 * this._variance + 0.25 * Math.abs(this._smoothed - rtt);
            this._smoothed = 0.875 * this._smoothed + 0.125 * rtt;
        }
        const rto = this._smoothed + Math.max(1, 4 * this._variance);
        this._rto = Math.min(Math.max(rto, RTO.floor), RTO.ceiling);
    }
}

/** One ordered state preceding a drain's latest state. apply writes its rows and notifies confirm;
 * call once in order before applying the latest state. Borrowed for the reconcile callback. */
export interface ReplicationConfirmation {
    tick: number;
    intents: readonly AcceptedIntent[];
    apply: () => void;
}

class FrameCommitError extends Error {}

type PreparedRows = Map<ReplicatedValue[], (TypedArray | undefined)[]>;
type PreparedPacket = Packet & { prepared?: PreparedRows };

/** Ordered confirmations, including the initial image. Application callbacks may retain rows but not mutate them. */
export class ReplicationReceiver {
    confirmed = -1;
    /** Once per ordered server tick. Command age is in fixed ticks; positive means late. */
    onCommandAge: (tick: number, age: number) => void = () => {};
    readonly entities = new Map<number, number>();
    private _versions = new Map<number, ReplicatedRows>();
    private _pending = new Map<number, DecodedFrame>();
    /** The previous tick of each discarded frame, by its own tick. */
    private readonly _discarded = new Map<number, number>();
    private _newest = -1;
    private _ackTick: number;
    private readonly _start: number;
    private _generation?: number;
    private _messages: ServerMessage[] = [];
    private readonly _layout: FieldType[][];
    private readonly _fields: ReturnType<typeof fields>[];
    private readonly _needsPreparation: boolean;
    readonly world: World;
    readonly schema: ReplicationSchema;
    readonly connection: Connection;
    readonly confirm: (tick: number, rows: ReplicatedRows) => void;
    /** Synchronous restore/apply/replay boundary. Restore at tick, deliver preceding states in order,
     * then call apply exactly once before replay. Do not retain apply or preceding. */
    readonly reconcile: (
        tick: number,
        rows: ReplicatedRows,
        intents: readonly AcceptedIntent[],
        apply: () => void,
        preceding: readonly ReplicationConfirmation[],
    ) => void;
    constructor(
        world: World,
        schema: ReplicationSchema,
        connection: Connection,
        confirm: (tick: number, rows: ReplicatedRows) => void = () => {},
        reconcile: (
            tick: number,
            rows: ReplicatedRows,
            intents: readonly AcceptedIntent[],
            apply: () => void,
            preceding: readonly ReplicationConfirmation[],
        ) => void = (_tick, _rows, _intents, apply, preceding) => {
            for (const state of preceding) state.apply();
            apply();
        },
    ) {
        this.world = world;
        this.schema = schema;
        this._layout = layout(schema);
        this._fields = schema.map(fields);
        this._needsPreparation = this._fields.some((component) =>
            component.some(({ field }) => field.encode || field.byteCapacity !== undefined),
        );
        this.connection = connection;
        this.confirm = confirm;
        this.reconcile = reconcile;
        this._start = this._ackTick = world.time.fixedTick;
        world.resource(PredictionRecording).receiver?.(this);
    }
    /** Drains validated one-off messages in transport order, once across all readers.
     * Read after flush in a client system. Unread messages expire with the stream. */
    readMessages(): ServerMessage[] {
        const messages = this._messages;
        if (!messages.length) return [];
        this._messages = [];
        return this._generation === this.connection.generation &&
            !this.connection.closed &&
            !serverConnectionFailed(this.connection)
            ? messages
            : [];
    }
    /** Applies confirmations, queues one-off messages, and returns other message kinds for routing.
     * "latest" reconciles once, passing preceding ordered states to that callback. It must
     * deliver their intents and apply each before the latest state. Every applied state
     * still notifies confirm, so only recovery/replay work is coalesced, not observations.
     * Validates server messages before queueing or routing them. A refusal closes the connection
     * after applying the contiguous state already validated in this drain. If game code throws
     * during a world write (such as a membership observer), the connection closes once. The
     * world remains as the ECS operation left it; resuming on a new connection re-bases on an image.
     * Acknowledges once per fixed tick of its World. Between ticks it acknowledges a drain that
     * received a replication packet only if the World has not ticked yet, a frame is missing, or
     * the packet repeated a confirmed frame; never a drain that received none. */
    flush(confirmations: "all" | "latest" = "all"): Uint8Array[] {
        if (serverConnectionFailed(this.connection)) return [];
        const generation = this.connection.generation;
        if (this._generation !== generation) {
            this._generation = generation;
            this._messages.length = 0;
            this._ackTick = -1;
            this.confirmed = -1;
            this._newest = -1;
            this._pending.clear();
            this._discarded.clear();
            this._versions.clear();
        }
        const previous = this.confirmed;
        const latestOnly = confirmations === "latest";
        const unhandled: Uint8Array[] = [];
        let messages: ServerMessage[] | undefined;
        let latest: PreparedPacket | undefined;
        let decoded = this.confirmed;
        let failure: Error | undefined;
        const preceding: ReplicationConfirmation[] = [];
        let arrived = false;
        let repeated = false;
        for (const bytes of this.connection.receive()) {
            let frame: DecodedFrame | ServerMessage | undefined;
            try {
                frame = decodeServerMessage(bytes, this._layout);
            } catch (error) {
                failure = new Error("Could not decode server message", { cause: error });
                break;
            }
            if (!frame) {
                unhandled.push(bytes);
                continue;
            }
            if ("topic" in frame) {
                (messages ??= []).push(frame);
                continue;
            }
            arrived = true;
            this._newest = Math.max(this._newest, frame.tick);
            if (frame.tick <= this.confirmed) {
                repeated = true;
                continue;
            }
            if (frame.image) {
                this._discarded.delete(frame.tick);
                this._pending.set(frame.tick, frame);
            } else if (!this._discarded.has(frame.tick) && !this._pending.get(frame.tick)?.image) {
                this._pending.set(frame.tick, frame);
            }
        }
        for (let frame = this._nextFrame(decoded); frame; frame = this._nextFrame(decoded)) {
            const { tick } = frame;
            const baseline = frame.image ? undefined : this._versions.get(frame.base);
            let packet: PreparedPacket;
            try {
                const rows = applyFrame(frame, baseline, this._layout);
                const prepared = this._needsPreparation ? this._prepare(rows) : undefined;
                packet = { ...frame, rows, prepared };
            } catch (cause) {
                failure ??= new Error(`Could not prepare replication tick ${tick}`, { cause });
                break;
            }
            if (packet.commandAge !== undefined) this.onCommandAge(tick, packet.commandAge);
            if (!latestOnly) {
                const error = this._reconcile(packet, []);
                if (error) {
                    failure ??= error;
                    break;
                }
            } else if (latest) {
                const previous = latest;
                preceding.push({
                    tick: previous.tick,
                    intents: previous.intents,
                    apply: () => {
                        this._apply(previous);
                        this.confirm(previous.tick, previous.rows);
                    },
                });
            }
            latest = packet;
            decoded = tick;
            this._versions.set(tick, packet.rows);
            for (const old of this._versions.keys())
                if (old < packet.base) this._versions.delete(old);
            this._pending.delete(tick);
            if (frame.image) {
                for (const old of this._pending.keys()) if (old < tick) this._pending.delete(old);
            }
            for (const old of this._discarded.keys()) if (old <= tick) this._discarded.delete(old);
            if (!latestOnly) this.confirm(tick, packet.rows);
        }
        if (latestOnly && latest) {
            const error = this._reconcile(latest, preceding);
            if (error) failure ??= error;
            else this.confirm(latest.tick, latest.rows);
        }
        if (failure) {
            this._messages.length = 0;
            this._pending.clear();
            this._discarded.clear();
            this._versions.clear();
            failServerConnection(this.connection, failure);
            return [];
        }
        if (messages) for (const message of messages) this._messages.push(message);
        if (this.confirmed > previous && (globalThis as { window?: EventTarget }).window)
            reportStartup({
                kind: "server-state",
                tick: this.confirmed,
                endpoint: this.connection.endpoint,
            });
        // A ticking World acknowledges once per fixed tick, even with nothing new, which
        // repairs a lost acknowledgement while the server is idle; one that never ticks
        // acknowledges each drain that received replication. A World whose tick is held, as
        // prediction holds it at its bound, also acknowledges a drain that left a frame missing,
        // as RFC 5681 section 4.2 does, so the server resends it, and one that repeated a
        // confirmed frame, as TCP does, since the server repeats what it has no report of.
        const tick = this.world.time.fixedTick;
        if (
            this.confirmed >= 0 &&
            (tick !== this._ackTick ||
                (arrived && (tick === this._start || repeated || this._pending.size > 0)))
        ) {
            this._ackTick = tick;
            let held = 0;
            for (const tick of this._pending.keys()) {
                const offset = tick - this.confirmed - 1;
                if (offset < AckWindow) held |= 1 << offset;
            }
            this.connection.send(encodeAcknowledgement(this.confirmed, held));
        }
        networkDiagnostics(this.world, this.connection)?.record(
            "confirmed_tick_lag",
            Math.max(0, this._newest - this.confirmed),
        );
        return unhandled;
    }
    /** The received tick whose frame was sent right after tick's. */
    private _following(tick: number): number | undefined {
        for (const [next, frame] of this._pending)
            if (!frame.image && frame.previous === tick) return next;
        for (const [next, previous] of this._discarded) if (previous === tick) return next;
    }
    private _nextFrame(decoded: number): DecodedFrame | undefined {
        let last = decoded;
        if (decoded >= 0) {
            // Do not wait for an immutable delta that names a baseline already passed or discarded.
            for (let next = this._following(last); next !== undefined; ) {
                const frame = this._pending.get(next);
                if (frame) {
                    if (this._versions.has(frame.base)) return frame;
                    this._pending.delete(next);
                    this._discarded.set(next, frame.previous);
                }
                last = next;
                next = this._following(last);
            }
        }
        let image: DecodedFrame | undefined;
        for (const [tick, frame] of this._pending) {
            if (frame.image) {
                if (!image || tick < image.tick) image = frame;
            } else if (
                decoded >= 0 &&
                ((frame.base <= last && !this._versions.has(frame.base)) ||
                    this._discarded.has(frame.base))
            ) {
                this._pending.delete(tick);
                this._discarded.set(tick, frame.previous);
            }
        }
        // A full image can establish a baseline across a gap. While it is in flight, keep
        // the earliest deltas within the acknowledgement window; the sender can retry the rest.
        if (!image && decoded < 0 && this._pending.size > AckWindow) {
            const ticks = [...this._pending.keys()].sort((a, b) => a - b);
            for (let i = AckWindow; i < ticks.length; i++) this._pending.delete(ticks[i]!);
        }
        return image;
    }
    private _reconcile(
        packet: PreparedPacket,
        preceding: readonly ReplicationConfirmation[],
    ): FrameCommitError | undefined {
        try {
            this.reconcile(
                packet.tick,
                packet.rows,
                packet.intents,
                () => this._apply(packet),
                preceding,
            );
        } catch (error) {
            if (!(error instanceof FrameCommitError)) throw error;
            return error;
        }
    }
    private _apply(packet: PreparedPacket): void {
        try {
            this._write(packet.rows, packet.prepared);
        } catch (cause) {
            throw new FrameCommitError(`Could not commit replication tick ${packet.tick}`, {
                cause,
            });
        }
        this.confirmed = packet.tick;
    }
    /** Fallible field conversions finish before creating, destroying or writing any entity. */
    private _prepare(rows: ReplicatedRows): PreparedRows {
        const prepared: PreparedRows = new Map();
        for (const row of rows.values()) {
            for (const [index, values] of row) {
                let encoded: (TypedArray | undefined)[] | undefined;
                let lane = 0;
                for (const { field } of this._fields[index]!) {
                    if (field.byteCapacity !== undefined) {
                        const text = encodeText(values[lane] as string, field.byteCapacity);
                        const storage = new Uint8Array(field.lanes);
                        writeText(new DataView(storage.buffer), 0, text);
                        (encoded ??= [])[lane] = storage;
                    } else if (field.encode) {
                        const storage = new field.ctor(field.lanes);
                        for (let i = 0; i < field.lanes; i++)
                            storage[i] = field.encode((values[lane + i] as number) ?? 0);
                        (encoded ??= [])[lane] = storage;
                    }
                    lane += wireLanes(field);
                }
                if (encoded) prepared.set(values, encoded);
            }
        }
        return prepared;
    }
    private _write(rows: ReplicatedRows, prepared?: PreparedRows) {
        for (const [id, eid] of this.entities)
            if (!rows.has(id)) {
                this.world.destroy(eid);
                this.entities.delete(id);
            }
        for (const id of rows.keys())
            if (!this.entities.has(id)) this.entities.set(id, this.world.create());
        for (const [id, row] of rows) {
            const eid = this.entities.get(id)!;
            let written: Set<number> | undefined;
            let writePrepared: ((component: Component) => boolean) | undefined;
            this.schema.forEach((c, index) => {
                const values = row.get(index);
                if (!values) {
                    this.world.remove(eid, c);
                    return;
                }
                if (written?.has(index)) return;
                if (this.world.has(eid, c)) {
                    this._writeComponent(eid, index, values, prepared?.get(values));
                } else {
                    writePrepared ??= (component) => {
                        const index = this.schema.indexOf(component);
                        const values = row.get(index);
                        if (!values) return false;
                        this._writeComponent(eid, index, values, prepared?.get(values));
                        (written ??= new Set()).add(index);
                        return true;
                    };
                    this.world.addPrepared(eid, c, writePrepared);
                }
            });
        }
    }
    private _writeComponent(
        eid: number,
        index: number,
        values: ReplicatedValue[],
        encoded: (TypedArray | undefined)[] | undefined,
    ): void {
        const component = this.schema[index]!;
        const storage = this.world.storage(component) as Record<
            string,
            { set(eid: number, ...values: ReplicatedValue[]): void }
        >;
        let lane = 0;
        for (const { name, field } of this._fields[index]!) {
            const raw = encoded?.[lane];
            const width = wireLanes(field);
            if (raw) {
                const column = this.world.fieldStorage(component, name);
                column.markChanged(eid);
                column.column.set(raw, eid * field.lanes);
            } else if (field === entity) {
                storage[name]!.set(eid, this.entities.get(values[lane] as number) ?? 0);
            } else {
                storage[name]!.set(eid, ...values.slice(lane, lane + width));
            }
            lane += width;
        }
    }
}
