import {
    type RecordingCall,
    replaySession,
    type SessionRecording,
} from "@dylanebert/shallot/multiplayer";
import { GAME, GAME_VERSION } from "../src/network";

const recordings: SessionRecording[] = await Bun.file(process.argv[2]!).json();
for (const recording of recordings) await replaySession(GAME, GAME_VERSION, recording);
console.log(`${recordings.length} recording(s) replayed through every hash`);

// A replay that passes without its received state would be vacuous: dropping one of the client's
// incoming states must fail at that tick or the next fixed boundary. The last of the first second is
// past the join, and the replay up to it is short.
const recording = recordings.find((recording) => recording.role === "client")!;
const flatten = (calls: RecordingCall[]): RecordingCall[] =>
    calls.flatMap((call) => [call, ...flatten(call.calls)]);
const received = flatten(recording.calls)
    .reverse()
    .find(
        (call) =>
            call.kind === "receive" &&
            call.tick <= 60 &&
            (call.result as number[][]).some((bytes) => bytes.length > 16),
    );
if (!received) throw new Error("No incoming state recorded");
received.result = [];
let failure = "";
try {
    await replaySession(GAME, GAME_VERSION, recording);
} catch (error) {
    failure = String(error);
}
if (
    !failure.includes(`fixed tick ${received.tick}:`) &&
    !failure.includes(`fixed tick ${received.tick + 1}:`)
)
    throw new Error(`Missing receive at ${received.tick} did not fail there: ${failure}`);
console.log(`dropping the client's receive at tick ${received.tick} fails there`);
