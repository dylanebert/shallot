import { beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import { fileURLToPath } from "node:url";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { artifacts, transition, transitions, walkTransition } from "./character-transition.fixture";

setDefaultTimeout(TIMEOUT.node);

const cases = transitions.map(transition);
const lane = new Float32Array(1);
const word = new Uint32Array(lane.buffer);
function bits(value: number) {
    lane[0] = value;
    return word[0];
}

let native: number[][][];
beforeAll(() => {
    const result = Bun.spawnSync({
        cmd: [
            "cargo",
            "test",
            "--locked",
            "--offline",
            "-p",
            "shallot-physics",
            "--lib",
            "resident_character_transition_transcript",
            "--",
            "--ignored",
            "--nocapture",
        ],
        cwd: fileURLToPath(new URL("../../../", import.meta.url)),
        env: { ...process.env, SHALLOT_CHARACTER_TRANSITIONS: JSON.stringify(cases) },
        stdout: "pipe",
        stderr: "pipe",
    });
    if (result.exitCode !== 0) throw new Error(result.stderr.toString() + result.stdout.toString());
    const record = result.stdout.toString().match(/^character-transitions: (.*)$/m);
    if (!record) throw new Error(`Native transition transcript missing: ${result.stdout}`);
    native = JSON.parse(record[1]);
});

for (const [index, edge] of transitions.entries()) {
    for (const [kernel, workers] of artifacts) {
        test(`${edge}: native resident and ${kernel} WASM character solve match every tick`, async () => {
            const trace = await walkTransition(cases[index], workers);
            expect(trace.artifact).toBe(kernel);
            expect(trace.frames.length).toBe(cases[index].ticks);
            expect(native[index].length).toBe(trace.frames.length);
            for (const [tick, { position, velocity, groundState }] of trace.frames.entries()) {
                expect(
                    native[index][tick],
                    `tick ${tick + 1}: position xyz, velocity xyz, ground state`,
                ).toEqual([...position.map(bits), ...velocity.map(bits), groundState]);
            }
        });
    }
}
