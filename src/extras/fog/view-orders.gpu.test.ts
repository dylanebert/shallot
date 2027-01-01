import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { gpuApps } from "../../../scripts/gpu.fixture";
import { randomFrom } from "../../../scripts/random.fixture";
import { attachTexture, Camera, detachView } from "../../core/rendering";
import { Transform } from "../../core/transform";
import { StandardRenderer } from "../../standard/rendering";
import { Fog, FogPlugin, NoFog } from ".";

setDefaultTimeout(TIMEOUT.gpu);
const SEEDS = Number(process.env.FOG_ORDERS ?? 6);
const FIRST = Number(process.env.FOG_ORDERS_FROM ?? 1);
const subjects = gpuApps(import.meta.path, [{ defaults: false, plugins: [FogPlugin] }]);

interface Eye {
    eid: number;
    fogged: boolean;
    standard: boolean;
    size?: { width: number; height: number };
    /** Numbers its entity and target, neither of which its history outlives. */
    life: number;
}

/**
 * Plays cameras and the Fog singleton through random changes. After each frame the live fog textures and buffers are one
 * set for each camera fog reaches, at its size, kept while it stands still, and each camera's history counts only once
 * it has one under the same Fog.
 */
test("each fogged camera holds one grid of its size, and history only since its last change", async () => {
    const { world } = subjects()[0]!;
    const device = world.gpu.device;
    const live = new Map<object, string>();
    for (const kind of ["createTexture", "createBuffer"] as const) {
        const create = device[kind].bind(device) as (descriptor: never) => GPUTexture;
        (device as unknown as Record<string, unknown>)[kind] = (descriptor: never) => {
            const made = create(descriptor);
            if (!/^fog-.*\//.test(made.label)) return made;
            live.set(made, `${made.label} ${made.width ?? ""}x${made.height ?? ""}`);
            const destroy = made.destroy.bind(made);
            made.destroy = () => {
                live.delete(made);
                destroy();
            };
            return made;
        };
    }
    const valid = new Map<string, number>();
    const write = device.queue.writeBuffer.bind(device.queue);
    device.queue.writeBuffer = (buffer, offset, data, from, size) => {
        if (buffer.label.startsWith("fog-history/"))
            valid.set(buffer.label.slice(12), (data as Float32Array)[31]!);
        write(buffer, offset, data, from, size);
    };
    const paths: Record<string, number> = {};
    for (let seed = FIRST; seed < FIRST + SEEDS; seed++) {
        const draw = randomFrom(seed);
        const did = (path: string) => {
            paths[path] = (paths[path] ?? 0) + 1;
        };
        let eyes: Eye[] = [];
        let fog = 0;
        let lives = 0;
        let before = new Map<number, string>();
        const resize = (eye: Eye) => {
            if (eye.size) detachView(world, eye.eid);
            eye.size = draw(4)
                ? { width: [16, 40][draw(2)]!, height: [16, 24][draw(2)]! }
                : undefined;
            if (eye.size) attachTexture(world, eye.eid, eye.size);
            eye.life = ++lives;
        };
        const create = () => {
            const eye: Eye = { eid: world.create(), fogged: true, standard: true, life: 0 };
            world.add(eye.eid, Transform);
            world.add(eye.eid, Camera, { antialias: draw(2) });
            world.add(eye.eid, StandardRenderer);
            resize(eye);
            eyes.push(eye);
        };
        const change = () => {
            const eye = eyes[draw(eyes.length)];
            const action = draw(9);
            if (!eye || (action === 0 && eyes.length < 3)) return create();
            if (action < 2) {
                did("destroy");
                world.destroy(eye.eid);
                eyes = eyes.filter((other) => other !== eye);
                if (draw(2)) create();
            } else if (action === 2) resize(eye);
            else if (action === 3) {
                did("NoFog");
                eye.fogged = !eye.fogged;
                if (eye.fogged) world.remove(eye.eid, NoFog);
                else world.add(eye.eid, NoFog);
            } else if (action === 4) {
                eye.standard = !eye.standard;
                if (eye.standard) world.add(eye.eid, StandardRenderer);
                else world.remove(eye.eid, StandardRenderer);
            } else if (action === 5) {
                const { antialias } = world.storage(Camera);
                antialias.set(eye.eid, 1 - antialias.get(eye.eid));
            } else if (action === 6 || !fog) {
                did("Fog");
                if (fog) world.destroy(fog);
                else world.add((fog = world.create()), Fog);
                if (!world.exists(fog)) fog = 0;
            } else world.storage(Fog).density.set(fog, [0.01, 0.1][draw(2)]!);
        };
        for (let step = 0; step < 25; step++) {
            for (let n = draw(3); n > 0; n--) change();
            valid.clear();
            world.step(0);
            const at = `seed ${seed}, step ${step}`;
            const reached = eyes.filter((eye) => fog && eye.fogged && eye.standard && eye.size);
            const want = reached.flatMap(({ eid, size }) => {
                const grid = `${size!.width}x${size!.height}`;
                return [
                    ...["grid", "surface", "surface", "deepest", "lighting", "lighting"],
                    "filtered",
                ]
                    .map((part) => `fog-${part}/${eid} ${grid}`)
                    .concat(`fog-history/${eid} x`);
            });
            expect([...live.values()].sort(), at).toEqual(want.sort());
            const now = new Map(
                reached.map(({ eid, life }) => [
                    eid,
                    [life, world.get(eid, Camera)!.antialias, world.get(fog, Fog)!.density].join(),
                ]),
            );
            for (const [eid, state] of now) {
                const kept = before.get(eid) === state;
                if (kept) did("kept history");
                expect(valid.get(String(eid)), `${at}: history of ${eid}`).toBe(kept ? 1 : 0);
            }
            before = now;
        }
        for (const { eid } of eyes) world.destroy(eid);
        if (fog) world.destroy(fog);
        world.step(0);
        expect([...live.values()]).toEqual([]);
    }
    for (const path of ["destroy", "NoFog", "Fog", "kept history"])
        expect(paths[path], path).toBeGreaterThan(0);
});
