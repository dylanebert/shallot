import { expect, test } from "bun:test";
import {
    blurCanvas,
    Camera,
    CameraMode,
    createApp,
    focusCanvas,
    Orbit,
    OrbitMode,
    OrbitPlugin,
    pointerMove,
    pointerWheel,
    pressButton,
    pressKey,
    releaseButton,
    releaseKey,
    resizeViewport,
    setInputEnabled,
    Transform,
    touchPoint,
    type World,
} from "@dylanebert/shallot";
import { randomFrom } from "../../../scripts/random.fixture";

const SEEDS = Number(process.env.ORBIT_ORDERS ?? 12);
const FIRST = Number(process.env.ORBIT_ORDERS_FROM ?? 1);
const KEYS = ["ArrowLeft", "ArrowUp", "KeyW", "KeyA", "KeyE", "ShiftLeft", "KeyC"];
const HOME = ["yaw", "pitch", "distance", "size"] as const;

/**
 * Drives one camera through random input, authored fields, targets, projections and membership. Once input stops, it
 * holds the pose of a camera that started with the fields it now has, and C returns it to the fields the game last
 * authored.
 */
async function play(seed: number, paths: Record<string, number>) {
    const draw = randomFrom(seed);
    const real = (low: number, high: number) =>
        Math.fround(low + (draw(1000) / 1000) * (high - low));
    const did = (path: string) => {
        paths[path] = (paths[path] ?? 0) + 1;
    };
    const app = await createApp({ defaults: false, plugins: [OrbitPlugin] });
    const world: World = app.world;
    const orbit = world.storage(Orbit);
    const transform = world.storage(Transform);
    const pivots = [1, 2].map(() => {
        const eid = world.create();
        world.add(eid, Transform, { translation: [real(-5, 5), real(-5, 5), real(-5, 5)] });
        return eid;
    });
    const camera = world.create();
    world.add(camera, Transform);
    world.add(camera, Camera);
    let home: Record<(typeof HOME)[number] | "panX" | "panY" | "panZ", number>;
    function begin() {
        world.add(camera, Orbit, {
            yaw: real(-3, 3),
            pitch: real(-1, 1),
            distance: real(2, 20),
            size: real(2, 20),
            pan: [real(-5, 5), real(-5, 5), real(-5, 5)],
            smoothness: real(0.2, 1),
            panSmoothness: draw(2) ? 1 : real(0.2, 1),
            zoomSmoothness: draw(2) ? -1 : real(0.2, 1),
            proportionalPinch: draw(2),
            zoomButton: draw(2) ? 255 : 2,
        });
        home = {} as typeof home;
        for (const field of HOME) home[field] = orbit[field].get(camera);
        for (const axis of ["x", "y", "z"] as const)
            home[`pan${axis.toUpperCase() as "X"}`] = orbit.pan[axis].get(camera);
    }
    begin();
    resizeViewport(world, 0, 320, 200, 1);
    focusCanvas(world, 0);
    world.step(0);

    function change() {
        switch (draw(16)) {
            case 0:
            case 1:
                return pressButton(world, draw(3) as 0 | 1 | 2);
            case 2:
                return releaseButton(world, draw(3) as 0 | 1 | 2);
            case 3:
            case 4:
                return pointerMove(world, 0, 0, draw(80) - 40, draw(80) - 40);
            case 5:
                return pointerWheel(world, draw(400) - 200);
            case 6:
            case 7:
                return pressKey(world, KEYS[draw(KEYS.length)]!);
            case 8:
                return releaseKey(world, KEYS[draw(KEYS.length)]!);
            case 9:
            case 10:
                return touchPoint(world, 1 + draw(2), draw(300), draw(200), draw(4) > 0);
            case 11: {
                did("author");
                if (draw(3)) {
                    const field = HOME[draw(4)]!;
                    orbit[field].set(camera, field === "pitch" ? real(-1, 1) : real(1, 30));
                    home[field] = orbit[field].get(camera);
                } else {
                    if (draw(2)) orbit.pan.set(camera, real(-5, 5), real(-5, 5), real(-5, 5));
                    else orbit.pan[(["x", "y", "z"] as const)[draw(3)]!].set(camera, real(-5, 5));
                    home.panX = orbit.pan.x.get(camera);
                    home.panY = orbit.pan.y.get(camera);
                    home.panZ = orbit.pan.z.get(camera);
                }
                return;
            }
            case 12:
                did("target");
                return orbit.target.set(camera, [0, ...pivots][draw(3)]!);
            case 13:
                return orbit.mode.set(camera, [0, 0, 0, 1, 2][draw(5)]!);
            case 14:
                return world.storage(Camera).mode.set(camera, draw(2));
            default:
                if (draw(4)) return transform.translation.x.set(pivots[draw(2)]!, real(-5, 5));
                if (draw(2)) return setInputEnabled(world, draw(4) > 0);
                did("begin again");
                world.remove(camera, Orbit);
                return begin();
        }
    }

    function rest() {
        setInputEnabled(world, true);
        blurCanvas(world);
        focusCanvas(world, 0);
        for (let i = 0; i < 300; i++) world.step(1 / 60);
    }

    const at = (what: string) => `${what}; seed ${seed}`;
    for (let round = 0; round < 4; round++) {
        for (let step = 0; step < 30; step++) {
            for (let n = draw(4); n > 0; n--) change();
            world.step([1 / 60, 1 / 120, 0][draw(3)]!);
        }
        rest();
        const fields = world.get(camera, Orbit)!;
        const ortho = world.storage(Camera).mode.get(camera) === CameraMode.Orthographic;
        did(ortho ? "orthographic" : "perspective");
        const fresh = world.create();
        world.add(fresh, Transform);
        world.add(fresh, Camera, { mode: world.storage(Camera).mode.get(camera) });
        world.add(fresh, Orbit, fields);
        world.step(0);
        const pose = (eid: number) => {
            const { translation, rotation } = world.get(eid, Transform)!;
            // A rotation and its negative turn alike.
            const sign = rotation[3] < 0 ? -1 : 1;
            return [
                ...translation,
                ...rotation.map((v) => v * sign),
                ortho ? world.storage(Camera).size.get(eid) : 0,
            ];
        };
        const want = pose(fresh);
        pose(camera).forEach((value, i) => {
            expect(Math.abs(value - want[i]!), at(`pose ${i}`)).toBeLessThan(2e-3);
        });
        world.destroy(fresh);

        orbit.mode.set(camera, OrbitMode.Free);
        pressKey(world, "KeyC");
        world.step(1 / 60);
        releaseKey(world, "KeyC");
        rest();
        const { pan, ...now } = world.get(camera, Orbit)!;
        const values = { ...now, panX: pan[0], panY: pan[1], panZ: pan[2] };
        for (const field of Object.keys(home!) as (keyof typeof home)[])
            expect(values[field], at(`home ${field}`)).toBeCloseTo(home![field], 4);
    }
    app.dispose();
}

test("random input, authoring and membership leave no trace in the resting pose, and C finds the authored one", async () => {
    const paths: Record<string, number> = {};
    for (let seed = FIRST; seed < FIRST + SEEDS; seed++) await play(seed, paths);
    for (const path of ["author", "target", "begin again", "orthographic", "perspective"])
        expect(paths[path], path).toBeGreaterThan(0);
});
