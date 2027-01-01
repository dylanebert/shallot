import { expect, setDefaultTimeout, test } from "bun:test";
import {
    Body,
    createApp,
    DistanceJoint,
    hashPhysics,
    StandardPhysicsPlugin,
} from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { DrivingState } from "../src/driving";
import { JointSamplePlugin } from "../src/joints";
import {
    type Controls,
    changeControl,
    controlValues,
    createScene,
    type Scene,
    scenes,
    setGravityScale,
} from "../src/scenes";
import { sampleGold } from "./gold";

setDefaultTimeout(TIMEOUT.node);

for (const scene of [
    "driving",
    "gearLift",
    "distance",
    "door",
    "spherical",
    "motionLocks",
    "revolute",
    "prismatic",
    "wheel",
    "filter",
    "parallel",
    "ballAndChain",
    "foldOut",
    "topDownFriction",
    "weld",
] satisfies Scene[]) {
    for (const controlled of scenes[scene].controls === undefined ? [false] : [false, true]) {
        test(`${scene} equals every native step ${controlled ? "through all controls" : "by default"}`, async () => {
            const gold = sampleGold(
                await Bun.file(
                    new URL(`./${scene}${controlled ? ".controls" : ""}.gold.txt`, import.meta.url),
                ).text(),
            );
            const sequence = controlled
                ? (await Bun.file(new URL(`./${scene}.controls.txt`, import.meta.url)).text())
                      .trim()
                      .split("\n")
                      .map((line) => {
                          const [step, name, value] = line.split("\t");
                          return { step: Number(step), name: name!, value: Number(value) };
                      })
                : [];
            const values = controlValues(scene);
            let bodies: number[] = [];
            const app = await createApp({
                defaults: false,
                plugins: [StandardPhysicsPlugin, JointSamplePlugin],
                setup(world) {
                    bodies = createScene(world, scene);
                },
            });
            try {
                const used = new Set<string>();
                for (let step = 0; step < gold.length; step++) {
                    for (const change of sequence)
                        if (change.step === step) {
                            if (scene === "driving" && ["W", "A", "S", "D"].includes(change.name)) {
                                app.world.resource(DrivingState).keys[
                                    change.name as "W" | "A" | "S" | "D"
                                ] = change.value;
                                continue;
                            }
                            const controls: Controls | undefined = scenes[scene].controls;
                            const control = controls?.[change.name];
                            expect(control).toBeDefined();
                            for (const name of control?.when ?? []) expect(values[name]).toBe(1);
                            changeControl(
                                app.world,
                                scene,
                                bodies,
                                values,
                                change.name,
                                change.value,
                            );
                            used.add(change.name);
                        }
                    app.world.tick();
                    expect(hashPhysics(app.world), `step ${step} hash`).toBe(gold[step]!.hash);
                }
                if (controlled)
                    expect([...used].sort()).toEqual(
                        Object.entries(scenes[scene].controls ?? {})
                            .filter(([, control]) => !control.read)
                            .map(([name]) => name)
                            .sort(),
                    );
            } finally {
                app.dispose();
            }
        });
    }
}

test("distance Count replaces its chain while retaining the running world and anchor", async () => {
    let bodies: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin],
        setup(world) {
            bodies = createScene(world, "distance");
        },
    });
    try {
        const world = app.world;
        world.tick();
        const [first] = world.query([DistanceJoint]);
        const anchor = world.ref(world.storage(DistanceJoint).a.get(first!));
        const values = controlValues("distance");
        for (const count of [5, 3, 8, 1]) {
            const old = [...bodies, ...world.query([DistanceJoint])].map((eid) => world.ref(eid));
            changeControl(world, "distance", bodies, values, "Count", count);
            expect(old.every((ref) => world.resolve(ref) === 0)).toBe(true);
            expect(world.resolve(anchor)).not.toBe(0);
            // Each joint holds a body to the one before it, the first to the anchor.
            const { a, b } = world.storage(DistanceJoint);
            const held = [...world.query([DistanceJoint])].map((eid) => [a.get(eid), b.get(eid)]);
            const chain = [world.resolve(anchor), ...bodies];
            expect(bodies).toHaveLength(count);
            expect(held).toHaveLength(count);
            expect(held).toEqual(expect.arrayContaining(bodies.map((body, i) => [chain[i], body])));
            world.tick();
        }
    } finally {
        app.dispose();
    }
});

test("bridge equals every recorded native sample step", async () => {
    const gold = sampleGold(await Bun.file(new URL("./bridge.gold.txt", import.meta.url)).text());
    let bodies: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin],
        setup(world) {
            bodies = createScene(world, "bridge");
        },
    });
    try {
        for (const [step, expected] of gold.entries()) {
            app.world.tick();
            expect(hashPhysics(app.world), `step ${step} hash`).toBe(expected.hash);
        }
        setGravityScale(app.world, bodies, -0.5);
        app.world.tick();
        const gravity = app.world.storage(Body).gravityScale;
        for (const eid of app.world.query([Body]))
            expect(gravity.get(eid)).toBe(bodies.includes(eid) ? -0.5 : 1);
    } finally {
        app.dispose();
    }
});
