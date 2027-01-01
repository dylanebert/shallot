import { afterAll, beforeAll, expect, setDefaultTimeout, test } from "bun:test";
import {
    Body,
    BodyType,
    Meshes,
    MeshInstance,
    MeshMaterial,
    PrismaticJoint,
    RevoluteJoint,
    Shape,
    WheelJoint,
} from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { AppPlugin, Viewer } from "../src/app";
import { Grab } from "../src/grab";
import { sceneSwitcher } from "../src/sample";
import { categories } from "../src/scenes";
import { GrabFeedback } from "../src/view";

setDefaultTimeout(TIMEOUT.node);

let app: Awaited<ReturnType<typeof openGpuApp>>;
let select: ReturnType<typeof sceneSwitcher>;
beforeAll(async () => {
    app = await openGpuApp({ plugins: [AppPlugin] });
    select = sceneSwitcher(app.world, app.world.resource(Viewer));
});
afterAll(() => app?.dispose());

test("a scene presents the same meshes and instances after every other scene, however it was left", () => {
    const { world } = app;
    // Village's presentation is held by village-view.node.ts.
    const scenes = categories
        .filter((category) => category.name !== "Benchmark")
        .flatMap((category) => category.scenes)
        .filter(({ id }) => id !== "village");
    const counts = () => [world.resource(Meshes).size, [...world.query([MeshInstance])].length];
    const first = scenes.map(({ id }) => {
        select(id);
        const built = counts();
        world.step(1 / 60);
        return built;
    });
    for (const [i, { id, name }] of [...scenes.entries()].reverse()) {
        world.resource(Grab).outlined = 999;
        world.resource(GrabFeedback).marker = 999;
        select(id);
        expect(world.resource(GrabFeedback), name).toEqual(GrabFeedback.create());
        expect(world.resource(Grab), name).toEqual(Grab.create());
        expect(counts(), name).toEqual(first[i]!);
        world.step(0);
        expect(world.resource(Meshes).size, `${name} after presentation`).toBe(first[i]![0]!);
    }
});

test("Sensor Visit's ground is drawn without a body, and Box Stack's boxes share one mesh", () => {
    const { world } = app;
    const meshOf = world.storage(MeshInstance).mesh;
    select("sensor");
    const [handle] = [...world.resource(Meshes).entries()].find(
        ([, mesh]) => mesh.name === "Ground",
    )!;
    const ground = [...world.query([MeshInstance])].filter((eid) => meshOf.get(eid) === handle);
    expect(ground).toHaveLength(1);
    expect(world.has(ground[0]!, Body)).toBe(false);
    expect(world.has(ground[0]!, Shape)).toBe(false);
    select("boxStack");
    const handles = [...world.query([Body, MeshInstance])]
        .filter((eid) => world.storage(Body).type.get(eid) === BodyType.Dynamic)
        .map((eid) => meshOf.get(eid));
    expect(handles).toHaveLength(40);
    expect(new Set(handles).size).toBe(1);
});

for (const [scene, joint, motor, limit] of [
    ["revolute", RevoluteJoint, "enableMotor", "maxMotorTorque"],
    ["prismatic", PrismaticJoint, "enableMotor", "maxMotorForce"],
    ["wheel", WheelJoint, "enableSpinMotor", "maxSpinTorque"],
] as const)
    test(`${scene} keeps its motorized material while its motor is off or has no force`, () => {
        const { world } = app;
        select(scene);
        const body = [...world.query([Body, Shape])].find(
            (eid) => world.storage(Body).type.get(eid) === BodyType.Dynamic,
        )!;
        const eid = [...world.query([joint])][0]!;
        const before = world.get(body, MeshMaterial);
        const fields = world.storage(joint) as unknown as Record<
            string,
            { set(eid: number, value: number): void }
        >;
        for (const [field, value] of [
            [motor, 1],
            [motor, 0],
            [limit, 0],
        ] as const) {
            fields[field]!.set(eid, value);
            world.step(0);
            expect(world.get(body, MeshMaterial)).toEqual(before);
        }
    });
