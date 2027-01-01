import { expect, setDefaultTimeout, test } from "bun:test";
import { Camera, MeshInstance, MeshMaterial, qRotate, Shape, Transform } from "@dylanebert/shallot";
import { Gizmo, Orbit } from "@dylanebert/shallot/extras";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { AppPlugin, Viewer } from "../src/app";
import { drawingBounds } from "../src/draw-set";
import { shapePresentation } from "../src/presentation";
import { sceneSwitcher } from "../src/sample";

setDefaultTimeout(TIMEOUT.node);

test("Large World's picker attaches meshes, materials and edges only to the floor boxes its draw query overlaps", async () => {
    const app = await openGpuApp({ plugins: [AppPlugin] });
    try {
        const world = app.world;
        const select = sceneSwitcher(world, world.resource(Viewer));
        const bodies = select("largeWorld");
        world.tick();
        world.step(0);
        await world.frameFence;
        const camera = [...world.query([Camera])][0]!;
        function assertDrawSet() {
            const pose = world.get(camera, Transform)!;
            const { lowerBound, upperBound } = drawingBounds(
                pose.translation,
                qRotate(...pose.rotation, 0, 0, -1),
                1,
                world.storage(Camera).fov.get(camera),
            );
            // Floor boxes stand in rows of 1000 along x, 10 m wide and side by side.
            const meets = (index: number, axis: "x" | "z") =>
                index * 10 - 5000 <= upperBound[axis] && index * 10 - 4990 >= lowerBound[axis];
            const expected = new Set(
                bodies.filter((_, i) => meets(Math.floor(i / 1000), "x") && meets(i % 1000, "z")),
            );
            for (const component of [MeshInstance, MeshMaterial, Gizmo]) {
                expect(new Set(world.query([Shape, component]))).toEqual(expected);
            }
            expect(expected.size).toBeGreaterThan(40_000);
            return expected;
        }
        const opening = assertDrawSet();
        expect(shapePresentation(world, opening.values().next().value!).edges).toHaveLength(12);
        world.storage(Orbit).pan.set(camera, 3000, 0, 0);
        world.step(1 / 60);
        await world.frameFence;
        const moved = assertDrawSet();
        expect([...opening].some((eid) => moved.has(eid))).toBe(false);
        select("boxStack");
        expect([...world.query([Shape, MeshInstance])]).toHaveLength(41);
    } finally {
        app.dispose();
    }
});
