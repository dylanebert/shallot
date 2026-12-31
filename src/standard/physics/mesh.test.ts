import { expect, test } from "bun:test";
import { PhysicsMeshes } from "../../core/physics";
import { createApp } from "../../engine";
import { meshBuild } from "./geometry-builds";
import { createPhysicsMesh, destroyPhysicsMesh } from "./mesh";
import { StandardPhysicsPlugin } from "./runtime";

const definition = {
    name: "mesh",
    grid: { xCount: 4, zCount: 5, cellWidth: 0.3, materialCount: 3, identifyEdges: true },
};

test("mesh release refuses foreign and released builds and invalid definitions", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    const other = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const built = createPhysicsMesh(app.world, definition);
        expect(() => destroyPhysicsMesh(other.world, built)).toThrow("not live");
        destroyPhysicsMesh(app.world, built);
        expect(() => destroyPhysicsMesh(app.world, built)).toThrow("not live");
        expect(() =>
            createPhysicsMesh(app.world, {
                name: "invalid",
                vertices: new Float32Array(3),
                indices: new Uint32Array([0, 1, 2]),
            }),
        ).toThrow("past its");
    } finally {
        await other.dispose();
        await app.dispose();
    }
});

test("a released mesh report remains readable in full", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const report = createPhysicsMesh(app.world, definition);
        const expected = structuredClone(report);
        destroyPhysicsMesh(app.world, report);
        expect(report).toEqual(expected);
    } finally {
        await app.dispose();
    }
});

test("building after release returns a fresh report with equal data", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const first = createPhysicsMesh(app.world, definition);
        const expected = structuredClone(first);
        destroyPhysicsMesh(app.world, first);
        const rebuilt = createPhysicsMesh(app.world, definition);
        expect(rebuilt).not.toBe(first);
        expect(rebuilt).toEqual(expected);
        destroyPhysicsMesh(app.world, rebuilt);
    } finally {
        await app.dispose();
    }
});

test("explicit builds leave the registry's cached shape build unchanged", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const handle = app.world.resource(PhysicsMeshes).add(definition);
        const cached = meshBuild(app.world, handle)!;
        const before = JSON.stringify(cached);
        const first = createPhysicsMesh(app.world, definition);
        const second = createPhysicsMesh(app.world, definition);
        destroyPhysicsMesh(app.world, first);
        expect(meshBuild(app.world, handle)).toBe(cached);
        expect(JSON.stringify(cached)).toBe(before);
        expect(second.triangleCount).toBe(cached.triangles.length);
        destroyPhysicsMesh(app.world, second);
    } finally {
        await app.dispose();
    }
});
