import { expect, setDefaultTimeout, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuScene } from "../../../scripts/gpu.fixture";
import { Meshes, MeshInstance } from "../../core/mesh";
import {
    attachTexture,
    Camera,
    captureTexture,
    Tonemapping,
    TonemappingMethod,
} from "../../core/rendering";
import { Transform } from "../../core/transform";
import { validateMeshBindingOverrides } from "./forward";
import {
    MeshMaterial,
    MeshRenderPlugin,
    materialLayout,
    materialType,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const subject = gpuScene(
    import.meta.path,
    {
        defaults: false,
        plugins: [
            StandardRenderingPlugin,
            MeshRenderPlugin,
            {
                name: "OwnedMaterial",
                initialize(world) {
                    world.resource(material);
                },
            },
        ],
    },
    initialize,
);
const Color = d.struct({ value: d.vec3f });
const OwnedColor = {
    create: (world: import("../../engine").World) => ({
        color: world.gpu.root.createBuffer(Color, { value: d.vec3f(1, 0, 0) }).$usage("uniform"),
    }),
};
const layout = materialLayout(d.struct({ unused: d.f32 }), {
    color: { type: "uniform", struct: Color },
});
const material = materialType({
    name: "OwnedColor",
    layout,
    defaults: { unused: 0 },
    bindings: (world) => world.resource(OwnedColor),
    fragment: () => {
        "use gpu";
        return d.vec4f(layout.$.color.value, 1);
    },
});

function initialize(world: import("../../engine").World) {
    const mesh = world.resource(Meshes).add({
        name: "owned-color-quad",
        vertices: new Float32Array([
            -2, -2, 0, 0, 0, 0, 1, 0, 2, -2, 0, 1, 0, 0, 1, 0, 2, 2, 0, 1, 0, 0, 1, 1, -2, 2, 0, 0,
            0, 0, 1, 1,
        ]),
        indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
    });
    const eid = world.create();
    world.add(eid, Transform);
    world.add(eid, MeshInstance, { mesh });
    world.add(eid, MeshMaterial, world.resource(material).add({ unused: 0 }));
    const camera = world.create();
    world.add(camera, Transform, { translation: [0, 0, 5, 0] });
    world.add(camera, Camera);
    world.storage(Camera).antialias.set(camera, 0);
    world.add(camera, StandardRenderer);
    world.add(camera, Tonemapping, { method: TonemappingMethod.None });
    attachTexture(world, camera, { width: 8, height: 8 });
    return camera;
}

test("material owned uniforms resolve from live bindings and rebind after replacement", async () => {
    const { world, scene: camera } = subject();
    world.step(0);
    world.step(0);
    const first = (await captureTexture(world, camera)).rgba;
    const center = (4 * 8 + 4) * 4;
    expect(Array.from(first.subarray(center, center + 4))).toEqual([255, 0, 0, 255]);
    world.resource(OwnedColor).color = world.gpu.root
        .createBuffer(Color, { value: d.vec3f(0, 1, 0) })
        .$usage("uniform");
    world.step(0);
    const replaced = (await captureTexture(world, camera)).rgba;
    expect(Array.from(replaced.subarray(center, center + 4))).toEqual([0, 255, 0, 255]);
});

test("a mesh binding of the wrong usage or schema is refused by name", () => {
    const { world } = subject();
    const { root } = world.gpu;
    const { entries } = materialLayout(d.struct({ unused: d.f32 }), {
        color: { type: "uniform", struct: Color },
        list: { type: "storage", element: d.f32 },
        image: { type: "texture" },
    });
    const refusal = (overrides: Record<string, unknown>) => () =>
        validateMeshBindingOverrides({ entries }, overrides);
    const list = root.createBuffer(d.arrayOf(d.f32, 2)).$usage("storage");
    const color = root.createBuffer(Color).$usage("uniform");
    expect(refusal({ list, color })).not.toThrow();
    expect(refusal({ color: root.unwrap(list) })).not.toThrow();
    for (const [overrides, message] of [
        [{ list: root.createBuffer(d.arrayOf(d.f32, 2)) }, '"list" is missing storage usage'],
        [
            { list: root.createBuffer(d.arrayOf(d.u32, 2)).$usage("storage") },
            '"list" has the wrong storage schema',
        ],
        [
            { list: root.createBuffer(d.f32).$usage("storage") },
            '"list" has the wrong storage schema',
        ],
        [{ color: root.createBuffer(Color) }, '"color" is missing uniform usage'],
        [
            { color: root.createBuffer(d.vec4f).$usage("uniform") },
            '"color" has the wrong uniform schema',
        ],
        [{ image: list }, '"image" is not a buffer entry'],
    ] as const)
        expect(refusal(overrides)).toThrow(`mesh binding ${message}`);
});
