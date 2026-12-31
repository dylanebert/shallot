import { expect, setDefaultTimeout, spyOn, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import * as d from "typegpu/data";
import { gpuScene } from "../../../scripts/gpu.fixture";
import { Meshes, type MeshHandle } from "../../core/mesh";
import {
    attachTexture,
    Camera,
    CameraMode,
    captureTexture,
    DepthPrepass,
    Tonemapping,
    TonemappingMethod,
    Xform,
} from "../../core/rendering";
import { viewTargetsKey } from "../../core/rendering/targets";
import { Transform } from "../../core/transform";
import { probeTexture } from "../../engine";
import {
    AlphaPipelineKey,
    CullModeCode,
    DrawIndexedIndirect,
    Draws,
    MaterialPlugin,
    materialType,
    materialTypeId,
    StandardRenderer,
    StandardRenderingPlugin,
} from "./index";

setDefaultTimeout(TIMEOUT.gpu);
const FlatRow = d.struct({ color: d.vec4f });
const Flat = materialType({
    name: "CustomDrawFlat",
    parameters: FlatRow,
    defaults: { color: d.vec4f(0, 1, 0, 0.25) },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.parameters.color);
    },
});
const Blue = materialType({
    name: "CustomDrawBlue",
    parameters: FlatRow,
    defaults: { color: d.vec4f(0, 0, 1, 1) },
    fragment: (ctx) => {
        "use gpu";
        return d.vec4f(ctx.parameters.color);
    },
});
const SIDE = 8;
const subject = gpuScene(
    import.meta.path,
    {
        defaults: false,
        plugins: [StandardRenderingPlugin, MaterialPlugin(Flat), MaterialPlugin(Blue)],
    },
    (world) => {
        const { root, device } = world.gpu;
        // The stored depth is no copy source, so what this reads adds that use.
        const create = device.createTexture.bind(device);
        device.createTexture = (descriptor) =>
            create({
                ...descriptor,
                usage:
                    descriptor.format === "depth32float"
                        ? descriptor.usage | GPUTextureUsage.COPY_SRC
                        : descriptor.usage,
            });
        const camera = world.create();
        world.add(camera, Transform, { translation: [0, 0, 5] });
        world.add(camera, Camera, {
            mode: CameraMode.Orthographic,
            size: 1,
            antialias: 0,
            clearColor: 0xff0000,
        });
        world.add(camera, StandardRenderer);
        world.add(camera, DepthPrepass);
        world.add(camera, Tonemapping, { method: TonemappingMethod.None });
        attachTexture(world, camera, { width: SIDE, height: SIDE });
        const mesh = world.resource(Meshes).add({
            name: "custom-draw-quad",
            vertices: new Float32Array([
                -1, -1, 0, 0, 0, 0, 1, 0, 1, -1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, -1, 1, 0,
                0, 0, 0, 1, 1,
            ]),
            indices: new Uint32Array([0, 1, 2, 0, 2, 3]),
        });
        const indirect = root.createBuffer(DrawIndexedIndirect).$usage("indirect");
        const bindings = {
            eids: root.createBuffer(d.arrayOf(d.vec4u, 1), [d.vec4u(0, 0, 0, 0)]).$usage("storage"),
            globalTransforms: root
                .createBuffer(d.arrayOf(Xform, 1), [
                    { pos: d.vec3f(0), quat: d.vec4f(0, 0, 0, 1), scale: d.vec3f(1) },
                ])
                .$usage("storage"),
        };
        return { camera, mesh, indirect, bindings };
    },
    { warmFrame: false },
);

test("a draw registered again under its name draws with its new pipeline and material", async () => {
    const { world, scene } = subject();
    using _warn = spyOn(console, "warn").mockImplementation((message: string) => {
        if (!/^\[shallot\] Pipeline "/.test(message)) throw new Error(message);
    });
    // Its own instances, so nothing the renderer packs decides what it shows.
    const meshes = world.resource(Meshes);
    const mesh = meshes.add({
        ...meshes.get(scene.mesh)!,
        name: "custom-draw-own",
        bindings: scene.bindings,
    }) as MeshHandle;
    scene.indirect.write({
        indexCount: 6,
        instanceCount: 1,
        firstIndex: meshes.get(mesh)!.indexBase,
        baseVertex: 0,
        firstInstance: 0,
    });
    const show = async (alphaPipelineKey: number, cullMode?: number, type = Flat) => {
        world.resource(Draws).register({
            name: "own",
            material: { type: materialTypeId(world, type), material: 0 },
            alphaPipelineKey,
            ...(cullMode === undefined ? {} : { cullMode }),
            mesh,
            args: { indirect: scene.indirect },
        });
        world.step(0);
        const { rgba } = await captureTexture(world, scene.camera);
        const { texture } = world.resource(viewTargetsKey).depth.get(scene.camera)!;
        const depth = new Float32Array((await probeTexture(world, texture)).bytes);
        const at = 4 * SIDE + 4;
        return [...rgba.subarray(at * 4, at * 4 + 3), depth.filter((sample) => sample > 0).length];
    };
    // The color the center shows, and how many pixels of the depth prepass hold a surface. The row is opaque, so a masked
    // pipeline shows its color, but cuts its alpha from the prepass.
    const drawn = [0, 255, 0, SIDE * SIDE];
    const cut = [0, 255, 0, 0];
    const clear = [255, 0, 0, 0];
    expect(await show(AlphaPipelineKey.Mask)).toEqual(cut);
    expect(await show(AlphaPipelineKey.Opaque)).toEqual(drawn);
    expect(await show(AlphaPipelineKey.Mask)).toEqual(cut);
    expect(await show(AlphaPipelineKey.Opaque)).toEqual(drawn);
    expect(await show(AlphaPipelineKey.Opaque, undefined, Blue)).toEqual([0, 0, 255, SIDE * SIDE]);
    expect(await show(AlphaPipelineKey.Opaque, CullModeCode.Front)).toEqual(clear);
    expect(await show(AlphaPipelineKey.Mask, CullModeCode.Front)).toEqual(clear);
    expect(await show(AlphaPipelineKey.Mask, CullModeCode.Back)).toEqual(cut);
    expect(await show(AlphaPipelineKey.Opaque)).toEqual(drawn);
});
