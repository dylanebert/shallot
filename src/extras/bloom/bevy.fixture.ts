import { readFileSync } from "node:fs";
import type { World } from "../../engine";

// Bevy b3bdd75be bloom.wesl: resolve WESL's FIRST_DOWNSAMPLE, UNIFORM_SCALE and
// USE_THRESHOLD conditionals by hand; functions guarded without braces may remain unused.
function shader(first: boolean): string {
    let code = readFileSync(new URL("./bevy/bloom.wesl", import.meta.url), "utf8");
    code = code.replace(/@if\(UNIFORM_SCALE\) \{([\s\S]*?)\} @else \{([\s\S]*?)\n\}/, "$1");
    code = code.replace(
        /@if\(FIRST_DOWNSAMPLE\) \{([\s\S]*?)\} @else \{([\s\S]*?)\n\}/,
        first ? "$1" : "$2",
    );
    code = code.replace(/@if\(FIRST_DOWNSAMPLE\)\n/g, "");
    code = code.replace("@if(USE_THRESHOLD)\n    sample = soft_threshold(sample);", "");
    return (
        readFileSync(new URL("./bevy/fullscreen_vertex_shader.wesl", import.meta.url), "utf8") +
        code
    );
}
// EffectPass has separate input and output. Compare its opaque NATURAL composite
// in shader arithmetic, not the rounding of fixed-function destination blending.
const composite = `
@group(0) @binding(3) var original: texture_2d<f32>;

@fragment
fn composite(@location(0) uv: vec2f, @builtin(position) position: vec4f) -> @location(0) vec4f {
    let scene = textureLoad(original, vec2i(position.xy), 0);
    let bloom = sample_input_3x3_tent(uv);
    const intensity = 0.15f;
    return vec4f(scene.rgb * (1.0 - intensity) + bloom * intensity, scene.a);
}`;

export async function bevyPipelines(world: World) {
    const device = world.gpu.device;
    const layout = device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: {} },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: {} },
        ],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const make = (first: boolean, entryPoint: string, blend?: GPUBlendState) => {
        const module = device.createShaderModule({ code: shader(first) + composite });
        return device.createRenderPipelineAsync({
            label: `bevy-bloom-${entryPoint}`,
            layout: pipelineLayout,
            vertex: { module, entryPoint: "fullscreen_vertex_shader" },
            fragment: { module, entryPoint, targets: [{ format: "rgba16float", blend }] },
        });
    };
    return {
        layout,
        first: await make(true, "downsample_first"),
        down: await make(false, "downsample"),
        composite: await make(false, "composite"),
        up: await make(false, "upsample", {
            color: { srcFactor: "constant", dstFactor: "one-minus-constant", operation: "add" },
            alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" },
        }),
    };
}
export async function renderBevy(
    world: World,
    pipelines: Awaited<ReturnType<typeof bevyPipelines>>,
    input: GPUTexture,
    output: GPUTexture,
) {
    const device = world.gpu.device;
    // bloom/mod.rs at NATURAL: max_mip_dimension tall, ilog2(max).max(2)-1 mips.
    const count = 8;
    const texture = device.createTexture({
        size: [Math.round((input.width * 512) / input.height), 512],
        mipLevelCount: count,
        format: "rgba16float",
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const views = Array.from({ length: count }, (_, mip) =>
        texture.createView({ baseMipLevel: mip, mipLevelCount: 1 }),
    );
    const buffer = device.createBuffer({
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(
        buffer,
        0,
        new Float32Array([0, 0, 0, 25000, 0, 0, 1, 1, 1, 1, input.width / input.height, 0]),
    );
    const sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
    const original = input.createView();
    const group = (view: GPUTextureView) =>
        device.createBindGroup({
            layout: pipelines.layout,
            entries: [
                { binding: 0, resource: view },
                { binding: 1, resource: sampler },
                { binding: 2, resource: { buffer } },
                { binding: 3, resource: original },
            ],
        });
    const encoder = device.createCommandEncoder();
    const render = (
        pipeline: GPURenderPipeline,
        input: GPUTextureView,
        output: GPUTextureView,
        blend?: number,
    ) => {
        const pass = encoder.beginRenderPass({
            colorAttachments: [
                { view: output, loadOp: blend === undefined ? "clear" : "load", storeOp: "store" },
            ],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group(input));
        if (blend !== undefined) pass.setBlendConstant({ r: blend, g: blend, b: blend, a: 1 });
        pass.draw(3);
        pass.end();
    };
    for (let mip = 0; mip < count; mip++)
        render(
            mip === 0 ? pipelines.first : pipelines.down,
            mip === 0 ? original : views[mip - 1]!,
            views[mip]!,
        );
    for (let mip = count - 1; mip > 0; mip--) {
        // Independently transcribed compute_blend_factor at NATURAL (high-pass term is 1).
        const factor = 0.15 + (1 - (1 - mip / 7) ** (1 / (1 - 0.95))) * 0.7 * (1 - 0.15);
        render(pipelines.up, views[mip]!, views[mip - 1]!, factor);
    }
    render(pipelines.composite, views[0]!, output.createView());
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    texture.destroy();
    buffer.destroy();
}
