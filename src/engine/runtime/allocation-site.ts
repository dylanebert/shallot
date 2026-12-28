// Each function isolates one WebGPU API expression for allocation-stack attribution.
export function createFrameEncoder(
    device: GPUDevice,
    descriptor: GPUCommandEncoderDescriptor,
): GPUCommandEncoder {
    return device.createCommandEncoder(descriptor);
}

export function finishFrameEncoder(encoder: GPUCommandEncoder): GPUCommandBuffer {
    return encoder.finish();
}

export function submitFrame(queue: GPUQueue, buffers: readonly GPUCommandBuffer[]): void {
    queue.submit(buffers);
}

export function submissionFence(queue: GPUQueue): Promise<void> {
    return queue.onSubmittedWorkDone();
}

export function continueSubmissionFence(
    fence: Promise<void>,
    complete: () => void,
    settle: () => void,
): void {
    fence.then(complete, settle);
}

export function beginRenderPass(encoder: GPUCommandEncoder, descriptor: GPURenderPassDescriptor) {
    return encoder.beginRenderPass(descriptor);
}

export function beginComputePass(encoder: GPUCommandEncoder, descriptor: GPUComputePassDescriptor) {
    return encoder.beginComputePass(descriptor);
}

export function setComputePipeline(
    pass: GPUComputePassEncoder,
    pipeline: GPUComputePipeline,
): void {
    pass.setPipeline(pipeline);
}

export function setComputeBindGroup(
    pass: GPUComputePassEncoder,
    index: number,
    group: GPUBindGroup,
): void {
    pass.setBindGroup(index, group);
}

export function dispatchWorkgroups(pass: GPUComputePassEncoder, x: number): void {
    pass.dispatchWorkgroups(x);
}

export function dispatchWorkgroups2(pass: GPUComputePassEncoder, x: number, y: number): void {
    pass.dispatchWorkgroups(x, y);
}

export function setIndexBuffer(
    pass: Pick<GPURenderPassEncoder, "setIndexBuffer">,
    buffer: GPUBuffer,
    format: GPUIndexFormat,
): void {
    pass.setIndexBuffer(buffer, format);
}

export function setViewport(
    pass: GPURenderPassEncoder,
    x: number,
    y: number,
    width: number,
    height: number,
    minDepth: number,
    maxDepth: number,
): void {
    pass.setViewport(x, y, width, height, minDepth, maxDepth);
}

export function drawIndexedIndirect(
    pass: Pick<GPURenderPassEncoder, "drawIndexedIndirect">,
    buffer: GPUBuffer,
    offset: number,
): void {
    pass.drawIndexedIndirect(buffer, offset);
}

export function setRenderPipeline(
    pass: Pick<GPURenderPassEncoder, "setPipeline">,
    pipeline: GPURenderPipeline,
): void {
    pass.setPipeline(pipeline);
}

export function setRenderBindGroup(
    pass: Pick<GPURenderPassEncoder, "setBindGroup">,
    index: number,
    group: GPUBindGroup,
): void {
    pass.setBindGroup(index, group);
}

export function draw(pass: Pick<GPURenderPassEncoder, "draw">, vertexCount: number): void {
    pass.draw(vertexCount);
}

export function endRenderPass(pass: GPURenderPassEncoder): void {
    pass.end();
}

export function endComputePass(pass: GPUComputePassEncoder): void {
    pass.end();
}

export function popAcquisitionScope(device: GPUDevice): Promise<GPUError | null> {
    return device.popErrorScope();
}

/** @internal */
export function continueAcquisitionScope(
    scope: Promise<GPUError | null>,
    settle: (error: GPUError | null) => void,
    rejected: (reason: unknown) => Promise<void>,
): void {
    scope.then(settle, rejected);
}

export const gpuAllocationExpressions = [
    {
        fn: createFrameEncoder,
        wrapperSite: "src/engine/runtime/allocation-site.ts:2:35",
        parameters: "device: GPUDevice, descriptor: GPUCommandEncoderDescriptor",
        returnType: "GPUCommandEncoder",
        returns: true,
        expression: "device.createCommandEncoder(descriptor)",
    },
    {
        fn: finishFrameEncoder,
        wrapperSite: "src/engine/runtime/allocation-site.ts:9:35",
        parameters: "encoder: GPUCommandEncoder",
        returnType: "GPUCommandBuffer",
        returns: true,
        expression: "encoder.finish()",
    },
    {
        fn: submitFrame,
        wrapperSite: "src/engine/runtime/allocation-site.ts:13:28",
        parameters: "queue: GPUQueue, buffers: readonly GPUCommandBuffer[]",
        returnType: "void",
        returns: false,
        expression: "queue.submit(buffers)",
    },
    {
        fn: submissionFence,
        wrapperSite: "src/engine/runtime/allocation-site.ts:17:32",
        parameters: "queue: GPUQueue",
        returnType: "Promise<void>",
        returns: true,
        expression: "queue.onSubmittedWorkDone()",
    },
    {
        fn: continueSubmissionFence,
        wrapperSite: "src/engine/runtime/allocation-site.ts:21:40",
        parameters: "fence: Promise<void>, complete: () => void, settle: () => void",
        returnType: "void",
        returns: false,
        expression: "fence.then(complete, settle)",
    },
    {
        fn: beginRenderPass,
        wrapperSite: "src/engine/runtime/allocation-site.ts:29:32",
        parameters: "encoder: GPUCommandEncoder, descriptor: GPURenderPassDescriptor",
        returnType: undefined,
        returns: true,
        expression: "encoder.beginRenderPass(descriptor)",
    },
    {
        fn: beginComputePass,
        wrapperSite: "src/engine/runtime/allocation-site.ts:33:33",
        parameters: "encoder: GPUCommandEncoder, descriptor: GPUComputePassDescriptor",
        returnType: undefined,
        returns: true,
        expression: "encoder.beginComputePass(descriptor)",
    },
    {
        fn: endRenderPass,
        wrapperSite: "src/engine/runtime/allocation-site.ts:107:30",
        parameters: "pass: GPURenderPassEncoder",
        returnType: "void",
        returns: false,
        expression: "pass.end()",
    },
    {
        fn: endComputePass,
        wrapperSite: "src/engine/runtime/allocation-site.ts:111:31",
        parameters: "pass: GPUComputePassEncoder",
        returnType: "void",
        returns: false,
        expression: "pass.end()",
    },
    {
        fn: drawInstances,
        wrapperSite: "src/engine/runtime/allocation-site.ts:254:30",
        parameters:
            "pass: GPURenderPassEncoder, vertexCount: number, instanceCount: number, firstInstance: number",
        returnType: "void",
        returns: false,
        expression: "pass.draw(vertexCount, instanceCount, 0, firstInstance)",
    },
    {
        fn: popAcquisitionScope,
        wrapperSite: "src/engine/runtime/allocation-site.ts:115:36",
        parameters: "device: GPUDevice",
        returnType: "Promise<GPUError | null>",
        returns: true,
        expression: "device.popErrorScope()",
    },
    {
        fn: continueAcquisitionScope,
        wrapperSite: "src/engine/runtime/allocation-site.ts:120:41",
        parameters:
            "scope: Promise<GPUError | null>, settle: (error: GPUError | null) => void, rejected: (reason: unknown) => Promise<void>",
        returnType: "void",
        returns: false,
        expression: "scope.then(settle, rejected)",
    },
] as const;

export function dispatchWorkgroupsIndirect(
    pass: GPUComputePassEncoder,
    buffer: GPUBuffer,
    offset: number,
): void {
    pass.dispatchWorkgroupsIndirect(buffer, offset);
}

export function dispatchWorkgroups3(
    pass: GPUComputePassEncoder,
    x: number,
    y: number,
    z: number,
): void {
    pass.dispatchWorkgroups(x, y, z);
}

/** @internal Render-bundle execution allocation site. */
export function executeRenderBundles(
    pass: GPURenderPassEncoder,
    bundles: readonly GPURenderBundle[],
): void {
    pass.executeBundles(bundles);
}

export function drawInstances(
    pass: GPURenderPassEncoder,
    vertexCount: number,
    instanceCount: number,
    firstInstance: number,
): void {
    pass.draw(vertexCount, instanceCount, 0, firstInstance);
}
