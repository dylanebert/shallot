import type { TgpuRoot } from "typegpu";
import { World } from "../ecs";
import type { WorldGpu } from "./gpu";

/** Creation calls that return what they were given, destroyable. */
export const creations = () => {
    const created: { call: string; descriptor: unknown; destroyed: boolean }[] = [];
    const create =
        (call: string, members: object = {}) =>
        (descriptor: { label?: string } = {}) => {
            const made = { call, descriptor, destroyed: false };
            created.push(made);
            return {
                // Some hosts leave these two unlabeled, whatever they were asked for.
                label: /Buffer|Texture/.test(call) ? "" : (descriptor.label ?? ""),
                destroy() {
                    made.destroyed = true;
                },
                ...members,
            };
        };
    const calls: Record<string, (descriptor?: { label?: string }) => unknown> = Object.fromEntries(
        [
            ...["createBuffer", "createTexture", "createSampler", "createShaderModule"],
            ...["createBindGroupLayout", "createPipelineLayout", "createBindGroup"],
            ...["createComputePipeline", "createRenderPipeline"],
        ].map((call) => [call, create(call)]),
    );
    for (const kind of ["Compute", "Render"])
        calls[`create${kind}PipelineAsync`] = async (descriptor) =>
            create(`create${kind}PipelineAsync`)(descriptor);
    return { created, calls };
};

/** A device's error scopes, events and loss without a GPU. It compiles and draws nothing. */
export function fakeDevice(members: Record<string, unknown> = {}) {
    const events = new EventTarget();
    const scopes: { error: unknown }[] = [];
    let lose!: (info: GPUDeviceLostInfo) => void;
    const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
        lose = resolve;
    });
    /** An error reaches the innermost scope open now, or the device's listeners. */
    const raise = (error: object): void => {
        const scope = scopes.at(-1);
        if (scope) {
            scope.error ??= error;
            return;
        }
        const event = new Event("uncapturederror", { cancelable: true });
        Object.defineProperty(event, "error", { value: error });
        events.dispatchEvent(event);
    };
    const device = {
        lost,
        features: new Set(),
        limits: {},
        addEventListener: events.addEventListener.bind(events),
        removeEventListener: events.removeEventListener.bind(events),
        pushErrorScope: () => void scopes.push({ error: null }),
        popErrorScope: async () => {
            const scope = scopes.pop();
            if (!scope) throw new Error("popErrorScope without a scope");
            return scope.error;
        },
        ...members,
    } as unknown as GPUDevice;
    return {
        device,
        raise,
        openScopes: () => scopes.length,
        lose: (reason: string, message: string) => lose({ reason, message } as GPUDeviceLostInfo),
    };
}

/** A World whose GPU context is `device`, without the wrapper `requestGPU` gives it. */
export function fakeGpuWorld(device: GPUDevice): World {
    const world = new World();
    world.attachGpu({
        device,
        frame: 0,
        root: {} as TgpuRoot,
        pending: () => 0,
        fences: { issued: 0, completed: 0 },
        sync: async () => {},
        adapter: { class: "unidentified", identity: "fake", reason: "a fixture, not an adapter" },
    } satisfies WorldGpu);
    return world;
}
