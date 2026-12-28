/** A real device that is lost at the first popErrorScope once armed: `lost` resolves and the call
 * rejects, as a crashed Chromium GPU process does. */
export async function losableDevice(requiredFeatures: GPUFeatureName[], armed: boolean) {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("device-loss test has no adapter");
    const native = await adapter.requestDevice({ requiredFeatures });
    let resolve!: (info: GPUDeviceLostInfo) => void;
    const lost = new Promise<GPUDeviceLostInfo>((yes) => {
        resolve = yes;
    });
    const device = new Proxy(native, {
        get(target, key) {
            if (key === "lost") return lost;
            if (key === "popErrorScope" && armed)
                return () => {
                    resolve({ reason: "unknown", message: "driver hung" } as GPUDeviceLostInfo);
                    return Promise.reject(
                        new DOMException("Instance dropped in popErrorScope", "OperationError"),
                    );
                };
            const value = Reflect.get(target, key, target);
            return typeof value === "function" ? value.bind(target) : value;
        },
        set: (target, key, value) => Reflect.set(target, key, value, target),
    });
    return {
        device,
        arm() {
            armed = true;
        },
        destroy: () => native.destroy(),
    };
}
