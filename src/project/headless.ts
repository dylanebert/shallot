import { plugin } from "bun";
import { shallot } from "./bun";

await plugin(shallot({ root: process.cwd() }));
const { setupGlobals } = await import("@dylanebert/shallot/webgpu");
await setupGlobals();

// No page can show a GPU failure here, so one the engine has reported ends the run. The engine observes
// only its own devices and ignores a deliberate destroy; its promise settles after the error is printed.
const { observedDeviceError } = await import("../engine/runtime");
const { requestDevice } = GPUAdapter.prototype;
GPUAdapter.prototype.requestDevice = async function (descriptor) {
    const device = await requestDevice.call(this, descriptor);
    const end = () => void observedDeviceError(device)?.then(() => process.exit(1));
    device.addEventListener("uncapturederror", end);
    void device.lost.then(end);
    return device;
};
