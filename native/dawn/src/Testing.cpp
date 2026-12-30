#include "Testing.h"

#include <future>
#include <string>

#include "Mode.h"
#include "dawn/native/DawnNative.h"
#include "src/dawn/node/binding/GPUDevice.h"

namespace shallot {
namespace {

const wgpu::Device& Device(const Napi::Value& value) {
    wgpu::interop::Interface<wgpu::interop::GPUDevice> device(value.As<Napi::Object>());
    return *device.As<wgpu::binding::GPUDevice>();
}

void LoseDevice(const Napi::CallbackInfo& info) {
    const std::string message = info[1].ToString();
    WithNativeDevice(Device(info[0]), [message](WGPUDevice device) {
        dawn::native::GetProcs().deviceForceLoss(device, WGPUDeviceLostReason_Unknown,
                                                 {message.data(), message.size()});
    });
}

Napi::Value IsNativeDeviceLost(const Napi::CallbackInfo& info) {
    std::promise<bool> lost;
    WithNativeDevice(Device(info[0]), [&](WGPUDevice device) {
        const DawnProcTable& procs = dawn::native::GetProcs();
        WGPUAdapter adapter = procs.deviceGetAdapter(device);
        WGPUInstance instance = procs.adapterGetInstance(adapter);
        WGPUFutureWaitInfo wait = {procs.deviceGetLostFuture(device), false};
        procs.instanceWaitAny(instance, 1, &wait, 0);
        procs.instanceRelease(instance);
        procs.adapterRelease(adapter);
        lost.set_value(wait.completed);
    });
    return Napi::Boolean::New(info.Env(), lost.get_future().get());
}

}  // namespace

Napi::Object CreateTesting(Napi::Env env) {
    auto testing = Napi::Object::New(env);
    testing.Set("loseDevice", Napi::Function::New(env, LoseDevice));
    testing.Set("isNativeDeviceLost", Napi::Function::New(env, IsNativeDeviceLost));
    return testing;
}

}  // namespace shallot
