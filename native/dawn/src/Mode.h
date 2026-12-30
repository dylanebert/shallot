#pragma once

#include <webgpu/webgpu_cpp.h>

#include <functional>

#include "src/dawn/node/binding/Flags.h"
#include "src/dawn/node/interop/NodeAPI.h"

namespace shallot {

// Creates the instance behind one `navigator.gpu`. The first call settles for the whole process
// whether Dawn runs inline or, under the flag `thread=render`, on a render thread, because Dawn's
// procs are process-wide. Throws in JavaScript and returns null for a later call that asks for the
// other mode, and for a flag the wire cannot carry.
wgpu::Instance CreateInstance(Napi::Env env, const wgpu::binding::Flags& flags);

// Runs `task` where the device's dawn::native calls belong: at once when inline, else on the
// render thread.
void WithNativeDevice(const wgpu::Device& device, std::function<void(WGPUDevice)> task);

}  // namespace shallot
