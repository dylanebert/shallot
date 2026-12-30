#pragma once

#include "src/dawn/node/interop/NodeAPI.h"

namespace shallot {

// What an oracle needs from beneath the binding, which settles `device.lost` itself:
// - loseDevice(device, message): dawn::native loses the device
// - isNativeDeviceLost(device): whether dawn::native has lost or destroyed it, waiting for the
//   render thread to answer
Napi::Object CreateTesting(Napi::Env env);

}  // namespace shallot
