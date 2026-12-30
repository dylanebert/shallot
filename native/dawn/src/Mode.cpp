#include "Mode.h"

#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

#include "Wire.h"
#include "dawn/dawn_proc.h"
#include "dawn/native/DawnNative.h"
#include "src/dawn/node/binding/TogglesLoader.h"

namespace shallot {
namespace {

enum class Mode { Unset, Inline, Render };

// Two JavaScript threads may create at once.
std::mutex gModeMutex;
Mode gMode = Mode::Unset;

// Render mode only. The JavaScript thread is known by its id, because a thread that loads the addon
// again gets another napi_env. The id may be reused once the thread has ended, but by then the wire
// is closed.
Wire* gWire = nullptr;
std::thread::id gWireThread;
bool gWireClosed = false;

// The queued call into JavaScript. Never destroyed: Dawn's workers wake it until the process is
// gone. Without a function there is no JavaScript left to call.
struct Pump {
    std::mutex mutex;
    napi_threadsafe_function function = nullptr;
    bool queued = false;
};
Pump& gPump = *new Pump();

void Wake() {
    std::lock_guard lock(gPump.mutex);
    if (gPump.function && !gPump.queued) {
        gPump.queued = true;
        napi_call_threadsafe_function(gPump.function, nullptr, napi_tsfn_nonblocking);
    }
}

void PumpFromJS(napi_env env, napi_value, void*, void*) {
    {
        std::lock_guard lock(gPump.mutex);
        gPump.queued = false;
    }
    if (env) {
        Napi::HandleScope scope(env);
        gWire->Pump();
    }
}

void CloseWire(void*) {
    gWire->Close();
    {
        std::lock_guard lock(gModeMutex);
        gWireClosed = true;
    }
    std::lock_guard lock(gPump.mutex);
    napi_release_threadsafe_function(std::exchange(gPump.function, nullptr), napi_tsfn_abort);
}

void StartWire(Napi::Env env) {
    napi_create_threadsafe_function(env, nullptr, nullptr, Napi::String::New(env, "dawn-wire"), 0,
                                    1, nullptr, nullptr, nullptr, PumpFromJS, &gPump.function);
    // A quiet device does not keep the process alive.
    napi_unref_threadsafe_function(env, gPump.function);
    gWireThread = std::this_thread::get_id();
    gWire = new Wire(Wake);
    napi_add_env_cleanup_hook(env, CloseWire, nullptr);
    // Bun runs no cleanup hook on process.exit(), and the thread must not run while the process's
    // statics are destroyed.
    std::atexit([] { gWire->Close(); });
}

wgpu::Instance CreateInlineInstance(const wgpu::binding::Flags& flags, bool validateBackend) {
    wgpu::binding::TogglesLoader toggles(flags);
    wgpu::DawnTogglesDescriptor togglesDescriptor = toggles.GetDescriptor();
    dawn::native::DawnInstanceDescriptor dawnDescriptor;
    if (validateBackend) {
        dawnDescriptor.backendValidationLevel = dawn::native::BackendValidationLevel::Full;
    }
    togglesDescriptor.nextInChain = &dawnDescriptor;
    wgpu::InstanceDescriptor descriptor;
    descriptor.nextInChain = &togglesDescriptor;
    return wgpu::Instance(dawn::native::Instance(&descriptor).Get());
}

}  // namespace

wgpu::Instance CreateInstance(Napi::Env env, const wgpu::binding::Flags& flags) {
    auto refuse = [&](const std::string& reason) {
        Napi::Error::New(env, reason).ThrowAsJavaScriptException();
        return wgpu::Instance();
    };

    std::lock_guard lock(gModeMutex);
    const std::string thread = flags.Get("thread").value_or("inline");
    if (thread != "inline" && thread != "render") {
        return refuse("Unknown flag thread=" + thread + "; use thread=inline or thread=render.");
    }
    const Mode mode = thread == "render" ? Mode::Render : Mode::Inline;
    if (gMode != Mode::Unset && gMode != mode) {
        return refuse("This process already runs Dawn with thread=" +
                      std::string(gMode == Mode::Render ? "render" : "inline") +
                      ", so it cannot create a GPU with thread=" + thread + ".");
    }
    if (flags.Get("adapter")) {
        return refuse("adapter is not supported; choose with requestAdapter's options.");
    }
    if (mode == Mode::Render) {
        for (const char* flag : {"enable-dawn-features", "disable-dawn-features"}) {
            if (flags.Get(flag)) {
                return refuse(std::string(flag) + " needs thread=inline.");
            }
        }
        if (gWireClosed) {
            return refuse("The render thread stopped with the JavaScript thread it served.");
        }
        if (gWire && gWireThread != std::this_thread::get_id()) {
            return refuse("The render thread already serves another JavaScript thread.");
        }
    }

    const auto validate = flags.Get("validate");
    const bool validateBackend = validate == "1" || validate == "true";
    const bool first = std::exchange(gMode, mode) == Mode::Unset;
    if (mode == Mode::Inline) {
        if (first) {
            dawnProcSetProcs(&dawn::native::GetProcs());
        }
        return CreateInlineInstance(flags, validateBackend);
    }
    if (first) {
        StartWire(env);
    }
    return gWire->CreateInstance(validateBackend);
}

void WithNativeDevice(const wgpu::Device& device, std::function<void(WGPUDevice)> task) {
    if (gMode == Mode::Render) {
        gWire->Send(device, std::move(task));
    } else {
        task(device.Get());
    }
}

}  // namespace shallot
