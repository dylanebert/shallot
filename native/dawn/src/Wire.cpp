#include "Wire.h"

#include <cstdio>
#include <cstdlib>
#include <utility>

#include "dawn/dawn_proc.h"
#include "dawn/native/DawnNative.h"

namespace shallot {
namespace {

constexpr size_t kCommandBlockSize = 256 * 1024;

Wire* gWire = nullptr;

// The client's procs, with the calls that cross without waiting for the end of the turn. The render
// thread stops only between blocks, so each call that compiles ends one: a process exiting then
// waits for one compile, not for all that a block could hold.
const DawnProcTable& ClientProcs() {
    static const DawnProcTable procs = [] {
        DawnProcTable table = dawn::wire::client::GetProcs();
        table.queueSubmit = [](WGPUQueue queue, size_t count, const WGPUCommandBuffer* commands) {
            dawn::wire::client::GetProcs().queueSubmit(queue, count, commands);
            gWire->Flush();
        };
        table.deviceCreateShaderModule = [](WGPUDevice device,
                                            const WGPUShaderModuleDescriptor* descriptor) {
            auto* created =
                dawn::wire::client::GetProcs().deviceCreateShaderModule(device, descriptor);
            gWire->Flush();
            return created;
        };
        table.deviceCreateComputePipeline = [](WGPUDevice device,
                                               const WGPUComputePipelineDescriptor* descriptor) {
            auto* created =
                dawn::wire::client::GetProcs().deviceCreateComputePipeline(device, descriptor);
            gWire->Flush();
            return created;
        };
        table.deviceCreateRenderPipeline = [](WGPUDevice device,
                                              const WGPURenderPipelineDescriptor* descriptor) {
            auto* created =
                dawn::wire::client::GetProcs().deviceCreateRenderPipeline(device, descriptor);
            gWire->Flush();
            return created;
        };
        table.instanceProcessEvents = [](WGPUInstance instance) {
            gWire->Pump();
            dawn::wire::client::GetProcs().instanceProcessEvents(instance);
        };
        return table;
    }();
    return procs;
}

dawn::wire::WireClientDescriptor ClientDescriptor(dawn::wire::CommandSerializer* serializer) {
    dawn::wire::WireClientDescriptor descriptor;
    descriptor.serializer = serializer;
    return descriptor;
}

}  // namespace

Wire::Wire(std::function<void()> wake)
    // Waking on the first command flushes at the end of the turn whatever nothing else flushes: an
    // invalid call, a release or a destroy.
    : mCommands(kCommandBlockSize,
                wake,
                [this](Block block) { mThread->Send(std::move(block)); }),
      mClient(ClientDescriptor(&mCommands)),
      mThread(new RenderThread([this, wake](Block block) {
          {
              std::lock_guard lock(mMutex);
              mReplies.push_back(std::move(block));
          }
          wake();
      })) {
    gWire = this;
    dawnProcSetProcs(&ClientProcs());
}

wgpu::Instance Wire::CreateInstance(bool validateBackend) {
    // Without a descriptor the client reports no WGSL language features.
    const WGPUInstanceDescriptor clientDescriptor = WGPU_INSTANCE_DESCRIPTOR_INIT;
    dawn::wire::ReservedInstance reserved = mClient.ReserveInstance(&clientDescriptor);
    Flush();
    mThread->Send([handle = reserved.handle, validateBackend](dawn::wire::WireServer& server) {
        dawn::native::DawnInstanceDescriptor dawnDescriptor;
        if (validateBackend) {
            dawnDescriptor.backendValidationLevel = dawn::native::BackendValidationLevel::Full;
        }
        wgpu::InstanceDescriptor descriptor;
        descriptor.nextInChain = &dawnDescriptor;
        dawn::native::Instance instance(&descriptor);
        server.InjectInstance(instance.Get(), handle);
    });
    return mInstances.emplace_back(wgpu::Instance::Acquire(reserved.instance));
}

void Wire::Flush() {
    mCommands.Flush();
}

void Wire::Pump() {
    Flush();
    // A callback may run a nested event loop, and the client cannot read replies recursively.
    if (mPumping) {
        return;
    }
    mPumping = true;
    std::vector<Block> replies;
    {
        std::lock_guard lock(mMutex);
        replies.swap(mReplies);
    }
    for (const Block& reply : replies) {
        if (!mClient.HandleCommands({reply.bytes.get(), reply.size})) {
            fprintf(stderr, "The JavaScript thread could not read a Dawn wire reply.\n");
            abort();
        }
    }
    mPumping = false;
}

void Wire::Send(const wgpu::Device& device, std::function<void(WGPUDevice)> task) {
    dawn::wire::Handle handle = mClient.GetWireHandle(device.Get());
    mThread->Send([handle, task = std::move(task)](dawn::wire::WireServer& server) {
        task(server.GetDevice(handle.id, handle.generation));
    });
}

void Wire::Close() {
    mThread->Stop();
}

}  // namespace shallot
