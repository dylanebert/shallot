#pragma once

#include <webgpu/webgpu_cpp.h>

#include <functional>
#include <mutex>
#include <vector>

#include "Block.h"
#include "RenderThread.h"
#include "dawn/wire/WireClient.h"

namespace shallot {

// The JavaScript thread's side of the wire: the client, its objects and its callbacks.
//
// It installs the process's WebGPU procs, so a process has at most one. It is never destroyed: the
// client's destructor runs JavaScript callbacks, and JavaScript finalizers release client objects
// until the runtime is gone.
class Wire {
  public:
    // `wake` asks the JavaScript thread to call Pump soon. Any thread calls it.
    explicit Wire(std::function<void()> wake);
    ~Wire() = delete;

    wgpu::Instance CreateInstance(bool validateBackend);

    // Sends the commands written so far.
    void Flush();
    // Flushes, then runs the callbacks the render thread's replies complete.
    void Pump();
    // Runs `task` on the render thread with the device a client device stands for, null once the
    // server has released it. It flushes nothing, so `task` sees only what already crossed.
    void Send(const wgpu::Device& device, std::function<void(WGPUDevice)> task);
    // Stops the render thread. Commands it has not begun, and later ones, go nowhere.
    void Close();

  private:
    BlockSerializer mCommands;
    dawn::wire::WireClient mClient;
    // Held for good, because a reply for an instance the client has released is a fatal wire error.
    // unmap() settles a map before the server has answered it, so once the device's lost reply has
    // come nothing else need hold the instance until that answer.
    std::vector<wgpu::Instance> mInstances;
    bool mPumping = false;

    std::mutex mMutex;
    std::vector<Block> mReplies;

    RenderThread* const mThread;
};

}  // namespace shallot
