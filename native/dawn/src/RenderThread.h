#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include "Block.h"
#include "dawn/wire/WireServer.h"

namespace shallot {

// The thread that runs the wire server. Every dawn::native call and all of its event processing
// happen here.
//
// It is never destroyed, nor is its server: Dawn's workers may reply until the process is gone.
class RenderThread {
  public:
    using Task = std::function<void(dawn::wire::WireServer&)>;

    // `reply` receives the server's commands. Dawn's own worker threads also call it.
    explicit RenderThread(std::function<void(Block)> reply);
    ~RenderThread() = delete;

    // Finishes the block or task at hand and joins. What was sent after it never runs, and a
    // second call does nothing.
    void Stop();

    // Commands and tasks run in the order they were sent, until Stop.
    void Send(Block commands);
    void Send(Task task);

  private:
    struct Work {
        Block commands;
        Task task;
    };

    void Push(Work work);
    void Main();

    std::mutex mMutex;
    std::condition_variable mChanged;
    std::deque<Work> mWork;
    bool mStopping = false;

    BlockSerializer mReplies;
    dawn::wire::WireServer mServer;

    // Last, so the thread starts after the state it reads.
    std::thread mThread;
};

}  // namespace shallot
