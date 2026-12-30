#include "RenderThread.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include "dawn/dawn_proc_table.h"
#include "dawn/native/DawnNative.h"

namespace shallot {
namespace {

// Dawn learns that the GPU finished only when asked, so this bounds how late that is seen.
constexpr std::chrono::microseconds kCompletionPoll(100);

constexpr size_t kReplyBlockSize = 4 * 1024;

// Whether the last processing left work that has not finished. Set through the server's own
// processing, which visits every instance.
thread_local bool tPending = false;

const DawnProcTable& ServerProcs() {
    static const DawnProcTable procs = [] {
        DawnProcTable table = dawn::native::GetProcs();
        table.instanceProcessEvents = [](WGPUInstance instance) {
            tPending |= dawn::native::InstanceProcessEvents(instance);
        };
        return table;
    }();
    return procs;
}

dawn::wire::WireServerDescriptor ServerDescriptor(dawn::wire::CommandSerializer* replies) {
    dawn::wire::WireServerDescriptor descriptor;
    descriptor.procs = &ServerProcs();
    descriptor.serializer = replies;
    descriptor.useSpontaneousCallbacks = true;
    return descriptor;
}

// The client is this process, so a command the server rejects is a defect here, not bad input.
void Handle(dawn::wire::WireServer& server, const Block& commands) {
    if (!server.HandleCommands({commands.bytes.get(), commands.size})) {
        fprintf(stderr, "The render thread could not read a Dawn wire command.\n");
        abort();
    }
}

}  // namespace

RenderThread::RenderThread(std::function<void(Block)> reply)
    // The server holds its own lock across each reply and flush, so worker threads may reply.
    : mReplies(kReplyBlockSize, [] {}, std::move(reply)),
      mServer(ServerDescriptor(&mReplies)),
      mThread(&RenderThread::Main, this) {}

void RenderThread::Stop() {
    {
        std::lock_guard lock(mMutex);
        if (mStopping) {
            return;
        }
        mStopping = true;
    }
    mChanged.notify_one();
    mThread.join();
}

void RenderThread::Send(Block commands) {
    Push({std::move(commands), nullptr});
}

void RenderThread::Send(Task task) {
    Push({{}, std::move(task)});
}

void RenderThread::Push(Work work) {
    {
        std::lock_guard lock(mMutex);
        if (mStopping) {
            return;
        }
        mWork.push_back(std::move(work));
    }
    mChanged.notify_one();
}

void RenderThread::Main() {
    while (true) {
        Work work;
        {
            std::unique_lock lock(mMutex);
            auto changed = [&] { return mStopping || !mWork.empty(); };
            if (tPending) {
                mChanged.wait_for(lock, kCompletionPoll, changed);
            } else {
                mChanged.wait(lock, changed);
            }
            if (mStopping) {
                return;
            }
            if (!mWork.empty()) {
                work = std::move(mWork.front());
                mWork.pop_front();
            }
        }
        if (work.task) {
            work.task(mServer);
        }
        // Handling a block, even an empty one, also processes every instance's events.
        tPending = false;
        Handle(mServer, work.commands);
    }
}

}  // namespace shallot
