#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <span>

#include "dawn/wire/Wire.h"

namespace shallot {

// Whole wire commands, the only data the two threads exchange.
struct Block {
    std::unique_ptr<std::byte[]> bytes;
    size_t size = 0;
};

// Collects wire commands into blocks. A command never spans two blocks: one larger than a block
// gets its own, so the wire neither splits nor reassembles it.
class BlockSerializer final : public dawn::wire::CommandSerializer {
  public:
    // `begin` runs when a command enters an empty block, `send` when a block is flushed.
    BlockSerializer(size_t blockSize,
                    std::function<void()> begin,
                    std::function<void(Block)> send);

    std::optional<std::span<volatile std::byte>> GetCommandSpace(size_t size) override;
    bool Flush() override;
    size_t GetMaximumAllocationSize() const override;

  private:
    const size_t mBlockSize;
    const std::function<void()> mBegin;
    const std::function<void(Block)> mSend;
    Block mBlock;
    size_t mCapacity = 0;
};

}  // namespace shallot
