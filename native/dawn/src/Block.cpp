#include "Block.h"

#include <algorithm>
#include <limits>
#include <utility>

namespace shallot {

BlockSerializer::BlockSerializer(size_t blockSize,
                                 std::function<void()> begin,
                                 std::function<void(Block)> send)
    : mBlockSize(blockSize), mBegin(std::move(begin)), mSend(std::move(send)) {}

std::optional<std::span<volatile std::byte>> BlockSerializer::GetCommandSpace(size_t size) {
    if (size > mCapacity - mBlock.size) {
        Flush();
        mCapacity = std::max(size, mBlockSize);
        mBlock.bytes = std::make_unique_for_overwrite<std::byte[]>(mCapacity);
    }
    if (mBlock.size == 0) {
        mBegin();
    }
    std::span<volatile std::byte> space(mBlock.bytes.get() + mBlock.size, size);
    mBlock.size += size;
    return space;
}

bool BlockSerializer::Flush() {
    if (mBlock.size > 0) {
        mSend(std::exchange(mBlock, {}));
        mCapacity = 0;
    }
    return true;
}

size_t BlockSerializer::GetMaximumAllocationSize() const {
    return std::numeric_limits<size_t>::max();
}

}  // namespace shallot
