// include/basalt/kernels/packed_unpack.hpp - packed experts (packed_expert.hpp) unpacked on the card.
#pragma once

#include "basalt/kernels/packed_expert.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels::packed {

struct Item {
    const uint8_t* src;   ///< a packed expert on the card, 32-byte aligned
    uint8_t* dst;         ///< its place, kCardBytes at a multiple of 4
};
constexpr int kBatch = 64;   ///< experts a launch
/// Queues the unpacking of `n` experts on `stream`; `items` is read before the call returns. A failed launch is returned and
/// stays the thread's last CUDA error; one from before the call is neither.
cudaError_t unpack(const Item* items, int n, cudaStream_t stream);

}  // namespace basalt::kernels::packed
