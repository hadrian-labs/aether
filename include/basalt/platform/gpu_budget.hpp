// include/basalt/platform/gpu_budget.hpp - what the driver lets this process hold of a card whose memory it pages.
#pragma once

#include <cstdint>

namespace basalt::platform {

/// A process's share of one card under a driver that pages device memory (WDDM). `budget` falls by what other programs
/// take of the card; a process that holds more than the card can keep beside them has its memory moved out and in.
struct GpuBudget {
    uint64_t budget = 0, used = 0;
};

/// This process's budget on the card with the 8-byte `luid` the driver gives it. False where there is no such figure:
/// other systems than Windows, a card DXGI does not list.
bool gpu_memory_budget(const char* luid, GpuBudget& out);

}  // namespace basalt::platform
