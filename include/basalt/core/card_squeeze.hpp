// include/basalt/core/card_squeeze.hpp - how much of the card other programs need back from this process.
//
// A plan counts the card's room once, at the start. Under a driver that pages device memory (WDDM) another program can
// take that room later: nothing fails, but the driver then moves this process's memory out and in at every use, and a
// model reads and writes 10 to 20 times slower. The driver's budget shows it the moment it happens.
#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/gpu_budget.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace basalt::core {

class CardSqueeze {
public:
    /// The card's memory this process leaves unused, below which a paging card slows to a crawl.
    static constexpr int64_t kSpare = 256ll << 20;
    /// What a card holds past the budget at most, until read() learns less (506 and 600 MiB measured on 16 GB cards).
    static constexpr int64_t kPast = 512ll << 20;

    /// Reads the current device, before the model takes its memory.
    void open() {
        on_ = false;
        int d = 0;
        cudaDeviceProp p{};
        if (!basalt::platform::gpu_memory_pages() || current_device_integrated() || cudaGetDevice(&d) != cudaSuccess ||
            cudaGetDeviceProperties(&p, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        std::memcpy(luid_, p.luid, sizeof luid_);
        device_ = d;
        past_ = kPast;
        int64_t free_b = 0;
        on_ = read(free_b);
    }
    bool on() const { return on_; }

    /// The bytes this process has to give back for every program's memory to stay on the card beside kSpare; negative:
    /// the bytes it could take. 0 when the driver gives no budget.
    int64_t over() {
        int64_t free_b = 0;
        return on_ && read(free_b) ? kSpare - free_b : 0;
    }

    /// The card's free memory beside every program's: the card's own figure while all of it fits, and below zero what does
    /// not fit, which only the budget shows (the card's figure stays near zero then). `past`: how much more than the budget
    /// the card holds, learnt while it all fits; the budget is capped and starts to fall only after another program's first
    /// few hundred MiB, so the smallest reading is the true one.
    static int64_t free_of(uint64_t budget, uint64_t used, uint64_t card_free, int64_t& past) {
        const int64_t beside = (int64_t) budget - (int64_t) used;
        if ((int64_t) card_free > 2 * kSpare) past = std::min(past, std::max<int64_t>((int64_t) card_free - beside, 0));
        return beside + past < 0 ? beside + past : (int64_t) card_free;
    }

private:
    bool read(int64_t& free_b) {
        int was = 0;
        size_t card_free = 0, total = 0;
        basalt::platform::GpuBudget b;
        if (!basalt::platform::gpu_memory_budget(luid_, b) || cudaGetDevice(&was) != cudaSuccess) return false;
        if (was != device_) cudaSetDevice(device_);
        const bool ok = nvml_device_memory(card_free, total);
        if (was != device_) cudaSetDevice(was);
        if (ok) free_b = free_of(b.budget, b.used, card_free, past_);
        return ok;
    }

    char luid_[8] = {};
    int device_ = 0;
    int64_t past_ = 0;
    bool on_ = false;
};

}  // namespace basalt::core
