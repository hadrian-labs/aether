// include/basalt/core/packed_landing.hpp - packed experts (kernels/packed_expert.hpp) on their way to the card: they are copied
// into a small ring of buffers there and unpacked from it into their places, one buffer being filled while another is unpacked;
// or, a layer at a time, copied to the far end of the places themselves and unpacked from there front to back.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class PackedLanding {
public:
    struct Copy {
        const uint8_t* src;   ///< host memory
        size_t bytes;
        uint8_t* dst;         ///< kernels::packed::kCardBytes on the card
        bool pinned = true;   ///< `src` is page-locked: only then it may ride in a batched copy
    };
    PackedLanding() = default;
    ~PackedLanding() { close(); }
    PackedLanding(const PackedLanding&) = delete;
    PackedLanding& operator=(const PackedLanding&) = delete;

    /// The ring on the current card, for experts of at most `largest` bytes.
    bool open(size_t largest, std::string& err);
    void close();
    bool is_open() const { return ring_ != nullptr; }
    /// What open(largest) takes.
    static uint64_t ring_bytes(size_t largest) { return (uint64_t) kParts * kEach * stride(largest); }

    /// Queues the experts: work queued on `st` from now on finds them unpacked, and work already on it comes before any of
    /// them is written. The copies themselves run beside `st`; with `behind` they too wait for the work already on it.
    cudaError_t put(const Copy* copies, size_t n, cudaStream_t st, bool behind = false);
    /// The same for many experts at once without the ring: `copies` in the order of their places, which end at or before `end`.
    /// All are copied first, in one call, to lie packed right before `end`. Unpacking them in order never writes where a packed
    /// one still lies, for an unpacked place is larger: as many at a time as the gap in front of the first of them takes, the
    /// last few through the ring. Everything from the first place to `end` is written. The copies run beside `st` and start once
    /// every event of `after` has passed: those behind the last work that reads or writes that memory.
    cudaError_t put_in_place(const Copy* copies, size_t n, uint8_t* end, std::initializer_list<cudaEvent_t> after, cudaStream_t st);

private:
    static constexpr int kParts = 4;   ///< buffers
    static constexpr int kEach = 8;    ///< experts of the largest size a buffer holds
    static constexpr size_t stride(size_t bytes) { return (bytes + 255) / 256 * 256; }
    uint8_t* ring_ = nullptr;
    size_t part_bytes_ = 0;
    int next_ = 0;
    cudaStream_t copy_ = nullptr;
    cudaEvent_t landed_[kParts] = {}, freed_[kParts] = {}, behind_ = nullptr, all_landed_ = nullptr;
    cudaError_t put_locked(const Copy* copies, size_t n, cudaStream_t st, bool behind);
    std::mutex mu_;
    std::vector<void*> to_;
    std::vector<const void*> from_;
    std::vector<size_t> len_;
};

}  // namespace basalt::core
