// include/basalt/program/memory_release.hpp - the wait for memory that a program which has just ended still gives back.
#pragma once

#include <cstdint>
#include <functional>

namespace basalt::program {

inline constexpr int kReleasePauseMs = 250;
inline constexpr int kReleaseQuiet = 4;                   ///< pauses in a row without growth that end a wait once memory came back
inline constexpr int kReleaseMostMs = 60000;
inline constexpr uint64_t kReleaseStep = 128ull << 20;    ///< growth below this is other programs' coming and going

struct ReleaseWait {
    uint64_t bytes = 0;   ///< what came free
    int ms = 0;
};

/// A start sizes everything from one reading of the free memory, and a server that ended a moment ago can hold tens of GiB for
/// some seconds more. Reads `free_now` again after `pause(ms)`: one pause where nothing comes back, else until it stops coming.
inline ReleaseWait wait_for_release(const std::function<uint64_t()>& free_now, const std::function<void(int)>& pause) {
    ReleaseWait w;
    const uint64_t first = free_now();
    uint64_t high = first;
    int quiet = 0;
    while (w.ms < kReleaseMostMs) {
        pause(kReleasePauseMs);
        w.ms += kReleasePauseMs;
        const uint64_t now = free_now();
        if (now > high && now - high >= kReleaseStep) {
            high = now;
            quiet = 0;
        } else if (high == first || ++quiet >= kReleaseQuiet) {
            break;
        }
    }
    w.bytes = high - first;
    return w;
}

}  // namespace basalt::program
