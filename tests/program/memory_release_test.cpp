// The wait before a start: one pause where the free memory stands still, and to the end of a release where it grows.
#include "basalt/program/memory_release.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::program;

namespace {
int failed = 0;

void check(const char* what, const std::vector<uint64_t>& gib10, uint64_t bytes10, int pauses) {   // readings in tenths of a GiB; the last one stays
    size_t at = 0;
    int paused = 0;
    const uint64_t unit = (1ull << 30) / 10;
    const ReleaseWait w = wait_for_release([&] { return gib10[at < gib10.size() ? at : gib10.size() - 1] * unit; }, [&](int) { ++at; ++paused; });
    if (w.bytes == bytes10 * unit && paused == pauses && w.ms == pauses * kReleasePauseMs) return;
    std::fprintf(stderr, "FAIL: %s: %llu bytes in %d pauses\n", what, (unsigned long long) w.bytes, paused);
    ++failed;
}
}  // namespace

int main() {
    check("nothing comes back", {300}, 0, 1);
    check("no reading", {0}, 0, 1);
    check("memory is taken meanwhile", {300, 250, 200}, 0, 1);
    check("a little noise", {300, 301, 302}, 0, 1);
    check("a release to its end", {300, 400, 500, 900}, 600, 3 + kReleaseQuiet);
    check("a release with a gap", {300, 400, 400, 400, 900}, 600, 4 + kReleaseQuiet);
    check("slow growth adds up", {300, 310, 311, 312, 313, 314}, 14, 5 + kReleaseQuiet);
    std::vector<uint64_t> endless;
    for (uint64_t i = 0; i < 1000; ++i) endless.push_back(300 + 10 * i);
    const int most = kReleaseMostMs / kReleasePauseMs;
    check("never longer than the limit", endless, 10 * (uint64_t) most, most);
    if (failed == 0) std::printf("memory_release_test: OK\n");
    return failed == 0 ? 0 : 1;
}
