// tests/core/card_squeeze_test.cpp - what is left of a card beside every program's memory (card_squeeze.hpp), on the figures
// Windows and NVML gave on two 16 GB RTX 5060 Ti, with 14,610 MiB of ours and a second program that takes more and more:
// the first card drives the screen, the second one nothing.
#include "basalt/core/card_squeeze.hpp"

#include <cstdio>

namespace {
constexpr int64_t M = 1 << 20;
int fail = 0;

struct Step {
    int64_t budget, used, card_free, want;
    const char* what;
};

template <int N> void card(const char* name, const Step (&steps)[N]) {
    int64_t past = basalt::core::CardSqueeze::kPast;
    for (const Step& s : steps) {
        const int64_t got = basalt::core::CardSqueeze::free_of((uint64_t) (s.budget * M), (uint64_t) (s.used * M), (uint64_t) (s.card_free * M), past) / M;
        if (got != s.want) std::printf("FAIL %s, %s: %lld MiB free, not %lld\n", name, s.what, (long long) got, (long long) s.want), ++fail;
    }
}
}  // namespace

int main() {
    card("a screen's card", {{15282, 110, 15739, 15739, "before the model"},
                             {15245, 14610, 1239, 1239, "the model alone"},
                             {14747, 14610, 738, 738, "500 taken"},
                             {14247, 14610, 238, 238, "1,000 taken"},
                             {13247, 14610, 262, -851, "2,000 taken: 262 is what the driver keeps free while it pages"}});
    card("a card beside it", {{15282, 110, 15937, 15937, "before the model"},
                              {15282, 14610, 1437, 1437, "the model alone"},
                              {14940, 14610, 836, 836, "600 taken"},
                              {14640, 14610, 536, 536, "900 taken"},
                              {14339, 14610, 236, 236, "1,200 taken"},
                              {14039, 14610, 14, -65, "1,500 taken"}});
    card("without a step between", {{15282, 14610, 1437, 1437, "the model alone"}, {14039, 14610, 14, -59, "1,500 taken"}});
    std::printf("card_squeeze_test: %s\n", fail ? "FAILED" : "PASS");
    return fail != 0;
}
