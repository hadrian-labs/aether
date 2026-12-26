// tests/kernels/packed_expert_ref.hpp - made-up packed experts, and packed_expert.hpp's format read bit by bit.
#pragma once

#include "basalt/kernels/packed_expert.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace packed_ref {

namespace pk = basalt::kernels::packed;

inline bool bit(const uint32_t* plane, int t) { return t >= 0 && (plane[t >> 5] >> (t & 31) & 1u); }

// The E2M1 code of position t of a run.
inline int code(const uint32_t* run, int t, bool is_long) {
    int i;
    if (is_long) i = bit(run, t) | bit(run + 8, t) << 1 | bit(run + 16, t) << 2 | bit(run + 24, t) << 3;
    else i = (bit(run, t - 2) ^ bit(run, t - 4)) | (bit(run, t) ^ bit(run, t - 5) ^ bit(run, t - 6)) << 1 | bit(run + 8, t) << 2 | bit(run + 16, t) << 3;
    return i >= 8 ? i - 8 : 8 | (7 - i);
}

inline std::vector<uint8_t> reference(const std::vector<uint8_t>& x) {
    std::vector<uint8_t> out(pk::kCardBytes, 0);
    const auto* f = reinterpret_cast<const uint32_t*>(x.data());
    const auto flag = [&](int u) { return f[u >> 5] >> (u & 31) & 1u; };
    size_t at = pk::kUnitsAt;
    std::vector<size_t> where(pk::kUnits);
    for (int m = 0; m < 2; ++m)
        for (int e = 0; e < 2; ++e)
            for (int u = m * pk::kFF; u < (m + 1) * pk::kFF; ++u)
                if (flag(u) == (unsigned) e) where[(size_t) u] = at, at += e ? pk::kUnitLong : pk::kUnitShort;
    if (at != x.size()) std::printf("FAIL the expert's size: %zu, not %zu\n", x.size(), at), std::exit(1);
    const auto step = [&](size_t part, int i, int w) { return reinterpret_cast<const uint16_t*>(x.data() + part)[i] >> (2 * w) & 3; };
    for (int u = 0; u < pk::kUnits; ++u)
        for (int t = 0; t < pk::kLatent; ++t) {
            const bool is_long = flag(u);
            const int run = t / 256, p = t % 256, c = code(reinterpret_cast<const uint32_t*>(x.data() + where[(size_t) u]) + run * (is_long ? 32 : 24), p, is_long);
            const int k = run * 256 + p / 32 * 32 + p % 32 % 4 * 8 + p % 32 / 4;   // the weight at this position
            if (u < pk::kFF) {
                uint8_t* const block = out.data() + (size_t) u * (pk::kLatent / 32 * 17) + k / 32 * 17;
                block[0] = (uint8_t) (x[pk::kBase1 + (size_t) u * 3 + run] - step(pk::kStep1, u * 3 + run, k % 256 / 32));
                block[1 + k % 16] |= (uint8_t) (k % 32 < 16 ? c : c << 4);
            } else {
                const int col = u - pk::kFF;
                uint8_t* const group = out.data() + pk::kUpBytes + (size_t) (col / 32) * pk::kLatent * 17;
                const uint8_t* const s = x.data() + pk::kScale2 + (size_t) (col / 256) * 3 * pk::kLatent + k;
                const int g = col % 256 / 32;
                group[k] = (uint8_t) (s[0] - (s[(size_t) (1 + g / 4) * pk::kLatent] >> (2 * (g % 4)) & 3));
                group[pk::kLatent + (size_t) (col % 32) * (pk::kLatent / 2) + k / 64 * 32 + k % 32] |= (uint8_t) (k % 64 < 32 ? c : c << 4);
            }
        }
    return out;
}

// Bases from `lo` on, `span` of them.
inline std::vector<uint8_t> made_up(std::mt19937& rng, double share, int lo = 3, int span = 240) {
    std::vector<uint8_t> x(pk::kUnitsAt);
    int is_long = 0;
    for (int u = 0; u < pk::kUnits; ++u)
        if (std::uniform_real_distribution<>(0, 1)(rng) < share) x[(size_t) u / 8] |= (uint8_t) (1 << u % 8), ++is_long;
    for (size_t i = pk::kFlagBytes; i < pk::kUnitsAt; ++i) {
        const bool base = i < pk::kStep1 || (i >= pk::kScale2 && (i - pk::kScale2) / pk::kLatent % 3 == 0);
        x[i] = (uint8_t) (base ? lo + (int) (rng() % (unsigned) span) : (int) (rng() & 255));
    }
    x.resize(pk::expert_bytes(is_long));
    for (size_t i = pk::kUnitsAt; i + 4 <= x.size(); i += 4) *reinterpret_cast<uint32_t*>(x.data() + i) = rng();
    return x;
}

}  // namespace packed_ref
