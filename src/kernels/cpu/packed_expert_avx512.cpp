// src/kernels/cpu/packed_expert_avx512.cpp - packed experts (packed_expert.hpp) on a processor with GFNI, decoded as they are read.
//
// 128 weights are decoded at once: their four planes are gathered so that each 8 bytes hold the same 8 positions of 2 x 64 weights,
// a bit transposition (GF2P8AFFINEQB of a constant by the data) turns them into two numbers a byte, and one permutation puts
// these in the weights' order. The arithmetic after it is that of mxfp4_avx512.cpp, operation for operation, so the outputs are
// those of the unpacked expert, bit for bit.
#include "basalt/kernels/packed_expert.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <array>
#include <bit>
#include <cstring>

namespace basalt::kernels::packed {
namespace {

constexpr int kMaxT = 8;            // tokens a pass
constexpr int kPairs = 4;           // 64 weights each, in a run
constexpr int kWords = kFF / 32;    // flag words of a matrix, and groups of 32 columns

using Bytes = std::array<uint8_t, 64>;
// Where byte 8 m + 7 - i of the gathered vector comes from: plane i's byte m of the half's first 64 weights; + 3 - i: of its last.
constexpr Bytes gather(int half) {
    Bytes x{};
    for (int m = 0; m < 8; ++m)
        for (int i = 0; i < 4; ++i) {
            const int at = (i >> 1) * 64 + (i & 1) * 32 + half * 16 + m;
            x[(size_t) (8 * m + 7 - i)] = (uint8_t) at;
            x[(size_t) (8 * m + 3 - i)] = (uint8_t) (at + 8);
        }
    return x;
}
// Weight k of 64 is bit (k % 8) * 4 + (k % 32) / 8 of word k / 32; the transposition leaves bit b at byte b.
constexpr Bytes in_order() {
    Bytes x{};
    for (int k = 0; k < 64; ++k) x[(size_t) k] = (uint8_t) (k / 32 * 32 + k % 8 * 4 + k % 32 / 8);
    return x;
}
alignas(64) constexpr Bytes kGather[2] = {gather(0), gather(1)};
alignas(64) constexpr Bytes kOrder = in_order();

struct Planes {
    __m512i lo, hi;   // planes 0 and 1, planes 2 and 3
};
template <bool Long> BASALT_FORCEINLINE Planes planes(const uint8_t* run) {
    if constexpr (Long) return {_mm512_loadu_si512(run), _mm512_loadu_si512(run + 64)};
    const __m256i u = _mm256_loadu_si256((const __m256i*) run), v = _mm256_alignr_epi32(u, _mm256_setzero_si256(), 7);
    const __m256i b0 = _mm256_xor_si256(_mm256_shldi_epi32(u, v, 2), _mm256_shldi_epi32(u, v, 4));
    const __m256i b1 = _mm256_ternarylogic_epi32(u, _mm256_shldi_epi32(u, v, 5), _mm256_shldi_epi32(u, v, 6), 0x96);
    return {_mm512_inserti64x4(_mm512_castsi256_si512(b0), b1, 1), _mm512_loadu_si512(run + 32)};
}
// The numbers of a half's 128 weights: byte k holds weight k's in its low half and weight 64 + k's in its high one.
BASALT_FORCEINLINE __m512i numbers(const Planes& p, int half) {
    const __m512i g = _mm512_permutex2var_epi8(p.lo, _mm512_load_si512(kGather[half].data()), p.hi);
    const __m512i t = _mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64((long long) 0x8040201008040201ull), g, 0);
    return _mm512_permutexvar_epi8(_mm512_load_si512(kOrder.data()), t);
}

// E8M0 scales, halved: the numbers' values below are doubled to be whole.
BASALT_FORCEINLINE __m512 half_scales(__m128i e8) {
    const __m512i e = _mm512_cvtepu8_epi32(e8);
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 low = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    if (low == 0) [[likely]] return _mm512_castsi512_ps(normal);
    return _mm512_castsi512_ps(_mm512_mask_sllv_epi32(normal, low, _mm512_set1_epi32(0x00200000), e));
}

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// Long units before each flag word of a matrix.
void ranks(const uint32_t* f, int (&before)[kWords + 1]) {
    before[0] = 0;
    for (int w = 0; w < kWords; ++w) before[w + 1] = before[w] + std::popcount(f[w]);
}

struct Unit {
    const uint8_t* at;
    bool is_long;
};
BASALT_FORCEINLINE Unit unit_at(const uint8_t* units, const uint32_t* f, const int (&before)[kWords + 1], int u) {
    const uint32_t w = f[u >> 5], bit = 1u << (u & 31);
    const int e = before[u >> 5] + std::popcount(w & (bit - 1));
    if (w & bit) return {units + (size_t) (kFF - before[kWords]) * kUnitShort + (size_t) e * kUnitLong, true};
    return {units + (size_t) (u - e) * kUnitShort, false};
}

// 64 values of a token: its bytes, their two blocks' scales, and -12 times the sums of 4, which the values' bias of 12 adds.
struct alignas(64) Act {
    __m512i a, bias;
    __m512 d;
};

template <int NT, bool Long>
BASALT_FORCEINLINE void up_row(const uint8_t* p, const uint8_t* base, const uint16_t* step, const Act* tk, float* const* out, int r) {
    const __m512i values = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 6, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 18, 20, 24));
    const __m512i low = _mm512_set1_epi8(15);
    __m512 acc[NT];
    for (auto& v : acc) v = _mm512_setzero_ps();
    for (int run = 0; run < kRuns; ++run, p += Long ? kRunLong : kRunShort) {
        const Planes pl = planes<Long>(p);
        // The run's 8 scales, each twice in a row and then in 4 pairs.
        const __m128i e = _mm_sub_epi8(_mm_set1_epi8((char) base[run]), _mm_cvtsi64_si128((long long) _pdep_u64(step[run], 0x0303030303030303ull)));
        const __m512 s = half_scales(e);
        for (int half = 0; half < 2; ++half) {
            const __m512i n = numbers(pl, half);
            for (int q = 0; q < 2; ++q, tk += NT) {
                const __m512i w = _mm512_shuffle_epi8(values, _mm512_and_si512(q ? _mm512_srli_epi16(n, 4) : n, low));
                const int b = 4 * half + 2 * q;
                const __m512 ws = _mm512_permutexvar_ps(_mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(b), _mm512_set1_epi32(b + 1)), s);
                for (int t = 0; t < NT; ++t)
                    acc[t] = _mm512_fmadd_ps(_mm512_mul_ps(tk[t].d, ws), _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(tk[t].bias, w, tk[t].a)), acc[t]);
            }
        }
    }
    for (int t = 0; t < NT; ++t) out[t][r] = hsum8(_mm256_add_ps(_mm512_castps512_ps256(acc[t]), _mm512_extractf32x8_ps(acc[t], 1)));
}

template <int NT> void up(const uint8_t* x, const void* const* act, float* const* out, int r0, int r1) {
    Act tk[kRuns * kPairs * NT];
    for (int i = 0; i < kRuns * kPairs; ++i)
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + 2 * i;
            Act& k = tk[i * NT + t];
            const auto scale = [](const block_q8_0& b) { return _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) b.d)))); };
            k.a = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[0].qs)), _mm256_loadu_si256((const __m256i*) y[1].qs), 1);
            k.d = _mm512_insertf32x8(_mm512_castps256_ps512(scale(y[0])), scale(y[1]), 1);
            k.bias = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(12), k.a));
        }
    const auto* f = reinterpret_cast<const uint32_t*>(x);
    int before[kWords + 1];
    ranks(f, before);
    const auto* step = reinterpret_cast<const uint16_t*>(x + kStep1);
    const int e0 = before[r0 >> 5] + std::popcount(f[r0 >> 5] & ((1u << (r0 & 31)) - 1));
    const uint8_t* p3 = x + kUnitsAt + (size_t) (r0 - e0) * kUnitShort;
    const uint8_t* pe = x + kUnitsAt + (size_t) (kFF - before[kWords]) * kUnitShort + (size_t) e0 * kUnitLong;
    for (int r = r0; r < r1; ++r) {
        if (f[r >> 5] >> (r & 31) & 1u) up_row<NT, true>(pe, x + kBase1 + (size_t) r * kRuns, step + (size_t) r * kRuns, tk, out, r), pe += kUnitLong;
        else up_row<NT, false>(p3, x + kBase1 + (size_t) r * kRuns, step + (size_t) r * kRuns, tk, out, r), p3 += kUnitShort;
    }
}

template <int NT, bool Long>
BASALT_FORCEINLINE void column(const uint8_t* run, int half, const float* const* h, int c, __m512 (&g)[NT][8]) {
    const __m512i values = _mm512_broadcast_i32x4(_mm_setr_epi8(-12, -8, -6, -4, -3, -2, -1, 0, 0, 1, 2, 3, 4, 6, 8, 12)), low = _mm512_set1_epi8(15);
    const __m512i n = numbers(planes<Long>(run), half);
    const __m512i w[2] = {_mm512_shuffle_epi8(values, _mm512_and_si512(n, low)),
                          _mm512_shuffle_epi8(values, _mm512_and_si512(_mm512_srli_epi16(n, 4), low))};
    __m512 v[8];
    for (int i = 0; i < 2; ++i) {
        v[4 * i + 0] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_castsi512_si128(w[i])));
        v[4 * i + 1] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w[i], 1)));
        v[4 * i + 2] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w[i], 2)));
        v[4 * i + 3] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(w[i], 3)));
    }
    for (int t = 0; t < NT; ++t) {
        const __m512 a = _mm512_set1_ps(h[t][c]);
        for (int k = 0; k < 8; ++k) g[t][k] = _mm512_fmadd_ps(v[k], a, g[t][k]);
    }
}

template <int NT> void down(const uint8_t* x, const float* const* h, float* const* out, int r0, int r1) {
    const auto* f1 = reinterpret_cast<const uint32_t*>(x);
    const uint32_t* f = f1 + kWords;
    int before[kWords + 1], n1 = 0;
    ranks(f, before);
    for (int w = 0; w < kWords; ++w) n1 += std::popcount(f1[w]);
    const uint8_t* units = x + kUnitsAt + (size_t) (kFF - n1) * kUnitShort + (size_t) n1 * kUnitLong;

    // The columns some token needs, in order; a NaN counts as needed, as in the unpacked rows.
    struct Col {
        const uint8_t* at;
        uint16_t c;
        bool is_long;
    };
    thread_local Col cols[kFF];
    int groups[kWords], ends[kWords], n_groups = 0, n = 0;
    for (int cg = 0; cg < kWords; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* hp = h[t] + cg * 32;
            mask |= (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(hp), _mm512_setzero_ps(), _CMP_NEQ_UQ) |
                    (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(hp + 16), _mm512_setzero_ps(), _CMP_NEQ_UQ) << 16;
        }
        if (!mask) continue;
        for (; mask; mask &= mask - 1) {
            const int c = cg * 32 + std::countr_zero(mask);
            const Unit u = unit_at(units, f, before, c);
            cols[n++] = {u.at, (uint16_t) c, u.is_long};
        }
        groups[n_groups] = cg;
        ends[n_groups++] = n;
    }

    constexpr int kAhead = 24;   // columns to prefetch
    for (int row = r0; row < r1; row += 128) {
        const int run = row >> 8, half = row >> 7 & 1;
        const auto at = [&](const Col& c) { return c.at + (size_t) run * (c.is_long ? kRunLong : kRunShort); };
        const auto prefetch = [&](const Col& c) {
            const char* p = (const char*) at(c);
            _mm_prefetch(p, _MM_HINT_T0);
            _mm_prefetch(p + 64, _MM_HINT_T0);
            if (c.is_long) _mm_prefetch(p + 127, _MM_HINT_T0);
        };
        for (int i = 0; i < kAhead && i < n; ++i) prefetch(cols[i]);
        __m512 acc[NT][8];
        for (auto& t : acc)
            for (auto& v : t) v = _mm512_setzero_ps();
        for (int j = 0, i = 0; j < n_groups; ++j) {
            __m512 g[NT][8];
            for (auto& t : g)
                for (auto& v : t) v = _mm512_setzero_ps();
            for (; i < ends[j]; ++i) {
                if (i + kAhead < n) prefetch(cols[i + kAhead]);
                if (cols[i].is_long) column<NT, true>(at(cols[i]), half, h, cols[i].c, g);
                else column<NT, false>(at(cols[i]), half, h, cols[i].c, g);
            }
            const int cg = groups[j], at2 = cg & 3;
            const uint8_t* base = x + kScale2 + (size_t) (cg >> 3) * 3 * kLatent + row;
            const uint8_t* step = base + (size_t) (1 + (cg >> 2 & 1)) * kLatent;
            for (int i64 = 0; i64 < 2; ++i64) {
                const __m512i d = _mm512_and_si512(_mm512_srl_epi16(_mm512_loadu_si512(step + 64 * i64), _mm_cvtsi32_si128(2 * at2)), _mm512_set1_epi8(3));
                const __m512i e = _mm512_sub_epi8(_mm512_loadu_si512(base + 64 * i64), d);
                const __m512 s[4] = {half_scales(_mm512_castsi512_si128(e)), half_scales(_mm512_extracti32x4_epi32(e, 1)),
                                     half_scales(_mm512_extracti32x4_epi32(e, 2)), half_scales(_mm512_extracti32x4_epi32(e, 3))};
                for (int t = 0; t < NT; ++t)
                    for (int k = 0; k < 4; ++k) acc[t][4 * i64 + k] = _mm512_fmadd_ps(g[t][4 * i64 + k], s[k], acc[t][4 * i64 + k]);
            }
        }
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < 8; ++k) _mm512_storeu_ps(out[t] + row + 16 * k, acc[t][k]);
    }
}

template <int NT> void up_some(const uint8_t* x, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if constexpr (NT > 1)
        if (nt < NT) return up_some<NT - 1>(x, act, nt, out, r0, r1);
    up<NT>(x, act, out, r0, r1);
}
template <int NT> void down_some(const uint8_t* x, const float* const* h, int nt, float* const* out, int r0, int r1) {
    if constexpr (NT > 1)
        if (nt < NT) return down_some<NT - 1>(x, h, nt, out, r0, r1);
    down<NT>(x, h, out, r0, r1);
}

}  // namespace

void up_rows_gfni(const uint8_t* expert, const void* const* act, int nt, float* const* out, int r0, int r1) {
    for (int t = 0; t < nt; t += kMaxT) up_some<kMaxT>(expert, act + t, nt - t, out + t, r0, r1);
}

void down_rows_gfni(const uint8_t* expert, const float* const* h, int nt, float* const* out, int r0, int r1) {
    constexpr int kDownT = 6;
    for (int t = 0; t < nt; t += kDownT) down_some<kDownT>(expert, h + t, nt - t, out + t, r0, r1);
}

}  // namespace basalt::kernels::packed
