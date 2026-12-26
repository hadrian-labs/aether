// src/kernels/cpu/packed_expert_avx2.cpp - packed experts (packed_expert.hpp) on processors without GFNI: a few rows, or the needed
// columns of a few rows, are unpacked to MXFP4 in the thread's own cache and read by the MXFP4 rows there, whose outputs these
// therefore are.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/packed_expert.hpp"
#include "basalt/platform/compiler.hpp"

#include <immintrin.h>

#include <bit>
#include <cstring>

namespace basalt::kernels::packed {
namespace {

constexpr int kWords = kFF / 32;
constexpr size_t kRowBytes = kLatent / 32 * 17;

// The E2M1 codes of a run's 8 words: nibble j of z[g]'s word w is weight 32 w + 8 g + j's.
BASALT_FORCEINLINE void codes(const uint8_t* run, bool is_long, __m256i (&z)[4]) {
    const auto at = [&](int i) { return _mm256_loadu_si256((const __m256i*) (run + 32 * i)); };
    const __m256i u = at(0), b2 = at(is_long ? 2 : 1), b3 = at(is_long ? 3 : 2);
    __m256i b0 = u, b1;
    if (is_long) {
        b1 = at(1);
    } else {
        const __m256i v = _mm256_blend_epi32(_mm256_permutevar8x32_epi32(u, _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6)), _mm256_setzero_si256(), 1);
        const auto back = [&](int n) { return _mm256_or_si256(_mm256_slli_epi32(u, n), _mm256_srli_epi32(v, 32 - n)); };
        b0 = _mm256_xor_si256(back(2), back(4));
        b1 = _mm256_xor_si256(u, _mm256_xor_si256(back(5), back(6)));
    }
    // A number i of 8 and up is code i - 8; below, the values run backwards under the sign bit.
    const __m256i neg = _mm256_xor_si256(b3, _mm256_set1_epi32(-1)), nib = _mm256_set1_epi32(0x11111111);
    const __m256i m0 = _mm256_xor_si256(b0, neg), m1 = _mm256_xor_si256(b1, neg), m2 = _mm256_xor_si256(b2, neg);
    for (int g = 0; g < 4; ++g) {
        const auto bit = [&](__m256i m, int to) { return _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(m, g), nib), to); };
        z[g] = _mm256_or_si256(_mm256_or_si256(bit(m0, 0), bit(m1, 1)), _mm256_or_si256(bit(m2, 2), bit(neg, 3)));
    }
}

// Nibbles j of `lo` and of `hi` as the halves of byte j, for the two words of each 128-bit lane's low half (.lo) and high half.
struct Bytes {
    __m256i lo, hi;
};
BASALT_FORCEINLINE Bytes join(__m256i lo, __m256i hi) {
    const __m256i m = _mm256_set1_epi8(15);
    const __m256i even = _mm256_or_si256(_mm256_and_si256(lo, m), _mm256_slli_epi16(_mm256_and_si256(hi, m), 4));
    const __m256i odd = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), m), _mm256_andnot_si256(m, hi));
    return {_mm256_unpacklo_epi8(even, odd), _mm256_unpackhi_epi8(even, odd)};
}

// A run of a W1 row as 8 MXFP4 blocks.
BASALT_FORCEINLINE void row_run(const uint8_t* run, bool is_long, uint8_t base, uint32_t step, uint8_t* out) {
    __m256i z[4];
    codes(run, is_long, z);
    const Bytes a = join(z[0], z[2]), b = join(z[1], z[3]);   // a block's bytes 0 to 7, and 8 to 15
    const __m256i w04 = _mm256_unpacklo_epi64(a.lo, b.lo), w15 = _mm256_unpackhi_epi64(a.lo, b.lo);
    const __m256i w26 = _mm256_unpacklo_epi64(a.hi, b.hi), w37 = _mm256_unpackhi_epi64(a.hi, b.hi);
    const __m256i* const w[4] = {&w04, &w15, &w26, &w37};
    for (int i = 0; i < 8; ++i) {
        out[17 * i] = (uint8_t) (base - (step >> (2 * i) & 3));
        const __m128i q = i < 4 ? _mm256_castsi256_si128(*w[i]) : _mm256_extracti128_si256(*w[i - 4], 1);
        _mm_storeu_si128((__m128i*) (out + 17 * i + 1), q);
    }
}

// Rows 128 `half` to 128 `half` + 127 of a W2 column's run, as mxfp4_permute_down_colmajor lays a column: 2 x 32 bytes.
BASALT_FORCEINLINE void column_half(const uint8_t* run, bool is_long, int half, uint8_t* out) {
    __m256i z[4];
    codes(run, is_long, z);
    // Each two words, 64 rows, side by side: byte 8 g + j is row 8 g + j below row 32 + 8 g + j.
    const __m256i low = _mm256_set1_epi64x(0xffffffffll);
    __m256i q[4];
    for (int g = 0; g < 4; ++g) {
        const __m256i a = _mm256_and_si256(z[g], low), b = _mm256_srli_epi64(z[g], 32);
        const __m256i m = _mm256_set1_epi8(15);
        const __m256i even = _mm256_or_si256(_mm256_and_si256(a, m), _mm256_slli_epi16(_mm256_and_si256(b, m), 4));
        const __m256i odd = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), m), _mm256_andnot_si256(m, b));
        q[g] = _mm256_unpacklo_epi8(_mm256_shuffle_epi32(even, _MM_SHUFFLE(3, 1, 2, 0)), _mm256_shuffle_epi32(odd, _MM_SHUFFLE(3, 1, 2, 0)));
    }
    // q[g]: 64-bit pieces of the 64s (0, 1 | 2, 3)
    const auto pick = [&](__m256i x) { return half ? _mm256_extracti128_si256(x, 1) : _mm256_castsi256_si128(x); };
    const __m128i p0 = pick(q[0]), p1 = pick(q[1]), p2 = pick(q[2]), p3 = pick(q[3]);
    _mm_storeu_si128((__m128i*) out, _mm_unpacklo_epi64(p0, p1));
    _mm_storeu_si128((__m128i*) (out + 16), _mm_unpacklo_epi64(p2, p3));
    _mm_storeu_si128((__m128i*) (out + 32), _mm_unpackhi_epi64(p0, p1));
    _mm_storeu_si128((__m128i*) (out + 48), _mm_unpackhi_epi64(p2, p3));
}

int count(const uint32_t* f, int units) {
    int n = 0;
    for (int w = 0; w < units >> 5; ++w) n += std::popcount(f[w]);
    return units & 31 ? n + std::popcount(f[units >> 5] & ((1u << (units & 31)) - 1)) : n;
}

}  // namespace

void up_rows_avx2(const uint8_t* x, const void* const* act, int nt, float* const* out, int r0, int r1) {
    constexpr int kRows = 32;
    alignas(64) thread_local uint8_t rows[kRows * kRowBytes];
    const bool wide = cpu::cpu_avx512_novbmi_ok();
    const auto* f = reinterpret_cast<const uint32_t*>(x);
    const int e0 = count(f, r0), n_long = count(f, kFF);
    const uint8_t* p3 = x + kUnitsAt + (size_t) (r0 - e0) * kUnitShort;
    const uint8_t* pe = x + kUnitsAt + (size_t) (kFF - n_long) * kUnitShort + (size_t) e0 * kUnitLong;
    for (int r = r0; r < r1; r += kRows) {
        const int n = r1 - r < kRows ? r1 - r : kRows;
        for (int i = 0; i < n; ++i) {
            const int u = r + i;
            const bool is_long = f[u >> 5] >> (u & 31) & 1u;
            const uint8_t*& p = is_long ? pe : p3;
            for (int run = 0; run < kRuns; ++run, p += is_long ? kRunLong : kRunShort) {
                uint16_t step;
                std::memcpy(&step, x + kStep1 + 2 * ((size_t) u * kRuns + run), 2);
                row_run(p, is_long, x[kBase1 + (size_t) u * kRuns + run], step, rows + i * kRowBytes + run * 8 * 17);
            }
        }
        for (int t = 0; t < nt; t += 8) {
            float* to[8];
            const int k = nt - t < 8 ? nt - t : 8;
            for (int j = 0; j < k; ++j) to[j] = out[t + j] + r;
            if (wide) cpu::mxfp4_512_down_rows(rows, kRowBytes, kLatent, act + t, k, to, 0, n);
            else cpu::mxfp4_256_down_rows(rows, kRowBytes, kLatent, act + t, k, to, 0, n);
        }
    }
}

void down_rows_avx2(const uint8_t* x, const float* const* h, int nt, float* const* out, int r0, int r1) {
    constexpr int kRows = 128, kGroup = kRows * 17;
    // the groups of 32 columns with a needed one, as a W2 of 128 rows and those columns
    alignas(64) thread_local uint8_t part[kWords * kGroup];
    alignas(64) thread_local float hp[8][kFF];
    const bool wide = cpu::cpu_avx512_novbmi_ok();
    const auto* f1 = reinterpret_cast<const uint32_t*>(x);
    const uint32_t* f = f1 + kWords;
    const int n1 = count(f1, kFF), n2 = count(f, kFF);
    const uint8_t* units = x + kUnitsAt + (size_t) (kFF - n1) * kUnitShort + (size_t) n1 * kUnitLong;
    for (int t = 0; t < nt; t += 8) {
        const int k = nt - t < 8 ? nt - t : 8;
        int groups[kWords], before[kWords], n = 0;
        uint32_t masks[kWords];
        for (int cg = 0, e = 0; cg < kWords; e += std::popcount(f[cg++])) {
            uint32_t mask = 0;
            for (int j = 0; j < k; ++j)
                for (int v = 0; v < 4; ++v)   // (a NaN counts as needed, as in the unpacked rows)
                    mask |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(h[t + j] + cg * 32 + 8 * v), _mm256_setzero_ps(), _CMP_NEQ_UQ)) << (8 * v);
            if (!mask) continue;
            for (int j = 0; j < k; ++j) std::memcpy(hp[j] + n * 32, h[t + j] + cg * 32, 32 * sizeof(float));
            groups[n] = cg, before[n] = e, masks[n++] = mask;
        }
        const float* hs[8];
        for (int j = 0; j < k; ++j) hs[j] = hp[j];
        for (int row = r0; row < r1; row += kRows) {
            const int run = row >> 8, half = row >> 7 & 1;
            for (int i = 0; i < n; ++i) {
                const int cg = groups[i];
                uint8_t* const g = part + (size_t) i * kGroup;
                const uint8_t* base = x + kScale2 + (size_t) (cg >> 3) * 3 * kLatent + row;
                const uint8_t* step = base + (size_t) (1 + (cg >> 2 & 1)) * kLatent;
                for (int v = 0; v < 4; ++v) {
                    const __m256i d = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*) (step + 32 * v)), _mm_cvtsi32_si128(2 * (cg & 3))),
                                                       _mm256_set1_epi8(3));
                    _mm256_storeu_si256((__m256i*) (g + 32 * v), _mm256_sub_epi8(_mm256_loadu_si256((const __m256i*) (base + 32 * v)), d));
                }
                for (uint32_t m = masks[i]; m; m &= m - 1) {
                    const int c = std::countr_zero(m), e = before[i] + std::popcount(f[cg] & ((1u << c) - 1));
                    const bool is_long = f[cg] >> c & 1u;
                    const uint8_t* at = is_long ? units + (size_t) (kFF - n2) * kUnitShort + (size_t) e * kUnitLong + run * kRunLong
                                              : units + (size_t) (cg * 32 + c - e) * kUnitShort + run * kRunShort;
                    column_half(at, is_long, half, g + kRows + c * (kRows / 2));
                }
            }
            float* to[8];
            for (int j = 0; j < k; ++j) to[j] = out[t + j] + row;
            if (n == 0) {
                for (int j = 0; j < k; ++j) std::memset(to[j], 0, kRows * sizeof(float));
            } else if (wide) {
                cpu::mxfp4_512_sparse_down_rows(part, kRows, n * 32, hs, k, to, 0, kRows);
            } else {
                cpu::mxfp4_256_sparse_down_rows(part, kRows, n * 32, hs, k, to, 0, kRows);
            }
        }
    }
}

}  // namespace basalt::kernels::packed
