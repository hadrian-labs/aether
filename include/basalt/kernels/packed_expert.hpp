// include/basalt/kernels/packed_expert.hpp - an expert as a packed pack stores it. Little-endian, every part at a multiple of 32
// bytes from the expert's start:
//
//   flags   1,024 bytes      a bit a unit, lowest first: set for a long one. Units: the rows of W1 [n_ff][n_latent], then the
//                            columns of W2 [n_latent][n_ff]; n_ff = 4096, n_latent = 768
//   base1   [4096][3] u8     a scale for 256 weights of a W1 row
//   step1   [4096][3] u16    2 bits for each 32 of them: how far below the base their scale lies
//   scale2  [16][3][768] u8  the same for 256 weights of each W2 row: the 768 bases, the steps of the first four 32s, of the others
//   units                    W1's short rows, W1's long rows, W2's short columns, W2's long columns, each in rising order, 3 runs a
//                            unit
//
// A run is 256 weights. Position t of it is weight 32 (t / 32) + (t % 4) * 8 + (t % 32) / 4; bit b of word w belongs to position
// 32 w + b. A long run is 4 planes of 8 words, bits 0 to 3 of a number i. A short run is 3: the first plane u, 0 before the
// run, gives i's bit 0 = u[t-2] ^ u[t-4] and bit 1 = u[t] ^ u[t-5] ^ u[t-6]; the other two planes are bits 2 and 3.
// i counts through -6 -4 -3 -2 -1.5 -1 -0.5 -0 0 0.5 1 1.5 2 3 4 6, so a weight is an E2M1 value times 2^(scale - 127), and an
// expert unpacks to MXFP4 without loss.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::packed {

constexpr int kFF = 4096, kLatent = 768, kUnits = 2 * kFF, kRuns = 3;
constexpr size_t kFlagBytes = kUnits / 8;
constexpr size_t kBase1 = kFlagBytes, kStep1 = kBase1 + (size_t) kFF * kRuns;
constexpr size_t kScale2 = kStep1 + (size_t) kFF * kRuns * 2;
constexpr size_t kUnitsAt = kScale2 + (size_t) (kFF / 256) * 3 * kLatent;
constexpr size_t kRunShort = 96, kRunLong = 128, kUnitShort = kRuns * kRunShort, kUnitLong = kRuns * kRunLong;

/// An expert's bytes with `n_long` long units.
constexpr size_t expert_bytes(int n_long) { return kUnitsAt + (size_t) (kUnits - n_long) * kUnitShort + (size_t) n_long * kUnitLong; }

/// The expert on the card: W1's rows in ggml MXFP4 (blocks of a scale byte and 16 code bytes), then W2 by columns, as
/// kernels::cpu::mxfp4_permute_down_colmajor leaves it: for each 32 columns their 768 row scales, then 384 bytes a column.
constexpr size_t kUpBytes = (size_t) kFF * (kLatent / 32) * 17, kDownBytes = (size_t) (kFF / 32) * kLatent * 17;
constexpr size_t kCardBytes = kUpBytes + kDownBytes;

/// Whether this processor has the rows below (AVX2 and FMA).
bool cpu_ok();
/// out[t][r] = W1's row r . act[t] (n_latent values as Q8_0) for rows [r0, r1): bit for bit mxfp4_512_down_rows on the unpacked rows.
void up_rows(const uint8_t* expert, const void* const* act, int nt, float* const* out, int r0, int r1);
/// out[t][r] = W2's row r . h[t] (n_ff floats) for rows [r0, r1), both multiples of 128: bit for bit mxfp4_512_sparse_down_rows.
void down_rows(const uint8_t* expert, const float* const* h, int nt, float* const* out, int r0, int r1);
/// The two of each: decoded as they are read behind cpu::cpu_avx512_gfni_ok(), or unpacked piece by piece in the cache.
void up_rows_gfni(const uint8_t* expert, const void* const* act, int nt, float* const* out, int r0, int r1);
void up_rows_avx2(const uint8_t* expert, const void* const* act, int nt, float* const* out, int r0, int r1);
void down_rows_gfni(const uint8_t* expert, const float* const* h, int nt, float* const* out, int r0, int r1);
void down_rows_avx2(const uint8_t* expert, const float* const* h, int nt, float* const* out, int r0, int r1);

}  // namespace basalt::kernels::packed
