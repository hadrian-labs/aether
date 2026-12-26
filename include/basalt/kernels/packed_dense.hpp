// include/basalt/kernels/packed_dense.hpp - packed dense matrices, multiplied as they lie in the file.
//
// A row is `runs` runs of 256 weights. A run: 8 words u, then bits - 1 groups of 8 words with the bits of a number p, lowest
// first. Position t of a run is weight 32 (t / 32) + (t % 4) 8 + (t % 32) / 4; its level is number 4 p + s, where bit 0
// of s is u[t-2] ^ u[t-4] and bit 1 is u[t] ^ u[t-5] ^ u[t-6] (bits before the run are 0). Weight = (level - mid) unit
// scale, one scale byte for 32 weights: the float with the bits (byte << 20) + 0x33000000.
//
// Order: R = 256 / runs rows form a block. Word k of (block, run, row of the block) is number k rows runs + block R runs +
// run (rows in this block) + row; behind all words the scale bytes in the same order, 8 for a run.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::packed_dense {

constexpr int kRun = 256;
constexpr int kMaxRuns = 48;
constexpr int kRowsCols = 8, kTilesCols = 32;   ///< activation rows a launch takes on each path; more go in several

/// How a product runs: a thread for each run of a row, or 16 rows by 8 activation rows on the integer tensor cores. The values are
/// the same to the last bit, whatever the width of the window; Auto takes the faster.
enum class Path { Auto, Rows, Tiles };

struct Matrix {
    const uint8_t* data = nullptr;   ///< bytes(rows, runs, bits) on the card, 4-byte aligned
    int rows = 0, runs = 0, bits = 0;
    uint8_t level[64] = {};          ///< 32 (4 bits) or 64 whole numbers up to 127
    float mid = 0.f, unit = 0.f;
};
constexpr size_t bytes(int64_t rows, int runs, int bits) { return (size_t) rows * runs * (32 * bits + 8); }

/// y[c][.] = the matrix times row c of `xq` (Q8_1 rows of runs * 256 values), for `cols` rows `ld_y` apart. With `below`, a second
/// matrix of as many runs that reads the same rows, its results behind the first's, in the same launch. Returns and
/// clears the thread's last CUDA error after queueing on `stream`, or cudaErrorInvalidValue for matrices it does not take.
cudaError_t product(const Matrix& m, const Matrix* below, const void* xq, float* y, int64_t ld_y, int cols, cudaStream_t stream,
                    Path path = Path::Auto);

/// The matrix as MXFP8 (type 46, rows runs 264 bytes) at `dst`, 4-byte aligned: each 32 weights under the smallest power of two that
/// brings them within E4M3's 448, rounded to nearest even, byte for byte what tools/convert makes of the same FP32 values. Errors as
/// product().
cudaError_t to_mxfp8(const Matrix& m, uint8_t* dst, cudaStream_t stream);
constexpr size_t mxfp8_bytes(int64_t rows, int runs) { return (size_t) rows * runs * 264; }

}  // namespace basalt::kernels::packed_dense
