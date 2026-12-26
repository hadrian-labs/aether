// src/kernels/cuda/packed_dense.cu - products of packed dense matrices (packed_dense.hpp).
#include "basalt/kernels/packed_dense.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>

#include <algorithm>

namespace basalt::kernels::packed_dense {
namespace {

constexpr int kThreads = 256;
constexpr int kBlockWords = 9;   // a Q8_1 block: two halves (step, step x sum), 32 codes
constexpr uint32_t kNib = 0x11111111u, kTop = 0x88888888u;

struct Mat {
    const uint32_t* words;
    const uint8_t* scales;
    int rows, runs;
    uint32_t level[16];
    float mid, unit;
};

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {   // a selector's top bit gives 0 for levels up to 127
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ int dp4(uint32_t a, uint32_t b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// The whole sums of the activation blocks: every thread of the block takes its share.
template <int C>
__device__ __forceinline__ void block_sums(const uint32_t* x, int runs, int16_t* sums) {
    const int n = runs * 8 * C;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t* q = x + (size_t) i * kBlockWords + 1;
        int s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = dp4(q[k], 0x01010101u, s);
        sums[i] = (int16_t) s;
    }
}

// The levels of a word's 32 weights as bytes, weight 4 k + j at byte j of out[k].
template <int B>
__device__ __forceinline__ void open_word(const Mat& m, uint32_t before, uint32_t u, const uint32_t (&p)[B - 1], uint32_t (&out)[8]) {
    const uint32_t s0 = __funnelshift_l(before, u, 2) ^ __funnelshift_l(before, u, 4);
    const uint32_t s1 = u ^ __funnelshift_l(before, u, 5) ^ __funnelshift_l(before, u, 6);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        // the three low bits choose inside a table of 8 levels, the others the table
        const uint32_t lo = ((s0 >> g) & kNib) | (((s1 >> g) & kNib) << 1) | (((p[0] >> g) & kNib) << 2);
        uint32_t h[B - 2], w0 = 0, w1 = 0;
#pragma unroll
        for (int j = 0; j < B - 2; ++j) h[j] = p[j + 1] >> g << 3;
#pragma unroll
        for (int k = 0; k < 1 << (B - 2); ++k) {
            uint32_t no = 0;
#pragma unroll
            for (int j = 0; j < B - 2; ++j) no |= k >> j & 1 ? ~h[j] : h[j];
            const uint32_t s = lo | (no & kTop);
            w0 |= prmt(m.level[2 * k], m.level[2 * k + 1], s);
            w1 |= prmt(m.level[2 * k], m.level[2 * k + 1], s >> 16);
        }
        out[2 * g] = w0, out[2 * g + 1] = w1;
    }
}

// A block of threads takes R whole rows, a thread one run of one row; the runs of a row add up in shared memory.
template <int B, int C>
__device__ __forceinline__ void rows_of(const Mat& m, int block, const uint32_t* x, float* y, int64_t ld, int16_t* sums, float* part) {
    const int R = blockDim.x / m.runs, first = block * R, here = min(R, m.rows - first);
    const int run = threadIdx.x / R, row = threadIdx.x % R;
    const bool on = row < here;
    const size_t n = (size_t) m.rows * m.runs, at = (size_t) first * m.runs + run * here + row;
    pdl_wait();
    block_sums<C>(x, m.runs, sums);
    __syncthreads();
    float acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.f;
    if (on) {
        uint32_t before = 0;
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            const uint32_t u = m.words[w * n + at];
            uint32_t p[B - 1];
#pragma unroll
            for (int j = 0; j < B - 1; ++j) p[j] = m.words[(8 * (j + 1) + w) * n + at];
            uint32_t v[8];
            open_word<B>(m, before, u, p, v);
            before = u;
            int a[C];
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const uint32_t* q = x + (size_t) ((c * m.runs + run) * 8 + w) * kBlockWords + 1;
                a[c] = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) a[c] = dp4(v[k], q[k], a[c]);
            }
            const float scale = __uint_as_float(((uint32_t) m.scales[w * n + at] << 20) + 0x33000000u);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int i = (c * m.runs + run) * 8 + w;
                const float step = __half2float(*reinterpret_cast<const __half*>(x + (size_t) i * kBlockWords));
                acc[c] += ((float) a[c] - m.mid * (float) sums[i]) * step * scale;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < C; ++c) part[c * kThreads + threadIdx.x] = acc[c];
    __syncthreads();
    if (!on) return;
    for (int c = run; c < C; c += m.runs) {
        float s = 0.f;
        for (int i = 0; i < m.runs; ++i) s += part[c * kThreads + i * R + row];
        y[c * ld + first + row] = s * m.unit;
    }
}

__device__ __forceinline__ void mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

// Wide windows: 16 rows by 8 G activation rows a block, a warp for two runs at a time. A thread opens the words of one row of one
// run, then the warp's tensor cores multiply both runs. The sums run in rows_of's order: the 8 blocks of a run, then the runs.
template <int G>
struct Shared {
    static constexpr int kWarps = 8, kRuns = G == 4 ? 16 : kMaxRuns;
    union {
        uint4 open[kWarps][2][16][2];
        float part[2 * kWarps][8 * G][16];
    };
    float total[8 * G * 16];
    int16_t sums[kRuns * 8 * 8 * G];
};

template <int B, int G>
__global__ void tiles_kernel(Mat m, const uint32_t* x, float* y, int64_t ld, int cols) {
    __shared__ Shared<G> sh;
    pdl_launch_dependents();
    const int tid = threadIdx.x, threads = blockDim.x, warp = tid / 32, lane = tid % 32, g = lane >> 2, t = lane & 3;
    const int R = kThreads / m.runs, top = blockIdx.x * 16, together = threads / 16;   // runs at a time
    const size_t n = (size_t) m.rows * m.runs;
    const auto place = [&](int run, int row) {
        const int r = min(top + row, m.rows - 1), block = r / R;
        return (size_t) block * R * m.runs + run * min(R, m.rows - block * R) + r % R;
    };
    pdl_wait();
    for (int i = tid; i < m.runs * 8 * cols; i += threads) {
        const uint32_t* q = x + (size_t) i * kBlockWords + 1;
        int s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) s = dp4(q[k], 0x01010101u, s);
        sh.sums[i] = (int16_t) s;
    }
    __syncthreads();
#pragma unroll 1
    for (int first = 0; first < m.runs; first += together) {
        const int run0 = first + 2 * warp, mine = min(run0 + (lane >> 4), m.runs - 1);   // a missing last run is opened and left out below
        const size_t at = place(mine, lane & 15);
        size_t scale_at[2][2];
        float acc[2][G][4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            scale_at[h][0] = place(min(run0 + h, m.runs - 1), g), scale_at[h][1] = place(min(run0 + h, m.runs - 1), g + 8);
#pragma unroll
            for (int k = 0; k < G; ++k)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[h][k][e] = 0.f;
        }
        uint32_t before = 0;
#pragma unroll 1
        for (int w = 0; w < 8; ++w) {
            const uint32_t u = m.words[w * n + at];
            uint32_t p[B - 1], v[8];
#pragma unroll
            for (int j = 0; j < B - 1; ++j) p[j] = m.words[(8 * (j + 1) + w) * n + at];
            open_word<B>(m, before, u, p, v);
            before = u;
            __syncwarp();
            sh.open[warp][lane >> 4][lane & 15][0] = make_uint4(v[0], v[1], v[2], v[3]);
            sh.open[warp][lane >> 4][lane & 15][1] = make_uint4(v[4], v[5], v[6], v[7]);
            __syncwarp();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int run = min(run0 + h, m.runs - 1);
                const uint32_t* a0 = reinterpret_cast<const uint32_t*>(sh.open[warp][h][g]);
                const uint32_t* a1 = reinterpret_cast<const uint32_t*>(sh.open[warp][h][g + 8]);
                const uint32_t f0 = a0[t], f1 = a1[t], f2 = a0[4 + t], f3 = a1[4 + t];
                const float scale0 = __uint_as_float(((uint32_t) m.scales[w * n + scale_at[h][0]] << 20) + 0x33000000u);
                const float scale1 = __uint_as_float(((uint32_t) m.scales[w * n + scale_at[h][1]] << 20) + 0x33000000u);
#pragma unroll
                for (int k = 0; k < G; ++k) {
                    const int in = 8 * k + g;
                    const uint32_t* q = x + (size_t) ((min(in, cols - 1) * m.runs + run) * 8 + w) * kBlockWords + 1;
                    int d[4];
                    mma(d, f0, f1, f2, f3, in < cols ? q[t] : 0u, in < cols ? q[4 + t] : 0u);
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int c = (min(8 * k + 2 * t + e, cols - 1) * m.runs + run) * 8 + w;
                        const float step = __half2float(*reinterpret_cast<const __half*>(x + (size_t) c * kBlockWords)), s = (float) sh.sums[c];
                        acc[h][k][e] += ((float) d[e] - m.mid * s) * step * scale0;
                        acc[h][k][2 + e] += ((float) d[2 + e] - m.mid * s) * step * scale1;
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int k = 0; k < G; ++k)
#pragma unroll
                for (int e = 0; e < 4; ++e) sh.part[2 * warp + h][8 * k + 2 * t + (e & 1)][g + 4 * (e & 2)] = acc[h][k][e];
        __syncthreads();
        for (int i = tid; i < 16 * cols; i += threads) {
            float s = first ? sh.total[i] : 0.f;
            for (int k = 0; k < min(together, m.runs - first); ++k) s += sh.part[k][i / 16][i % 16];
            sh.total[i] = s;
        }
        __syncthreads();
    }
    for (int i = tid; i < 16 * cols; i += threads)
        if (top + i % 16 < m.rows) y[i / 16 * ld + top + i % 16] = sh.total[i] * m.unit;
}

template <int B, int C>
__global__ void one_kernel(Mat m, const uint32_t* x, float* y, int64_t ld) {
    __shared__ int16_t sums[kMaxRuns * 8 * C];
    __shared__ float part[kThreads * C];
    pdl_launch_dependents();
    rows_of<B, C>(m, blockIdx.x, x, y, ld, sums, part);
}

// 4 bits above 5: the first `split` blocks take the first matrix.
template <int C>
__global__ void two_kernel(Mat a, Mat b, int split, const uint32_t* x, float* y, int64_t ld) {
    __shared__ int16_t sums[kMaxRuns * 8 * C];
    __shared__ float part[kThreads * C];
    pdl_launch_dependents();
    if ((int) blockIdx.x < split) rows_of<4, C>(a, blockIdx.x, x, y, ld, sums, part);
    else rows_of<5, C>(b, blockIdx.x - split, x, y + a.rows, ld, sums, part);
}

struct Values {
    const uint32_t* words;
    const uint8_t* scales;
    int rows, runs;
    float value[64];   // the levels, less mid, times unit
};

// To nearest with ties to the even code, |x| <= 448, no -0.
__device__ __forceinline__ uint32_t e4m3(float x) {
    const uint32_t b = __float_as_uint(x), m = b & 0x7fffffffu;
    const uint32_t c = m < 0x3c800000u ? (uint32_t) __float2int_rn(__uint_as_float(m) * 512.f)
                                       : (m - 0x3c000000u + 0x7ffffu + (m >> 20 & 1u)) >> 20;
    return c ? c | (b >> 24 & 0x80u) : 0u;
}

// A thread takes one run of one row, as in rows_of: 8 blocks of 32 weights, two groups of 132 bytes. The block collects a group of
// every thread in shared memory and writes it out with neighbours side by side; each thread alone would write 4 bytes here and there.
template <int B>
__global__ void mxfp8_kernel(Values m, uint8_t* dst) {
    __shared__ uint32_t groups[kThreads * 33];
    pdl_launch_dependents();
    const int R = blockDim.x / m.runs, first = blockIdx.x * R, here = min(R, m.rows - first);
    const int run = threadIdx.x / R, row = threadIdx.x % R;
    pdl_wait();
    const bool on = row < here;
    const size_t n = (size_t) m.rows * m.runs, at = (size_t) first * m.runs + run * here + row;
    uint32_t* const mine = groups + threadIdx.x * 33;
    uint32_t before = 0, exps = 0;
#pragma unroll 1
    for (int w = 0; w < 8; ++w) {
        const int k = w % 4;
        if (on) {
            const uint32_t u = m.words[w * n + at];
            uint32_t bits[B + 1];
            bits[0] = __funnelshift_l(before, u, 2) ^ __funnelshift_l(before, u, 4);
            bits[1] = u ^ __funnelshift_l(before, u, 5) ^ __funnelshift_l(before, u, 6);
            before = u;
#pragma unroll
            for (int j = 0; j < B - 1; ++j) bits[j + 2] = m.words[(8 * (j + 1) + w) * n + at];
            const float scale = __uint_as_float(((uint32_t) m.scales[w * n + at] << 20) + 0x33000000u);
            float v[32], top = 0.f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {   // weight i of the block is bit 4 (i % 8) + i / 8
                const int t = 4 * (i % 8) + i / 8;
                uint32_t number = 0;
#pragma unroll
                for (int j = 0; j < B + 1; ++j) number |= (bits[j] >> t & 1u) << j;
                v[i] = m.value[number] * scale;
                top = fmaxf(top, fabsf(v[i]));
            }
            const uint32_t tb = __float_as_uint(top);
            const int exp = (int) (tb >> 23);
            const int e = exp > 0 ? min(max(exp - 135 + ((tb & 0x7fffffu) > 0x600000u ? 1 : 0), -127), 127) : -127;
            // 2^-e in two factors, each a normal float
            const int half = e / 2;
            const float f0 = __uint_as_float((uint32_t) (127 - half) << 23), f1 = __uint_as_float((uint32_t) (127 - (e - half)) << 23);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                uint32_t four = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) four |= e4m3(v[4 * q + j] * f0 * f1) << 8 * j;
                mine[1 + 8 * k + q] = four;
            }
            exps = (k ? exps : 0u) | (uint32_t) (e + 127) << 8 * k;
            if (k == 3) mine[0] = exps;
        }
        if (k != 3) continue;
        __syncthreads();
        for (int i = threadIdx.x; i < (int) blockDim.x * 33; i += blockDim.x) {
            const int of = i / 33, r = of % R;
            if (r < here) reinterpret_cast<uint32_t*>(dst)[((size_t) (first + r) * m.runs + of / R) * 66 + w / 4 * 33 + i % 33] = groups[i];
        }
        __syncthreads();
    }
}

bool takes(const Matrix& m) {
    return m.data && m.rows > 0 && m.runs > 0 && m.runs <= kMaxRuns && (m.bits == 4 || m.bits == 5) &&
           (reinterpret_cast<uintptr_t>(m.data) & 3) == 0;
}
Mat mat(const Matrix& m) {
    Mat r{reinterpret_cast<const uint32_t*>(m.data), m.data + (size_t) m.rows * m.runs * 32 * m.bits, m.rows, m.runs, {}, m.mid, m.unit};
    for (int i = 0; i < 64; ++i) r.level[i / 4] |= (uint32_t) m.level[i] << 8 * (i % 4);
    return r;
}
int blocks(const Matrix& m) {
    const int R = kThreads / m.runs;
    return (m.rows + R - 1) / R;
}

template <int C>
void queue(const Matrix& m, const Matrix* below, const uint32_t* x, float* y, int64_t ld, cudaStream_t st) {
    const dim3 threads(kThreads / m.runs * m.runs);
    if (below) launch_pdl(two_kernel<C>, dim3(blocks(m) + blocks(*below)), threads, 0, st, mat(m), mat(*below), blocks(m), x, y, ld);
    else if (m.bits == 4) launch_pdl(one_kernel<4, C>, dim3(blocks(m)), threads, 0, st, mat(m), x, y, ld);
    else launch_pdl(one_kernel<5, C>, dim3(blocks(m)), threads, 0, st, mat(m), x, y, ld);
}

template <int G>
void queue_tiles(const Matrix& m, const uint32_t* x, float* y, int64_t ld, int cols, cudaStream_t st) {
    const dim3 grid((m.rows + 15) / 16), threads(32 * std::min((m.runs + 1) / 2, Shared<G>::kWarps));
    if (m.bits == 4) launch_pdl(tiles_kernel<4, G>, grid, threads, 0, st, mat(m), x, y, ld, cols);
    else launch_pdl(tiles_kernel<5, G>, grid, threads, 0, st, mat(m), x, y, ld, cols);
}

}  // namespace

cudaError_t product(const Matrix& m, const Matrix* below, const void* xq, float* y, int64_t ld_y, int cols, cudaStream_t stream,
                    Path path) {
    if (!takes(m) || !xq || !y || cols < 1 || ld_y < m.rows + (below ? below->rows : 0) ||
        (below && (!takes(*below) || m.bits != 4 || below->bits != 5 || below->runs != m.runs)))
        return cudaErrorInvalidValue;
    const uint32_t* x = static_cast<const uint32_t*>(xq);
    if (path == Path::Auto) path = cols > (m.runs > kMaxRuns / 2 ? kRowsCols / 2 : kRowsCols) ? Path::Tiles : Path::Rows;   // measured
    if (path == Path::Tiles) {
        const int most = m.runs <= Shared<4>::kRuns ? kTilesCols : kTilesCols / 2;
        for (int c = 0; c < cols; c += most) {
            const uint32_t* xc = x + (size_t) c * m.runs * 8 * kBlockWords;
            const int here = std::min(cols - c, most);
            for (const Matrix* q : {&m, below}) {
                if (!q) continue;
                float* yc = y + c * ld_y + (q == below ? m.rows : 0);
                if (here <= 8) queue_tiles<1>(*q, xc, yc, ld_y, here, stream);
                else if (here <= 16) queue_tiles<2>(*q, xc, yc, ld_y, here, stream);
                else queue_tiles<4>(*q, xc, yc, ld_y, here, stream);
            }
        }
        return cudaGetLastError();
    }
    for (int c = 0; c < cols; c += kRowsCols) {
        const uint32_t* xc = x + (size_t) c * m.runs * 8 * kBlockWords;
        float* yc = y + c * ld_y;
        switch (cols - c) {
            case 1: queue<1>(m, below, xc, yc, ld_y, stream); break;
            case 2: queue<2>(m, below, xc, yc, ld_y, stream); break;
            case 3: queue<3>(m, below, xc, yc, ld_y, stream); break;
            case 4: queue<4>(m, below, xc, yc, ld_y, stream); break;
            case 5: queue<5>(m, below, xc, yc, ld_y, stream); break;
            case 6: queue<6>(m, below, xc, yc, ld_y, stream); break;
            case 7: queue<7>(m, below, xc, yc, ld_y, stream); break;
            default: queue<8>(m, below, xc, yc, ld_y, stream);
        }
    }
    return cudaGetLastError();
}

cudaError_t to_mxfp8(const Matrix& m, uint8_t* dst, cudaStream_t stream) {
    if (!takes(m) || !dst || (reinterpret_cast<uintptr_t>(dst) & 3) != 0) return cudaErrorInvalidValue;
    const Mat a = mat(m);
    Values v{a.words, a.scales, a.rows, a.runs, {}};
    for (int i = 0; i < 64; ++i) {
        const volatile float level = (float) m.level[i] - m.mid;   // rounded on its own: never one fused step with the product
        v.value[i] = level * m.unit;
    }
    const dim3 grid(blocks(m)), threads(kThreads / m.runs * m.runs);
    if (m.bits == 4) launch_pdl(mxfp8_kernel<4>, grid, threads, 0, stream, v, dst);
    else launch_pdl(mxfp8_kernel<5>, grid, threads, 0, stream, v, dst);
    return cudaGetLastError();
}

}  // namespace basalt::kernels::packed_dense
