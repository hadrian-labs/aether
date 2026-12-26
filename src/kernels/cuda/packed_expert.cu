// src/kernels/cuda/packed_expert.cu - packed experts (packed_expert.hpp) unpacked to MXFP4 on the card.
#include "basalt/kernels/packed_unpack.hpp"

namespace basalt::kernels::packed {
namespace {

constexpr int kThreads = 256;
constexpr int kRowsABlock = 10;                  // W1 rows a block: 24 threads each
constexpr int kRowBytes = kLatent / 32 * 17;     // 408
constexpr int kUpBlocks = (kFF + kRowsABlock - 1) / kRowsABlock;
constexpr int kColsABlock = 21;                  // W2 columns a block: 12 threads each
constexpr int kColBlocks = (kFF + kColsABlock - 1) / kColsABlock;
constexpr int kScaleBlocks = kFF / 32 * kLatent / 4 / kThreads;
constexpr uint32_t kNib = 0x11111111u;

struct Batch {
    Item it[kBatch];
};

// The E2M1 codes of word `w` of a run: z[g]'s nibble j is weight 8 g + j of the word's 32. A number i of 8 and up is code
// i - 8; below, the list of values runs backwards under the sign bit.
__device__ __forceinline__ void codes(const uint32_t* run, int w, bool is_long, uint32_t (&z)[4]) {
    const uint32_t u = run[w], b2 = run[(is_long ? 16 : 8) + w], b3 = run[(is_long ? 24 : 16) + w];
    uint32_t b0, b1;
    if (is_long) {
        b0 = u;
        b1 = run[8 + w];
    } else {
        const uint32_t v = w ? run[w - 1] : 0u;
        b0 = __funnelshift_l(v, u, 2) ^ __funnelshift_l(v, u, 4);
        b1 = u ^ __funnelshift_l(v, u, 5) ^ __funnelshift_l(v, u, 6);
    }
    const uint32_t neg = ~b3, m0 = b0 ^ neg, m1 = b1 ^ neg, m2 = b2 ^ neg;
#pragma unroll
    for (int g = 0; g < 4; ++g)
        z[g] = ((m0 >> g) & kNib) | (((m1 >> g) & kNib) << 1) | (((m2 >> g) & kNib) << 2) | (((neg >> g) & kNib) << 3);
}

// Four nibbles as the low halves of four bytes.
__device__ __forceinline__ uint32_t spread(uint32_t x) {
    x &= 0xffffu;
    x = (x | (x << 8)) & 0x00ff00ffu;
    return (x | (x << 4)) & 0x0f0f0f0fu;
}

// Long units before unit `u0` of the matrix whose 128 flag words start at `f`: every thread of the block counts a word.
__device__ __forceinline__ int long_before(const uint32_t* f, int u0, int* shared_sum) {
    const int t = threadIdx.x;
    if (t == 0) *shared_sum = 0;
    __syncthreads();
    if (t <= u0 >> 5 && t < kFF / 32) {
        const uint32_t w = t < u0 >> 5 ? f[t] : f[t] & ((1u << (u0 & 31)) - 1u);
        if (w) atomicAdd(shared_sum, __popc(w));
    }
    __syncthreads();
    return *shared_sum;
}

// Where unit `u` starts: the short units first, then the long ones, `n_long` of kFF.
__device__ __forceinline__ const uint32_t* unit_at(const uint8_t* units, const uint32_t* f, int u0, int before0, int u, int n_long, bool& is_long) {
    int before = before0;
    for (int x = u0; x < u; ++x) before += (f[x >> 5] >> (x & 31)) & 1u;
    is_long = (f[u >> 5] >> (u & 31)) & 1u;
    const size_t at = is_long ? (size_t) (kFF - n_long) * kUnitShort + (size_t) before * kUnitLong : (size_t) (u - before) * kUnitShort;
    return reinterpret_cast<const uint32_t*>(units + at);
}

__global__ void up_kernel(const Batch items) {
    __shared__ int sum, all;
    __shared__ __align__(4) uint8_t rows[kRowsABlock * kRowBytes];
    const Item it = items.it[blockIdx.y];
    const auto* f = reinterpret_cast<const uint32_t*>(it.src);
    const int t = threadIdx.x, r0 = blockIdx.x * kRowsABlock, before = long_before(f, r0, &sum), n_long = long_before(f, kFF, &all);
    const int i = t / 24, r = r0 + i, b = t % 24, run = b >> 3, w = b & 7;
    if (i < kRowsABlock && r < kFF) {
        bool is_long;
        const uint32_t* p = unit_at(it.src + kUnitsAt, f, r0, before, r, n_long, is_long) + run * (is_long ? 32 : 24);
        uint32_t z[4];
        codes(p, w, is_long, z);
        uint8_t* const o = rows + i * kRowBytes + b * 17;
        const uint32_t step = reinterpret_cast<const uint16_t*>(it.src + kStep1)[kRuns * r + run];
        o[0] = (uint8_t) (it.src[kBase1 + kRuns * r + run] - ((step >> (2 * w)) & 3u));
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // bytes 4 q to 4 q + 3: weights 4 q.. low, 16 + 4 q.. high
            const uint32_t v = spread(z[q >> 1] >> (16 * (q & 1))) | (spread(z[2 + (q >> 1)] >> (16 * (q & 1))) << 4);
#pragma unroll
            for (int k = 0; k < 4; ++k) o[1 + 4 * q + k] = (uint8_t) (v >> (8 * k));
        }
    }
    __syncthreads();
    const auto* words = reinterpret_cast<const uint32_t*>(rows);
    auto* out = reinterpret_cast<uint32_t*>(it.dst + (size_t) r0 * kRowBytes);
    const int n = min(kRowsABlock, kFF - r0) * (kRowBytes / 4);
    for (int k = t; k < n; k += kThreads) out[k] = words[k];
}

__global__ void down_kernel(const Batch items) {
    __shared__ int sum, all1, all2;
    const Item it = items.it[blockIdx.y];
    const auto* f1 = reinterpret_cast<const uint32_t*>(it.src);
    const uint32_t* f = f1 + kFF / 32;
    const int t = threadIdx.x, c0 = blockIdx.x * kColsABlock, before = long_before(f, c0, &sum), n1 = long_before(f1, kFF, &all1),
              n2 = long_before(f, kFF, &all2);
    const int i = t / 12, c = c0 + i, ch = t % 12;   // 64 rows of a column: 32 bytes
    if (i >= kColsABlock || c >= kFF) return;
    const uint8_t* units = it.src + kUnitsAt + (size_t) (kFF - n1) * kUnitShort + (size_t) n1 * kUnitLong;
    bool is_long;
    const uint32_t* p = unit_at(units, f, c0, before, c, n2, is_long) + (ch >> 2) * (is_long ? 32 : 24);
    uint32_t lo[4], hi[4];
    codes(p, 2 * (ch & 3), is_long, lo);
    codes(p, 2 * (ch & 3) + 1, is_long, hi);
    auto* o = reinterpret_cast<uint32_t*>(it.dst + kUpBytes + (size_t) (c >> 5) * kLatent * 17 + kLatent + (size_t) (c & 31) * (kLatent / 2) + ch * 32);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        o[2 * g] = spread(lo[g]) | (spread(hi[g]) << 4);
        o[2 * g + 1] = spread(lo[g] >> 16) | (spread(hi[g] >> 16) << 4);
    }
}

__global__ void scale_kernel(const Batch items) {
    const Item it = items.it[blockIdx.y];
    const int j = blockIdx.x * kThreads + threadIdx.x, group = j / (kLatent / 4), row = j % (kLatent / 4) * 4;
    const uint8_t* s = it.src + kScale2 + (size_t) (group >> 3) * 3 * kLatent + row;
    const uint32_t base = *reinterpret_cast<const uint32_t*>(s), h = 0x80808080u;
    const uint32_t step = (*reinterpret_cast<const uint32_t*>(s + (size_t) (1 + (group >> 2 & 1)) * kLatent) >> (2 * (group & 3))) & 0x03030303u;
    const uint32_t v = ((base | h) - step) ^ (~base & h);   // byte by byte
    *reinterpret_cast<uint32_t*>(it.dst + kUpBytes + (size_t) group * kLatent * 17 + row) = v;
}

}  // namespace

cudaError_t unpack(const Item* items, int n, cudaStream_t stream) {
    const cudaError_t before = cudaPeekAtLastError();   // an older error stays pending for whoever looks for it
    for (int i = 0; i < n; i += kBatch) {
        const int k = n - i < kBatch ? n - i : kBatch;
        Batch b{};
        for (int j = 0; j < k; ++j) b.it[j] = items[i + j];
        up_kernel<<<dim3(kUpBlocks, k), kThreads, 0, stream>>>(b);
        down_kernel<<<dim3(kColBlocks, k), kThreads, 0, stream>>>(b);
        scale_kernel<<<dim3(kScaleBlocks, k), kThreads, 0, stream>>>(b);
        if (const cudaError_t e = cudaPeekAtLastError(); e != before) return e;
    }
    return cudaSuccess;
}

}  // namespace basalt::kernels::packed
