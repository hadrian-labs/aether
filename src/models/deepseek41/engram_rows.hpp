// src/models/deepseek41/engram_rows.hpp - an Engram table row as floats. IQ4_NL (18 bytes per 32 values), MXFP4 (17 per
// 32) and MXFP8 (33 per 32: one E8M0 scale, then 32 E4M3 codes) block 32 values; Q5_K (176 bytes) and Q6_K (210 bytes)
// are one super-block of 256 values, so a row of 256 values is one block. A PAIR1 row (50 to 130 bytes) is one trellis
// tile of 256 values and the row's fp16 scale.
#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace basalt::models::deepseek41 {

// ggml type ids. 43 is llama.cpp's F8_E4M3, one code per value with no scale (Hy4-flash's table); Unsloth's standalone
// MXFP8 table stores it as blocks of a scale and 32 codes. A PAIR1 row has the type id of its rate's experts (192 to 212).
inline constexpr int kEngramQ5K = 13, kEngramQ6K = 14, kEngramIq4Nl = 20, kEngramMxfp4 = 39, kEngramMxfp8 = 43;

/// Values and bytes of one block of an Engram row type; {0, 0} for a type the rows cannot have.
struct EngramBlock {
    int values = 0;
    size_t bytes = 0;
};

/// Keep in sync with ENGRAM_BLOCKS in tools/convert/arch/deepseek41.py.
inline EngramBlock engram_block(int type) {
    switch (type) {
        case kEngramQ5K: return {256, 176};
        case kEngramQ6K: return {256, 210};
        case kEngramIq4Nl: return {32, 18};
        case kEngramMxfp4: return {32, 17};
        case kEngramMxfp8: return {32, 33};
        default: break;
    }
    if (kernels::cpu::stq_pair_supported(type)) return {256, (size_t) (2 * kernels::cpu::stq_pair_n(type) + 2)};
    return {0, 0};
}

/// Bytes of an Engram row of `type` holding `row_values` values; 0 for a type the rows cannot have, and for a row that
/// is not whole blocks of it.
inline size_t engram_row_bytes(int type, int row_values) {
    const EngramBlock b = engram_block(type);
    if (b.values == 0 || row_values <= 0 || row_values % b.values) return 0;
    return (size_t) row_values / (size_t) b.values * b.bytes;
}

/// 32 values of an MXFP8 block: its E8M0 scale, then the E4M3 codes.
inline void dequantize_mxfp8_scaled(const uint8_t* block, float* out) {
    const float sc = ue8m0_to_fp32(block[0]);
    for (int j = 0; j < 32; ++j) out[j] = e4m3_to_fp32(block[1 + j]) * sc;
}

/// The two values of each PAIR1 codeword of rate n, 512 KiB made on first use.
inline const float* pair1_values(int n) {
    namespace kc = kernels::cpu;
    constexpr int kRates = (kc::kStqPairMaxN - kc::kStqPairMinN) / 2 + 1;
    static std::once_flag once[kRates];
    static std::vector<float> values[kRates];
    const int i = (n - kc::kStqPairMinN) / 2;
    std::call_once(once[i], [&] {
        const kc::StqPair& rate = kc::stq_pair_row(n);
        values[i].resize(2 << 16);
        for (int c = 0; c < 1 << 16; ++c) {
            uint16_t w0, w1;
            kc::stq_decode_pair((uint16_t) c, rate, w0, w1);
            values[i][(size_t) c * 2] = fp16_to_fp32(w0);
            values[i][(size_t) c * 2 + 1] = fp16_to_fp32(w1);
        }
    });
    return values[i].data();
}

/// 256 values of a PAIR1 row of rate n: codeword j of its tile gives values 2j and 2j + 1, times the fp16 scale behind it.
inline void dequantize_pair1_row(int n, const uint8_t* row, float* out) {
    uint16_t cw[128], scale;
    kernels::cpu::stq_tile_codewords(row, n, cw);
    std::memcpy(&scale, row + 2 * n, sizeof scale);
    const float sc = fp16_to_fp32(scale);
    const float* const values = pair1_values(n);
    for (int j = 0; j < 128; ++j) {
        out[2 * j] = values[2 * cw[j]] * sc;
        out[2 * j + 1] = values[2 * cw[j] + 1] * sc;
    }
}

/// `n` values (whole blocks of `type`) of a row of `type` as floats.
inline void engram_row_f32(int type, int n, const uint8_t* row, float* out) {
    const EngramBlock b = engram_block(type);
    if (b.values == 0) return;
    for (int i = 0; i < n / b.values; ++i) {
        const uint8_t* blk = row + (size_t) i * b.bytes;
        float* dst = out + (size_t) i * b.values;
        switch (type) {
            case kEngramQ5K: dequantize_q5_K(blk, dst); break;
            case kEngramQ6K: dequantize_q6_K(blk, dst); break;
            case kEngramIq4Nl: dequantize_iq4_nl(blk, dst); break;
            case kEngramMxfp4: dequantize_mxfp4(blk, dst); break;
            case kEngramMxfp8: dequantize_mxfp8_scaled(blk, dst); break;
            default: dequantize_pair1_row(kernels::cpu::stq_pair_n(type), blk, dst); break;
        }
    }
}

}  // namespace basalt::models::deepseek41
