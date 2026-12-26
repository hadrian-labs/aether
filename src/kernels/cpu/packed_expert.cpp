// src/kernels/cpu/packed_expert.cpp - which of the packed experts' rows this processor runs.
#include "basalt/kernels/packed_expert.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"

namespace basalt::kernels::packed {

bool cpu_ok() { return cpu::cpu_avx2_ok(); }

void up_rows(const uint8_t* expert, const void* const* act, int nt, float* const* out, int r0, int r1) {
    static const auto rows = cpu::cpu_avx512_gfni_ok() ? up_rows_gfni : up_rows_avx2;
    if (nt > 0 && r0 < r1) rows(expert, act, nt, out, r0, r1);
}

void down_rows(const uint8_t* expert, const float* const* h, int nt, float* const* out, int r0, int r1) {
    static const auto rows = cpu::cpu_avx512_gfni_ok() ? down_rows_gfni : down_rows_avx2;
    if (nt > 0 && r0 < r1) rows(expert, h, nt, out, r0, r1);
}

}  // namespace basalt::kernels::packed
