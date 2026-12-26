// src/models/mistral5/kernels/latent_parity.hpp - weighted expert rows and latent normalization.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

// The processor's rows land on their own pairs, bit for bit, and no other row changes.
inline bool test_put_rows() {
    constexpr int P = 90, N = 37, L = 768;
    const auto was = seeded_uniform((size_t) P * L, -1, 1, 21), src = seeded_uniform((size_t) N * L, -1, 1, 22);
    std::vector<int32_t> pair(N);
    for (int i = 0; i < N; ++i) pair[(size_t) i] = (i * 53 + 11) % P;   // distinct: 53 and 90 share no factor
    float *d_out = dev(was), *h_src = nullptr;
    int32_t* h_pair = nullptr;
    if (cudaHostAlloc((void**) &h_src, src.size() * 4, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_pair, pair.size() * 4, cudaHostAllocDefault) != cudaSuccess)
        return false;
    std::copy(src.begin(), src.end(), h_src);
    std::copy(pair.begin(), pair.end(), h_pair);
    put_rows(d_out, h_src, h_pair, N, L, nullptr);
    auto want = was;
    for (int i = 0; i < N; ++i) std::copy_n(src.data() + (size_t) i * L, L, want.data() + (size_t) pair[(size_t) i] * L);
    const bool ok = std::memcmp(host(d_out, want.size()).data(), want.data(), want.size() * sizeof(float)) == 0;
    cudaFree(d_out), cudaFreeHost(h_src), cudaFreeHost(h_pair);
    return ok;
}

inline bool test_latent_combine() {
    constexpr int R = 5, K = 10, L = 768;
    constexpr float eps = 1e-5f;
    auto e = seeded_uniform((size_t) R * K * L, -1, 1, 8), wr = seeded_uniform((size_t) R * K, 0, 1, 9), nm = seeded_uniform(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    const auto combined = host(d_lc, lc.size());
    bool ok = rel_err(combined, lc, 1e-2) < 1e-4;
    report_error("latent_combine", combined, lc);
    ok &= fnv1a64(combined.data(), combined.size() * sizeof(float)) == 0x2c602836f1c6f21cull;
    // A zero-weight slot exercises the general kernel with the same nonzero contributions.
    std::vector<float> padded(R * (K + 1) * L), weights(R * (K + 1));
    for (int r = 0; r < R; ++r) {
        std::copy_n(e.data() + r * K * L, K * L, padded.data() + r * (K + 1) * L);
        std::copy_n(wr.data() + r * K, K, weights.data() + r * (K + 1));
    }
    float *pe = dev(padded), *pw = dev(weights);
    latent_combine(pe, pw, R, K + 1, L, d_nm, eps, d_lc, nullptr);
    ok &= std::memcmp(host(d_lc, lc.size()).data(), combined.data(), combined.size() * sizeof(float)) == 0;
    cudaFree(pe), cudaFree(pw);
    for (int n : {1, 4}) {
        const int off = R - n;
        auto run = [&] {
            latent_combine(d_e + off * K * L, d_wr + off * K, n, K, L, d_nm, eps, d_lc, nullptr);
        };
        run();
        ok &= std::memcmp(host(d_lc, n * L).data(), combined.data() + off * L, n * L * sizeof(float)) == 0;
        const double us = time_us(run, 1000);
        const double bytes = 4. * (n * (K * L + K + L) + L);
        std::printf("bench latent_combine T%d %.3f us %.1f effective GB/s\n", n, us, bytes / (us * 1000.));
    }
    cudaFree(d_e), cudaFree(d_wr), cudaFree(d_nm), cudaFree(d_lc);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
