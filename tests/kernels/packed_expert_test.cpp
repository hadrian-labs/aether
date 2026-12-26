// tests/kernels/packed_expert_test.cpp - packed experts (packed_expert.hpp): unpacked on the card against a scalar reading of the
// format, bit by bit, byte for byte; read by the processor's rows against the MXFP4 rows on the unpacked expert, float for
// float; then the times.
#include "packed_expert_ref.hpp"

#include "basalt/kernels/packed_unpack.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace pk = basalt::kernels::packed;
namespace cpu = basalt::kernels::cpu;
using packed_ref::made_up;
using packed_ref::reference;

namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) std::printf("FAIL CUDA: %s\n", cudaGetErrorString(e)), std::exit(1);
}

std::vector<std::vector<uint8_t>> on_card(const std::vector<std::vector<uint8_t>>& xs, double* us = nullptr) {
    const int n = (int) xs.size();
    std::vector<pk::Item> items((size_t) n);
    uint8_t* dst = nullptr;
    ck(cudaMalloc((void**) &dst, pk::kCardBytes * n));
    ck(cudaMemset(dst, 0xee, pk::kCardBytes * n));
    std::vector<uint8_t*> src(n);
    for (int i = 0; i < n; ++i) {
        ck(cudaMalloc((void**) &src[i], xs[i].size()));
        ck(cudaMemcpy(src[i], xs[i].data(), xs[i].size(), cudaMemcpyHostToDevice));
        items[i] = {src[i], dst + pk::kCardBytes * i};
    }
    ck(pk::unpack(items.data(), n, nullptr));
    ck(cudaDeviceSynchronize());
    if (us) {
        cudaEvent_t a, b;
        cudaEventCreate(&a), cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int k = 0; k < 20; ++k) ck(pk::unpack(items.data(), n, nullptr));
        cudaEventRecord(b);
        ck(cudaEventSynchronize(b));
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        *us = ms * 1000.0 / 20 / n;
    }
    std::vector<std::vector<uint8_t>> out(n, std::vector<uint8_t>(pk::kCardBytes));
    for (int i = 0; i < n; ++i) ck(cudaMemcpy(out[i].data(), dst + pk::kCardBytes * i, pk::kCardBytes, cudaMemcpyDeviceToHost)), cudaFree(src[i]);
    cudaFree(dst);
    return out;
}

// A token's activation as Q8_0 (a half-precision scale and 32 signed bytes a block), and hidden values, `on` of them nonzero.
struct Token {
    std::vector<uint8_t> act = std::vector<uint8_t>(pk::kLatent / 32 * 34);
    std::vector<float> h = std::vector<float>(pk::kFF);
};
Token token(std::mt19937& rng, double on) {
    Token k;
    for (int b = 0; b < pk::kLatent / 32; ++b) {
        const uint16_t d = (uint16_t) (0x2000 + rng() % 0x1800);
        std::memcpy(k.act.data() + b * 34, &d, 2);
        for (int i = 0; i < 32; ++i) k.act[(size_t) b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    for (float& v : k.h) v = std::uniform_real_distribution<>(0, 1)(rng) < on ? std::uniform_real_distribution<float>(0.f, 9.f)(rng) : 0.f;
    return k;
}

int processor(std::mt19937& rng) {
    int fail = 0, runs = 0;
    struct Way { const char* name; decltype(&pk::up_rows) up; decltype(&pk::down_rows) down; };
    std::vector<Way> ways;
    if (cpu::cpu_avx2_ok()) ways.push_back({"AVX2", pk::up_rows_avx2, pk::down_rows_avx2});
    if (cpu::cpu_avx512_gfni_ok()) ways.push_back({"GFNI", pk::up_rows_gfni, pk::down_rows_gfni});
    const bool wide = cpu::cpu_avx512_novbmi_ok();
    const struct { double share; int lo, span; } kinds[] = {{0.0, 90, 40}, {0.25, 90, 40}, {0.25, 3, 5}, {0.6, 90, 40}, {1.0, 90, 40}};
    for (const auto& kind : kinds) {
        const auto x = made_up(rng, kind.share, kind.lo, kind.span), y = reference(x);
        for (int nt = 1; nt <= 10; ++nt) {
            std::vector<Token> tk;
            for (int t = 0; t < nt; ++t) tk.push_back(token(rng, nt % 3 ? 0.12 : 0.7));
            std::vector<std::vector<float>> a(nt, std::vector<float>(pk::kFF, -7.f)), b = a, c(nt, std::vector<float>(pk::kLatent, -7.f)), d = c;
            std::vector<const void*> act;
            std::vector<const float*> h;
            std::vector<float*> pa, pb, pc, pd;
            for (int t = 0; t < nt; ++t) act.push_back(tk[t].act.data()), h.push_back(tk[t].h.data()), pa.push_back(a[t].data()), pb.push_back(b[t].data()), pc.push_back(c[t].data()), pd.push_back(d[t].data());
            const int r0 = nt == 1 ? 0 : (int) (rng() % 2000), r1 = nt == 1 ? pk::kFF : r0 + 1 + (int) (rng() % 2000);
            const int q0 = nt == 1 ? 0 : 128 * (int) (rng() % 3), q1 = nt == 1 ? pk::kLatent : q0 + 128 * (1 + (int) (rng() % 3));
            (wide ? cpu::mxfp4_512_down_rows : cpu::mxfp4_256_down_rows)(y.data(), pk::kLatent / 32 * 17, pk::kLatent, act.data(), nt, pb.data(), r0, r1);
            (wide ? cpu::mxfp4_512_sparse_down_rows : cpu::mxfp4_256_sparse_down_rows)(y.data() + pk::kUpBytes, pk::kLatent, pk::kFF, h.data(), nt, pd.data(), q0, q1);
            for (const Way& way : ways) for (int t = 0; t < nt; ++t) {
                if (t == 0) {
                    for (auto& v : a) std::fill(v.begin(), v.end(), -7.f);
                    for (auto& v : c) std::fill(v.begin(), v.end(), -7.f);
                    way.up(x.data(), act.data(), nt, pa.data(), r0, r1);
                    way.down(x.data(), h.data(), nt, pc.data(), q0, q1);
                }
                runs += 2;
                double most = 0;
                for (int r = r0; r < r1; ++r) most = (std::max)(most, (double) std::fabs(b[t][r]));
                if (!(most > 0) || !std::isfinite(most)) std::printf("FAIL processor: W1's outputs say nothing (largest %g)\n", most), ++fail;
                if (std::memcmp(a[t].data(), b[t].data(), pk::kFF * 4)) std::printf("FAIL processor, %s: W1, %.2f is_long, token %d of %d\n", way.name, kind.share, t, nt), ++fail;
                if (std::memcmp(c[t].data(), d[t].data(), pk::kLatent * 4)) std::printf("FAIL processor, %s: W2, %.2f is_long, token %d of %d\n", way.name, kind.share, t, nt), ++fail;
            }
        }
    }
    std::printf("processor: %d products compared float for float, %d wrong\n", runs, fail);
    return fail;
}

// Whole experts through the worker pool, as the engine runs them: the packed ones' outputs against the unpacked ones'.
int through_pool(std::mt19937& rng) {
    if (!pk::cpu_ok()) return 0;
    constexpr int kMxfp4 = 39;   // GGML_TYPE_MXFP4
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(kMxfp4, kMxfp4, pk::kLatent, pk::kFF, f, err)) return std::printf("FAIL pool: %s\n", err.c_str()), 1;
    cpu::native_fmt_gateless(f, 16.f);
    if (f.down_off != pk::kUpBytes || f.bytes != pk::kCardBytes) return std::printf("FAIL pool: the unpacked expert's sizes\n"), 1;
    f.sparse_down = true;
    cpu::NativeFmt p = f;
    p.packed = true;
    cpu::ExpertPool pool(5);
    constexpr int kN = 7;
    std::vector<std::vector<uint8_t>> x, y;
    for (int e = 0; e < kN; ++e) x.push_back(made_up(rng, 0.15 * e, 118, 8)), y.push_back(reference(x.back()));
    int fail = 0;
    for (int round = 0; round < 20; ++round) {
        std::vector<Token> tk;
        for (int t = 0; t < 4; ++t) tk.push_back(token(rng, 0));
        std::vector<std::vector<float>> out[2];
        for (auto& o : out) o.assign(kN * 4, std::vector<float>(pk::kLatent, -7.f));
        for (int packed = 0; packed < 2; ++packed) {
            cpu::ExpertJobMulti jobs[kN];
            for (int e = 0; e < kN; ++e) {
                jobs[e].blob = packed ? x[e].data() : y[e].data();
                jobs[e].nt = 1 + (e + round) % 4;
                for (int t = 0; t < jobs[e].nt; ++t) jobs[e].nact[t] = tk[t].act.data(), jobs[e].out[t] = out[packed][e * 4 + t].data();
            }
            pool.run_split_multi_native(packed ? p : f, jobs, kN);
        }
        double most = 0;
        for (const auto& o : out[0])
            for (const float v : o) most = (std::max)(most, v == -7.f ? 0. : (double) std::fabs(v));
        bool same = most > 1e-6 && std::isfinite(most);
        for (int i = 0; i < kN * 4; ++i) same = same && !std::memcmp(out[0][i].data(), out[1][i].data(), pk::kLatent * 4);
        if (!same) std::printf("FAIL pool: round %d (largest output %g)\n", round, most), ++fail;
    }
    std::printf("pool: 20 rounds of %d experts, %d wrong\n", kN, fail);
    return fail;
}

// Experts read from memory, far more of them than the caches hold: microseconds each for `threads` threads, one an expert.
void processor_bench(std::mt19937& rng) {
    if (!cpu::cpu_avx512_gfni_ok()) return;
    constexpr int kN = 96, kWays = 4;   // MXFP4 and packed, each with the newest instructions and with AVX2
    std::vector<std::vector<uint8_t>> x, y;
    const auto first = made_up(rng, 0.25, 90, 40);
    const auto unpacked = reference(first);
    for (int i = 0; i < kN; ++i) x.push_back(first), y.push_back(unpacked);
    const Token tk = token(rng, 0.12);
    for (const int threads : {1, 6, 12})
        for (int which = 0; which < 2; ++which) {
            double best[kWays] = {1e9, 1e9, 1e9, 1e9};
            for (int rep = 0; rep < 5; ++rep)
                for (int packed = 0; packed < kWays; ++packed) {
                    std::atomic<int> next{0};
                    const auto work = [&] {
                        std::vector<float> out(pk::kFF);
                        float* o = out.data();
                        const void* act = tk.act.data();
                        const float* h = tk.h.data();
                        for (int i; (i = next.fetch_add(1)) < kN;) {
                            const bool old = packed >= 2;
                            if (packed % 2 && !which) (old ? pk::up_rows_avx2 : pk::up_rows_gfni)(x[i].data(), &act, 1, &o, 0, pk::kFF);
                            else if (packed % 2) (old ? pk::down_rows_avx2 : pk::down_rows_gfni)(x[i].data(), &h, 1, &o, 0, pk::kLatent);
                            else if (!which) (old ? cpu::mxfp4_256_down_rows : cpu::mxfp4_512_down_rows)(y[i].data(), pk::kLatent / 32 * 17, pk::kLatent, &act, 1, &o, 0, pk::kFF);
                            else (old ? cpu::mxfp4_256_sparse_down_rows : cpu::mxfp4_512_sparse_down_rows)(y[i].data() + pk::kUpBytes, pk::kLatent, pk::kFF, &h, 1, &o, 0, pk::kLatent);
                        }
                    };
                    const auto t0 = std::chrono::steady_clock::now();
                    std::vector<std::thread> pool;
                    for (int t = 1; t < threads; ++t) pool.emplace_back(work);
                    work();
                    for (auto& t : pool) t.join();
                    best[packed] = (std::min)(best[packed], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kN);
                }
            std::printf("bench: processor, %2d threads, W%d: MXFP4 %.1f us an expert, packed %.1f; without GFNI, MXFP4 on AVX2 %.1f, packed %.1f\n", threads, which + 1, best[0], best[1], best[2], best[3]);
        }
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return std::printf("packed_expert_test: no GPU\n"), 77;
    std::mt19937 rng(20261225);
    const int cpu_fail = processor(rng) + through_pool(rng);
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) processor_bench(rng);
    std::vector<std::vector<uint8_t>> xs;
    for (const double share : {0.0, 0.01, 0.25, 0.5, 0.9, 1.0}) xs.push_back(made_up(rng, share));
    const auto ys = on_card(xs);
    int fail = cpu_fail;
    for (size_t i = 0; i < xs.size(); ++i) {
        const auto want = reference(xs[i]);
        size_t bad = 0, first = 0;
        for (size_t k = 0; k < want.size(); ++k)
            if (ys[i][k] != want[k] && !bad++) first = k;
        if (bad) std::printf("FAIL expert %zu: %zu of %zu bytes differ, the first at %zu\n", i, bad, want.size(), first), ++fail;
    }
    std::vector<std::vector<uint8_t>> layer;
    for (int i = 0; i < 64; ++i) layer.push_back(made_up(rng, 0.25));
    double us = 0;
    on_card(layer, &us);
    std::printf("bench: %.1f us an expert (64 at once), %.0f GB/s written\n", us, pk::kCardBytes / us / 1000);
    std::printf("packed_expert_test: %s\n", fail ? "FAILED" : "all ok");
    return fail != 0;
}
