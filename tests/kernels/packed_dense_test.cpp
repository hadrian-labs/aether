// tests/kernels/packed_dense_test.cpp - products of packed dense matrices (packed_dense.hpp) against a scalar reading of the format
// in double precision, for 1 to 32 activation rows, alone and two together, by rows and on the tensor cores with the same bits; then the times beside MXFP8 at a model's sizes.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/packed_dense.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace bk = basalt::kernels;
namespace pd = basalt::kernels::packed_dense;

namespace {

int g_fail = 0;
cudaStream_t g_stream = nullptr;
void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)), std::exit(1);
}

struct Host {
    std::vector<uint8_t> data;
    pd::Matrix m;
};

// Row r of the matrix, read weight by weight as the header describes it.
std::vector<double> row_of(const Host& h, int r) {
    const pd::Matrix& m = h.m;
    const int R = 256 / m.runs, block = r / R, row = r % R, here = std::min(R, m.rows - block * R);
    const size_t n = (size_t) m.rows * m.runs;
    std::vector<double> out((size_t) m.runs * 256);
    for (int run = 0; run < m.runs; ++run) {
        const size_t at = (size_t) block * R * m.runs + run * here + row;
        const auto bit = [&](int group, int t) -> int {
            if (t < 0) return 0;
            uint32_t w;
            std::memcpy(&w, h.data.data() + 4 * ((size_t) (8 * group + t / 32) * n + at), 4);
            return w >> (t % 32) & 1;
        };
        for (int t = 0; t < 256; ++t) {
            int number = (bit(0, t - 2) ^ bit(0, t - 4)) | (bit(0, t) ^ bit(0, t - 5) ^ bit(0, t - 6)) << 1;
            for (int j = 1; j < m.bits; ++j) number |= bit(j, t) << (j + 1);
            const uint32_t sb = ((uint32_t) h.data[n * 32 * m.bits + (size_t) (t / 32) * n + at] << 20) + 0x33000000u;
            float scale;
            std::memcpy(&scale, &sb, 4);
            out[(size_t) run * 256 + 32 * (t / 32) + (t % 4) * 8 + (t % 32) / 4] = ((double) m.level[number] - m.mid) * m.unit * scale;
        }
    }
    return out;
}

Host made_up(std::mt19937& rng, int rows, int runs, int bits) {
    Host h;
    h.data.resize(pd::bytes(rows, runs, bits));
    const size_t words = (size_t) rows * runs * 32 * bits;
    for (size_t i = 0; i < h.data.size(); ++i) h.data[i] = i < words ? (uint8_t) rng() : (uint8_t) (40 + rng() % 90);
    // in one block of 32 of every six only levels close to mid: p = 01..1 or 10..0
    const size_t n = (size_t) rows * runs;
    for (size_t at = 0; at < 8 * n; ++at) {
        if (rng() % 6) continue;
        const bool up = rng() & 1;
        for (int j = 1; j < bits; ++j) {
            const uint32_t v = (j == bits - 1) == up ? 0xffffffffu : 0u;
            std::memcpy(h.data.data() + 4 * (8 * (size_t) j * n + at), &v, 4);
        }
    }
    h.m.rows = rows, h.m.runs = runs, h.m.bits = bits;
    for (int i = 0; i < 2 << bits; ++i) h.m.level[i] = (uint8_t) (i * 127 / ((2 << bits) - 1));
    h.m.mid = 63.38f, h.m.unit = 3.3e-4f;
    return h;
}

struct Card {
    void* p = nullptr;
    explicit Card(size_t n) { check(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Card() { cudaFree(p); }
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;
};

double against_plain(Host& a, Host* b, int cols, std::mt19937& rng, int step_rows) {
    const int K = a.m.runs * 256, out = a.m.rows + (b ? b->m.rows : 0), ld = out + 3;
    std::normal_distribution<float> g;
    std::vector<float> x((size_t) K * cols);
    for (float& v : x) v = g(rng);
    Card xc(x.size() * 4), xq(bk::native_q8_1_bytes(K, cols)), y((size_t) ld * cols * 4), wa(a.data.size()), wb(b ? b->data.size() : 4);
    check(cudaMemcpy(xc.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    check(cudaMemcpy(wa.p, a.data.data(), a.data.size(), cudaMemcpyHostToDevice), "copy");
    if (b) check(cudaMemcpy(wb.p, b->data.data(), b->data.size(), cudaMemcpyHostToDevice), "copy");
    check(cudaMemset(y.p, 0x7f, (size_t) ld * cols * 4), "memset");
    bk::native_quantize_q8_1(static_cast<const float*>(xc.p), xq.p, K, cols, g_stream);
    pd::Matrix ma = a.m, mb;
    ma.data = static_cast<const uint8_t*>(wa.p);
    if (b) mb = b->m, mb.data = static_cast<const uint8_t*>(wb.p);
    check(pd::product(ma, b ? &mb : nullptr, xq.p, static_cast<float*>(y.p), ld, cols, g_stream, pd::Path::Rows), "product");
    check(cudaStreamSynchronize(g_stream), "wait");
    std::vector<float> got((size_t) ld * cols), other(got.size());
    // the tensor cores give the same bits
    Card y2((size_t) ld * cols * 4);
    check(cudaMemset(y2.p, 0x7f, (size_t) ld * cols * 4), "memset");
    check(pd::product(ma, b ? &mb : nullptr, xq.p, static_cast<float*>(y2.p), ld, cols, g_stream, pd::Path::Tiles), "product, tiles");
    check(cudaStreamSynchronize(g_stream), "wait");
    check(cudaMemcpy(other.data(), y2.p, other.size() * 4, cudaMemcpyDeviceToHost), "read y2");
    std::vector<uint8_t> q(bk::native_q8_1_bytes(K, cols));
    check(cudaMemcpy(got.data(), y.p, got.size() * 4, cudaMemcpyDeviceToHost), "read y");
    check(cudaMemcpy(q.data(), xq.p, q.size(), cudaMemcpyDeviceToHost), "read xq");
    size_t unlike = 0;
    for (size_t i = 0; i < got.size(); ++i) unlike += std::memcmp(&got[i], &other[i], 4) != 0;
    if (unlike) std::fprintf(stderr, "FAIL tiles: %zu of %zu values unlike the rows' (%d rows, %d runs, %d bits, %d columns)\n", unlike, got.size(), out, a.m.runs, a.m.bits, cols), ++g_fail;
    std::vector<double> xd((size_t) K * cols);
    for (size_t i = 0; i < xd.size(); ++i) {
        const uint8_t* blk = q.data() + i / 32 * 36;
        uint16_t hf;
        std::memcpy(&hf, blk, 2);
        const double step = std::ldexp((double) ((hf & 1023) | (hf >> 10 & 31 ? 1024 : 0)), std::max(hf >> 10 & 31, 1) - 25);
        xd[i] = step * (int8_t) blk[4 + i % 32];
    }
    double worst = 0, top = 0;
    for (int r = 0; r < out; r += r + step_rows < out || r == out - 1 ? step_rows : out - 1 - r) {
        const std::vector<double> w = r < a.m.rows ? row_of(a, r) : row_of(*b, r - a.m.rows);
        for (int c = 0; c < cols; ++c) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += w[(size_t) k] * xd[(size_t) c * K + k];
            worst = std::max(worst, std::fabs(s - got[(size_t) c * ld + r])), top = std::max(top, std::fabs(s));
        }
    }
    for (int c = 0; c < cols; ++c)
        for (int r = out; r < ld; ++r) {
            uint32_t v;
            std::memcpy(&v, &got[(size_t) c * ld + r], 4);
            if (v != 0x7f7f7f7fu) std::fprintf(stderr, "FAIL wrote behind row %d\n", c), ++g_fail;
        }
    return worst / top;
}

// The matrix as MXFP8 by the converter's rule, from the same FP32 values.
std::vector<uint8_t> plain_mxfp8(const Host& h) {
    const pd::Matrix& m = h.m;
    std::vector<uint8_t> out(pd::mxfp8_bytes(m.rows, m.runs));
    const int R = 256 / m.runs;
    const size_t n = (size_t) m.rows * m.runs;
    float value[64];
    for (int i = 0; i < 64; ++i) {
        const volatile float level = (float) m.level[i] - m.mid;
        value[i] = level * m.unit;
    }
    for (int r = 0; r < m.rows; ++r)
        for (int run = 0; run < m.runs; ++run) {
            const int block = r / R, here = std::min(R, m.rows - block * R);
            const size_t at = (size_t) block * R * m.runs + run * here + r % R;
            const auto bit = [&](int group, int t) -> int {
                if (t < 0) return 0;
                uint32_t w;
                std::memcpy(&w, h.data.data() + 4 * ((size_t) (8 * group + t / 32) * n + at), 4);
                return w >> (t % 32) & 1;
            };
            for (int w = 0; w < 8; ++w) {
                const uint32_t sb = ((uint32_t) h.data[n * 32 * m.bits + (size_t) w * n + at] << 20) + 0x33000000u;
                float scale, v[32], top = 0;
                std::memcpy(&scale, &sb, 4);
                for (int t = 32 * w; t < 32 * w + 32; ++t) {
                    int number = (bit(0, t - 2) ^ bit(0, t - 4)) | (bit(0, t) ^ bit(0, t - 5) ^ bit(0, t - 6)) << 1;
                    for (int j = 1; j < m.bits; ++j) number |= bit(j, t) << (j + 1);
                    const volatile float x = value[number] * scale;
                    v[(t % 4) * 8 + (t % 32) / 4] = x, top = std::max(top, std::fabs(x));
                }
                int e = -127;
                if (top > 0) {
                    e = std::ilogb(top) - 8;
                    if (std::ldexp(top, -e) > 448.f) ++e;
                }
                uint8_t* g = out.data() + ((size_t) r * m.runs + run) * 264 + w / 4 * 132;
                g[w % 4] = (uint8_t) (e + 127);
                for (int i = 0; i < 32; ++i) {
                    // the nearest of all codes, the even one of two as near
                    const double x = std::fabs(std::ldexp((double) v[i], -e));
                    int best = 0;
                    double off = 1e9;
                    for (int c = 0; c < 127; ++c) {
                        const double y = c < 8 ? c / 512.0 : std::ldexp(8 + (c & 7), (c >> 3) - 10);
                        const double d = std::fabs(y - x);
                        if (d < off || (d == off && c % 2 == 0)) off = d, best = c;
                    }
                    g[4 + w % 4 * 32 + i] = (uint8_t) (best ? best | (v[i] < 0 ? 128 : 0) : 0);
                }
            }
        }
    return out;
}

std::vector<uint8_t> card_mxfp8(const Host& h) {
    const size_t n = pd::mxfp8_bytes(h.m.rows, h.m.runs);
    Card w(h.data.size()), out(n + 64);
    check(cudaMemcpy(w.p, h.data.data(), h.data.size(), cudaMemcpyHostToDevice), "copy");
    check(cudaMemset(out.p, 0xA7, n + 64), "memset");
    pd::Matrix m = h.m;
    m.data = static_cast<const uint8_t*>(w.p);
    check(pd::to_mxfp8(m, static_cast<uint8_t*>(out.p), g_stream), "to_mxfp8");
    check(cudaStreamSynchronize(g_stream), "wait");
    std::vector<uint8_t> got(n + 64);
    check(cudaMemcpy(got.data(), out.p, n + 64, cudaMemcpyDeviceToHost), "read");
    for (size_t i = n; i < n + 64; ++i)
        if (got[i] != 0xA7) return std::fprintf(stderr, "FAIL wrote behind the MXFP8 matrix\n"), ++g_fail, got;
    got.resize(n);
    return got;
}

// A few shapes, eight of each one after another: ms, the best of a few.
struct Kind {
    const char* name;
    int n, rows, below, runs, bits;
};
void bench() {
    const Kind kinds[] = {{"two parts", 8, 16384, 2048, 12, 4}, {"wide", 8, 3072, 0, 32, 4}, {"wide", 8, 3072, 0, 32, 5},
                          {"tall", 8, 8192, 0, 12, 4}, {"tall", 8, 8192, 0, 12, 5}};
    cudaEvent_t s, e;
    check(cudaEventCreate(&s), "event"), check(cudaEventCreate(&e), "event");
    constexpr int kW = 9;
    double sum[3][kW] = {}, unpack = 0;
    const int windows[kW] = {1, 2, 3, 4, 6, 8, 12, 16, 32};
    for (const Kind& k : kinds) {
        const int K = k.runs * 256, out = k.rows + k.below;
        const size_t one = pd::bytes(k.rows, k.runs, k.bits), two = pd::bytes(k.below, k.runs, 5), fp8 = (size_t) out * (K / 128) * 132;
        Card packed((one + two) * k.n), wide(fp8 * k.n), scratch(fp8 + 64), x((size_t) K * 32 * 4), xq(bk::native_q8_1_bytes(K, 32)), y((size_t) out * 32 * 4), scores((size_t) 64 << 20);
        check(cudaMemset(packed.p, 0x5a, (one + two) * k.n), "memset"), check(cudaMemset(wide.p, 0x35, fp8 * k.n), "memset");
        // the engine keeps the down matrices of a single session in its paired layout
        bool paired = out == 3072;
        for (int i = 0; i < k.n && paired; ++i)
            if (!bk::native_mxfp8_pairs(static_cast<uint8_t*>(wide.p) + fp8 * i, K, scratch.p, fp8 + 64, paired)) paired = false;
        check(cudaMemset(x.p, 0x3c, (size_t) K * 32 * 4), "memset");
        bk::native_quantize_q8_1(static_cast<const float*>(x.p), xq.p, K, 32, g_stream);
        std::printf("bench: %-10s %d bits, %4.0f MB for %4.0f in MXFP8%s |", k.name, k.bits, (one + two) * k.n / 1e6, fp8 * k.n / 1e6, paired ? ", paired" : "");
        for (int wi = 0; wi < kW; ++wi) {
            double best[3] = {1e9, 1e9, 1e9};
            for (int round = 0; round < 6; ++round)
                for (int form = 0; form < 3; ++form) {
                    const bk::PdlScope scope(true, true);
                    check(cudaEventRecord(s, g_stream), "event");
                    for (int i = 0; i < k.n; ++i) {
                        if (form == 0 && windows[wi] == 32 && bk::native_mxfp8_full32(static_cast<uint8_t*>(wide.p) + fp8 * i, xq.p, static_cast<float*>(y.p), K, out, paired, scores.p, (size_t) 64 << 20, g_stream)) continue;
                        if (form == 0 && paired) {
                            bk::native_mxfp8_paired_mmvq(static_cast<uint8_t*>(wide.p) + fp8 * i, xq.p, static_cast<float*>(y.p), K, windows[wi], g_stream);
                            continue;
                        }
                        if (form == 0) {
                            bk::native_mxfp8_mmvq(static_cast<uint8_t*>(wide.p) + fp8 * i, xq.p, static_cast<float*>(y.p), K, out, windows[wi], g_stream);
                            continue;
                        }
                        const auto mat = [&](int rows, int bits, size_t at) {
                            pd::Matrix m;
                            m.data = static_cast<uint8_t*>(packed.p) + (one + two) * i + at;
                            m.rows = rows, m.runs = k.runs, m.bits = bits, m.mid = 63.f, m.unit = 1e-3f;
                            for (int l = 0; l < 64; ++l) m.level[l] = (uint8_t) (2 * l);
                            return m;
                        };
                        const pd::Matrix a = mat(k.rows, k.bits, 0), b = mat(k.below, 5, one);
                        check(pd::product(a, k.below ? &b : nullptr, xq.p, static_cast<float*>(y.p), out, windows[wi], g_stream, form == 1 ? pd::Path::Rows : pd::Path::Auto), "product");
                    }
                    check(cudaEventRecord(e, g_stream), "event"), check(cudaEventSynchronize(e), "event");
                    float ms = 0;
                    check(cudaEventElapsedTime(&ms, s, e), "time");
                    if (round) best[form] = std::min(best[form], (double) ms);
                }
            std::printf(" %d: %.2f %.2f %.2f |", windows[wi], best[0], best[1], best[2]);
            for (int f = 0; f < 3; ++f) sum[f][wi] += best[f];
        }
        double open = 1e9;
        for (int round = 0; round < 6; ++round) {
            const bk::PdlScope scope(true, true);
            check(cudaEventRecord(s, g_stream), "event");
            for (int i = 0; i < k.n; ++i) {
                pd::Matrix m;
                m.data = static_cast<uint8_t*>(packed.p) + (one + two) * i;
                m.rows = k.rows, m.runs = k.runs, m.bits = k.bits, m.mid = 63.f, m.unit = 1e-3f;
                for (int l = 0; l < 64; ++l) m.level[l] = (uint8_t) (2 * l);
                check(pd::to_mxfp8(m, static_cast<uint8_t*>(wide.p) + fp8 * i, g_stream), "to_mxfp8");
                if (!k.below) continue;
                m.data += one, m.rows = k.below, m.bits = 5;
                check(pd::to_mxfp8(m, static_cast<uint8_t*>(wide.p) + fp8 * i + pd::mxfp8_bytes(k.rows, k.runs), g_stream), "to_mxfp8");
            }
            check(cudaEventRecord(e, g_stream), "event"), check(cudaEventSynchronize(e), "event");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, s, e), "time");
            if (round) open = std::min(open, (double) ms);
        }
        unpack += open;
        std::printf(" to MXFP8 %.2f\n", open);
    }
    std::printf("bench: all to MXFP8 %.2f ms\n", unpack);
    std::printf("bench: all, ms a pass (activation rows: MXFP8, packed by rows, as the engine takes them) |");
    for (int wi = 0; wi < kW; ++wi) std::printf(" %d: %.2f %.2f %.2f |", windows[wi], sum[0][wi], sum[1][wi], sum[2][wi]);
    std::printf("\n");
    cudaEventDestroy(s), cudaEventDestroy(e);
}

int run() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return std::puts("no CUDA device"), 77;
    check(cudaStreamCreate(&g_stream), "stream");
    std::mt19937 rng(5);
    double worst = 0;
    int cases = 0;
    const auto take = [&](double off, int rows, int runs, int bits, int cols) {
        worst = std::max(worst, off), ++cases;
        if (!(off < 2e-6)) std::fprintf(stderr, "FAIL %d rows, %d runs, %d bits, %d columns: off by %.1e\n", rows, runs, bits, cols, off), ++g_fail;
    };
    for (const int bits : {4, 5})
        for (const int runs : {12, 16, 48, 1, 7})
            for (const int cols : {1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 32}) {
                const int rows = 1 + (int) (rng() % 90);
                Host h = made_up(rng, rows, runs, bits);
                take(against_plain(h, nullptr, cols, rng, 1), rows, runs, bits, cols);
            }
    for (const int runs : {12, 16})
        for (const int cols : {1, 2, 3, 5, 8, 9}) {
            Host a = made_up(rng, 70 + (int) (rng() % 9), runs, 4), b = made_up(rng, 30 + (int) (rng() % 9), runs, 5);
            take(against_plain(a, &b, cols, rng, 1), a.m.rows, runs, 45, cols);
        }
    int same = 0, tried = 0;
    for (const int bits : {4, 5})
        for (const int runs : {12, 16, 48, 1, 7})
            for (int k = 0; k < 2; ++k) {
                Host h = made_up(rng, 1 + (int) (rng() % 60), runs, bits);
                if (k) for (size_t i = (size_t) h.m.rows * runs * 32 * bits; i < h.data.size(); ++i) h.data[i] = (uint8_t) rng();   // every scale there is
                ++tried;
                if (card_mxfp8(h) == plain_mxfp8(h)) ++same;
                else std::fprintf(stderr, "FAIL as MXFP8: %d rows, %d runs, %d bits\n", h.m.rows, runs, bits), ++g_fail;
            }
    std::printf("packed_dense_test: %d of %d matrices as MXFP8 byte for byte\n", same, tried);
    std::printf("packed_dense_test: %d products, off by at most %.1e of the largest value\n", cases, worst);
    std::fflush(stdout);
    bench();
    std::printf("packed_dense_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail != 0;
}

}  // namespace

int main() try {
    return run();
} catch (const std::exception& e) {
    return std::fprintf(stderr, "FAIL packed_dense_test: %s\n", e.what()), 1;
}
