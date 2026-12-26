// tests/core/expert_tier_packed_test.cpp - the shared expert tier over packed experts (kernels/packed_expert.hpp): RAM holds each
// at its own size, and whatever way one takes to the card (the start's seeding, a layer's fetch into a slot or into the scratch, a
// promotion behind it, a lend and the restore after it) its place there holds the unpacked expert, byte for byte. The
// processor's rows from RAM equal those of an unpacked tier.
#include "../kernels/packed_expert_ref.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

using namespace basalt;
namespace pk = kernels::packed;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kLayers = 2, kExperts = 24, kSlots = 6, kMxfp4 = 39;

struct Rig {
    std::unique_ptr<core::ExpertTier> tier;
    float* rows = nullptr;
    ~Rig() {
        tier.reset();
        cudaFreeHost(rows);
    }
};

bool open(Rig& rig, const std::string& path, int fd, uint64_t file_bytes, const std::vector<std::vector<uint8_t>>* packed, int scratch, std::string& err) {
    core::ExpertTierSpec spec;
    spec.area = "basalt test";
    spec.name = "test";
    spec.n_layers = kLayers;
    spec.n_expert = kExperts;
    spec.top_k = 4;
    spec.n_embd = pk::kLatent;
    spec.n_ff = pk::kFF;
    uint64_t at = 0;
    for (int l = 0; l < kLayers; ++l) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = lay.d_type = kMxfp4;
        lay.blob_bytes = pk::kCardBytes;
        lay.relu2 = 16.f;
        lay.offset = at;
        uint64_t in = 0;
        for (int e = 0; e < kExperts; ++e) {
            const uint64_t bytes = packed ? (*packed)[(size_t) l * kExperts + e].size() : pk::kCardBytes;
            if (packed) lay.packed_offset.push_back(in), lay.packed_bytes.push_back(bytes);
            in += bytes;
        }
        at += in;
        spec.layers.push_back(lay);
    }
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, file_bytes);
    spec.diag_tier_ram = kExperts;
    spec.diag_tier_vram = kSlots;
    spec.admit_uses = 1;
    spec.lend_segment = 2ull << 20;
    spec.fetch_scratch = scratch;
    spec.sparse_down = true;
    rig.tier = std::make_unique<core::ExpertTier>(spec);
    if (cudaHostAlloc((void**) &rig.rows, 128 * pk::kLatent * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) return false;
    core::ExpertTier::Reserve reserve;
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
    reserve.homes = total_b;   // copies only
    core::LoadPlan plan;
    core::Loader loader;
    return rig.tier->open(reserve, rig.rows, plan, err) && loader.run(plan, err) && rig.tier->attach(err);
}

// PackedLanding::put_in_place on its own: experts of all sizes into places with gaps, full and nearly empty, twice into the same
// memory with nothing but the events between; every place right, and nothing written outside the first place to `end`.
int in_place() {
    constexpr int kKinds = 6, kPlaces = 40, kGuard = 1;
    std::mt19937 rng(9);
    std::vector<std::vector<uint8_t>> x, y;
    for (int i = 0; i < kKinds; ++i) x.push_back(packed_ref::made_up(rng, i / (kKinds - 1.0), 118, 8)), y.push_back(packed_ref::reference(x.back()));
    uint8_t *host = nullptr, *card = nullptr;
    core::PackedLanding landing;
    std::string err;
    cudaStream_t st = nullptr;
    cudaEvent_t done = nullptr;
    const size_t whole = (size_t) (kPlaces + 2 * kGuard) * pk::kCardBytes;
    if (cudaHostAlloc((void**) &host, kKinds * pk::expert_bytes(pk::kUnits), cudaHostAllocDefault) != cudaSuccess || cudaMalloc((void**) &card, whole) != cudaSuccess ||
        cudaStreamCreate(&st) != cudaSuccess || cudaEventCreate(&done) != cudaSuccess || !landing.open(pk::expert_bytes(pk::kUnits), err))
        return std::fprintf(stderr, "in place: %s\n", err.c_str()), 1;
    for (int i = 0; i < kKinds; ++i) std::memcpy(host + i * pk::expert_bytes(pk::kUnits), x[(size_t) i].data(), x[(size_t) i].size());
    uint8_t* const first = card + kGuard * pk::kCardBytes;
    int fail = 0, checked = 0;
    std::vector<uint8_t> back(pk::kCardBytes);
    for (const int n : {kPlaces, 37, 20, 5, 1, kPlaces}) {
        cudaMemset(card, 0xA7, whole);
        std::vector<int> kind(kPlaces, -1);
        for (int round = 0; round < 2; ++round) {   // the second set of copies is queued while the first may still be unpacking
            std::vector<int> places(kPlaces);
            for (int i = 0; i < kPlaces; ++i) places[(size_t) i] = i;
            std::shuffle(places.begin(), places.end(), rng);
            places.resize((size_t) n);
            std::sort(places.begin(), places.end());
            std::fill(kind.begin(), kind.end(), -1);
            std::vector<core::PackedLanding::Copy> c;
            for (const int p : places) {
                kind[(size_t) p] = n == kPlaces ? kKinds - 1 - (round + p) % 2 : (int) (rng() % kKinds);
                c.push_back({host + kind[(size_t) p] * pk::expert_bytes(pk::kUnits), x[(size_t) kind[(size_t) p]].size(), first + p * pk::kCardBytes, round == 0});
            }
            fail += landing.put_in_place(c.data(), c.size(), first + kPlaces * pk::kCardBytes, {done}, st) != cudaSuccess;
            fail += cudaEventRecord(done, st) != cudaSuccess;
        }
        fail += cudaStreamSynchronize(st) != cudaSuccess;
        for (int p = -kGuard; p < kPlaces + kGuard; ++p) {
            const bool guard = p < 0 || p >= kPlaces;
            if (!guard && kind[(size_t) p] < 0) continue;
            fail += cudaMemcpy(back.data(), first + p * (std::ptrdiff_t) pk::kCardBytes, back.size(), cudaMemcpyDeviceToHost) != cudaSuccess;
            const bool right = guard ? std::all_of(back.begin(), back.end(), [](uint8_t v) { return v == 0xA7; }) : back == y[(size_t) kind[(size_t) p]];
            if (!right) std::fprintf(stderr, "FAIL in place: %d experts, place %d\n", n, p), ++fail;
            ++checked;
        }
    }
    landing.close();
    cudaStreamSynchronize(st);
    cudaEventDestroy(done), cudaStreamDestroy(st), cudaFree(card), cudaFreeHost(host);
    std::printf("expert_tier_packed_test: in place: %d places read back, %d wrong\n", checked, fail);
    return fail;
}

// A layer's worth of experts from page-locked memory to the card: packed through the landing, and unpacked as they are.
int bench() {
    constexpr int kN = 48, kPlaces = 48;
    std::mt19937 rng(5);
    const auto x = packed_ref::made_up(rng, 0.25, 118, 8);
    uint8_t *host = nullptr, *card = nullptr;
    core::PackedLanding landing;
    std::string err;
    cudaStream_t st = nullptr;
    if (cudaHostAlloc((void**) &host, kN * pk::kCardBytes, cudaHostAllocDefault) != cudaSuccess || cudaMalloc((void**) &card, kPlaces * pk::kCardBytes) != cudaSuccess ||
        cudaStreamCreate(&st) != cudaSuccess || !landing.open(x.size(), err))
        return std::fprintf(stderr, "bench: %s\n", err.c_str()), 1;
    std::vector<core::PackedLanding::Copy> copies;
    std::vector<void*> to;
    std::vector<const void*> from;
    std::vector<size_t> len;
    for (int i = 0; i < kN; ++i) {
        std::memcpy(host + i * pk::kCardBytes, x.data(), x.size());
        copies.push_back({host + i * pk::kCardBytes, x.size(), card + i % kPlaces * pk::kCardBytes});
        to.push_back(card + i % kPlaces * pk::kCardBytes), from.push_back(host + i * pk::kCardBytes), len.push_back(pk::kCardBytes);
    }
    for (int n : {1, 4, kN}) {
        double best[2] = {1e9, 1e9};
        for (int rep = 0; rep < 12; ++rep)
            for (int packed = 0; packed < 2; ++packed) {
                cudaStreamSynchronize(st);
                const auto t0 = std::chrono::steady_clock::now();
                if (packed) (void) landing.put(copies.data(), (size_t) n, st);
                else if (!core::memcpy_batch_async({to.begin(), to.begin() + n}, {from.begin(), from.begin() + n}, {len.begin(), len.begin() + n}, st)) return 1;
                cudaStreamSynchronize(st);
                best[packed] = std::min(best[packed], std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
        std::printf("bench: %2d experts to the card: MXFP4 %.0f us, packed %.0f us, unpacked there\n", n, best[0], best[1]);
    }
    landing.close();
    cudaStreamDestroy(st);
    cudaFree(card), cudaFreeHost(host);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) return std::printf("expert_tier_packed_test: no GPU, skipped\n"), 77;
    if (!pk::cpu_ok()) return std::printf("expert_tier_packed_test: no AVX2, skipped\n"), 77;
    if (argc == 2 && !std::strcmp(argv[1], "--bench")) return bench();
    g_fail += in_place();
    std::mt19937 rng(77);
    std::vector<std::vector<uint8_t>> packed, unpacked;
    for (int i = 0; i < kLayers * kExperts; ++i) {
        packed.push_back(i < 12 ? packed_ref::made_up(rng, 0.09 * i, 118, 8) : packed[(size_t) i % 12]);   // 12 of them, each its own size
        if (i >= 12) packed.back()[pk::kBase1] = (uint8_t) i;                                              // and the others told apart
        unpacked.push_back(i < 12 ? packed_ref::reference(packed.back()) : unpacked[(size_t) i % 12]);
        const uint32_t step = packed.back()[pk::kStep1] | packed.back()[pk::kStep1 + 1] << 8;
        for (int b = 0; b < 8; ++b) unpacked.back()[(size_t) b * 17] = (uint8_t) (packed.back()[pk::kBase1] - (step >> (2 * b) & 3));
    }
    const std::string dir = BASALT_TEST_TMPDIR, files[2] = {dir + "/expert_tier_packed_test.bin", dir + "/expert_tier_plain_test.bin"};
    uint64_t sizes[2] = {};
    int fds[2];
    for (int f = 0; f < 2; ++f) {
        std::ofstream out(files[f], std::ios::binary | std::ios::trunc);
        for (const auto& x : f ? unpacked : packed) {
            std::vector<uint8_t> y = x;
            if (f) {   // the plain tier turns W2 by columns itself: rows here
                for (int r = 0; r < pk::kLatent; ++r)
                    for (int c = 0; c < pk::kFF; ++c) {
                        const uint8_t* const group = x.data() + pk::kUpBytes + (size_t) (c / 32) * pk::kLatent * 17;
                        uint8_t* const block = y.data() + pk::kUpBytes + ((size_t) r * (pk::kFF / 32) + c / 32) * 17;
                        const uint8_t two = group[pk::kLatent + (size_t) (c % 32) * (pk::kLatent / 2) + r / 64 * 32 + r % 32];
                        const uint8_t code = r % 64 < 32 ? two & 15 : two >> 4;
                        if (c % 32 == 0) std::memset(block, 0, 17), block[0] = group[r];
                        block[1 + c % 16] |= (uint8_t) (c % 32 < 16 ? code : code << 4);
                    }
            }
            out.write((const char*) y.data(), (std::streamsize) y.size());
            sizes[f] += y.size();
        }
        out.close();
        fds[f] = platform::open_fd_utf8(files[f]);
        CHECK(fds[f] >= 0);
    }
    for (int scratch : {0, 8}) {
        std::string err;
        Rig a, b;
        const bool ok = open(a, files[0], fds[0], sizes[0], &packed, scratch, err) && open(b, files[1], fds[1], sizes[1], nullptr, scratch, err);
        if (!ok) std::fprintf(stderr, "open: %s\n", err.c_str());
        CHECK(ok);
        if (!ok) break;
        core::ExpertTier& tier = *a.tier;
        CHECK(tier.landing() && !b.tier->landing() && tier.sparse_down() && b.tier->sparse_down());
        CHECK(tier.ram_bytes() == sizes[0]);
        int looked = 0;
        const auto right = [&](const uint8_t* dev, int l, int e) {
            std::vector<uint8_t> back(pk::kCardBytes);
            ++looked;
            return cudaMemcpy(back.data(), dev, back.size(), cudaMemcpyDeviceToHost) == cudaSuccess && back == unpacked[(size_t) l * kExperts + e];
        };
        const auto all_right = [&] {
            bool good = true;
            for (int l = 0; l < kLayers; ++l)
                for (int e = 0; e < kExperts; ++e) {
                    const core::ExpertTier::Source s = tier.locate(l, e);
                    if (s.dev) good = good && right(s.dev, l, e);
                    else good = good && s.pinned && !std::memcmp(s.pinned, packed[(size_t) l * kExperts + e].data(), packed[(size_t) l * kExperts + e].size());
                }
            return good;
        };
        CHECK(all_right());
        int fetched = 0;
        const auto run = [&](int tokens) {
            for (int t = 0; t < tokens; ++t) {
                tier.begin_token(4);
                for (int l = 0; l < kLayers; ++l) {
                    int32_t ids[5];
                    for (int i = 0; i < 5; ++i)
                        do ids[i] = (int32_t) (rng() % kExperts);
                        while (std::find(ids, ids + i, ids[i]) != ids + i);
                    core::ExpertTier::Lookup lk;
                    CHECK(tier.lookup(l, ids, 5, lk, err));
                    tier.fetch(l, lk);
                    CHECK(tier.await_fetch(nullptr, err));
                    if (t % 8 == 0) {   // what the layer's kernels would read now
                        CHECK(cudaStreamSynchronize(nullptr) == cudaSuccess);
                        for (int i = 0; i < 5; ++i)
                            if (lk.fetched[i]) {
                                CHECK(right(lk.dev[i], l, ids[i]));
                                ++fetched;
                            }
                    }
                    tier.release_fetch(nullptr);
                    tier.promote(l, lk);
                    tier.mark_gap(nullptr);
                    tier.pump(l, 3);
                }
            }
            tier.settle();
        };
        run(160);
        CHECK(all_right());
        CHECK(fetched > 0);
        // an error of somebody else's still pending on this thread neither stops a copy nor disappears
        {
            void* none = nullptr;
            CHECK(cudaMalloc(&none, (size_t) 1 << 50) != cudaSuccess);
            const cudaError_t pending = cudaPeekAtLastError();
            CHECK(pending != cudaSuccess);
            run(20);
            CHECK(cudaPeekAtLastError() == pending);
            (void) cudaGetLastError();
            CHECK(all_right());
        }
        size_t free_b = 0, total_b = 0;
        for (int round = 0; round < 3; ++round) {
            CHECK(core::gpu_mem_info(&free_b, &total_b) == cudaSuccess);
            const int64_t full = tier.slots();
            CHECK(tier.lend((uint64_t) free_b - tier.free_floor() + (uint64_t) full * pk::kCardBytes / 2, true));
            CHECK(tier.slots() < full && tier.lent_data());
            CHECK(cudaMemset(tier.lent_data(), 0x5a, tier.lent_bytes()) == cudaSuccess);
            CHECK(all_right());
            CHECK(tier.reclaim(err, true));
            CHECK(tier.slots() == full);
            CHECK(all_right());
            run(20);
        }
        // the processor's share: the same rows from both tiers
        std::vector<float> x(pk::kLatent), out[2];
        for (float& v : x) v = std::normal_distribution<float>(0.f, 1.f)(rng);
        int compared = 0;
        for (int l = 0; l < kLayers; ++l)
            for (int e = 0; e < kExperts; ++e) {
                if (tier.locate(l, e).dev || b.tier->locate(l, e).dev) continue;
                for (int k = 0; k < 2; ++k) {
                    core::ExpertTier& t = k ? *b.tier : tier;
                    const int32_t id = e;
                    core::ExpertTier::Lookup lk;
                    out[k].assign(pk::kLatent, 0.f);
                    t.begin_token(1);
                    CHECK(t.lookup(l, &id, 1, lk, err));
                    t.start_cpu(l, x.data(), lk, out[k].data(), false);
                    t.finish_cpu();
                }
                CHECK(!std::memcmp(out[0].data(), out[1].data(), pk::kLatent * 4) && std::any_of(out[0].begin(), out[0].end(), [](float v) { return v != 0.f; }));
                ++compared;
            }
        CHECK(compared > 0);
        std::printf("expert_tier_packed_test: scratch %d: %d experts read back from the card, %d of them just fetched; %d from the processor\n", scratch, looked, fetched, compared);
    }
    {   // a pack whose list gives an expert 96 bytes that its own flags do not: refused before anything reads by them
        auto wrong = packed;
        wrong[30].resize(wrong[30].size() + 96);
        wrong[31].resize(wrong[31].size() - 96);
        std::string err;
        Rig c;
        CHECK(!open(c, files[0], fds[0], sizes[0], &wrong, 0, err));
        CHECK(err.find("expert 6 of layer 1") != std::string::npos && err.find("damaged") != std::string::npos);
        std::printf("expert_tier_packed_test: a wrong size is refused: %s\n", err.c_str());
    }
    for (int f = 0; f < 2; ++f) {
        platform::close_fd(fds[f]);
        std::error_code ec;
        std::filesystem::remove(files[f], ec);
    }
    std::printf("expert_tier_packed_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail != 0;
}
