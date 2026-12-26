// The prompt path's MXFP8 experts (type 46 at N x FF, gate, up and down) on the FP8 block-scaled tensor cores
// (prefill/moe_mxfp8.hpp), the weights read in place from the blobs: the tokens' activations as MXFP8 once per layer,
// gate/up with the SwiGLU into FP32 H rows, H to MXFP8, down into Dm's FP32 rows. Every chunk size takes it: the
// streamed walk's layers grouped on the GPU (mx8_flat, no host sync), the others in the host-planned groups of
// Group::compute_mx8.
#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <algorithm>

namespace basalt::prefill {
using namespace detail;

namespace {

// the products of n experts whose blob addresses `t` holds: rows bounds[0] .. bounds[n] (device, absolute rows of the
// layer; at most max_rows of them), gate/up reading token src[row] of the activation planes
void mx8_products(const Mx8Ptrs& p, const mxfp8::BlobTable& t, const int32_t* bounds, int64_t max_rows, const int32_t* src,
                  int64_t tokens, int64_t rows_total, size_t down_off, float* dm, cudaStream_t cs) {
    const int n = t.n;
    mxfp8::write_table(t, p.blobs, cs);
    mxfp8::plan_blocks(bounds, n, p.blk_off, cs);
    const int64_t blocks = mxfp8::max_blocks(max_rows, n);
    mxfp8::Product gu;
    gu.blobs = p.blobs;
    gu.w_rows = 2 * FF;
    gu.w_cols = N;
    gu.n = n;
    gu.act = p.xa;
    gu.act_rows = tokens;
    gu.bounds = bounds;
    gu.blk_off = p.blk_off;
    gu.blocks = blocks;
    gu.ids = src;
    gu.dst = p.hf;
    gu.ld_dst = FF;
    gu.swiglu = true;
    mxfp8::run(gu, cs);
    mxfp8::quantize_range(p.hf, FF, FF, p.ha, rows_total, bounds, bounds + n, max_rows, cs);
    mxfp8::Product dn;
    dn.blobs = p.blobs;
    dn.w_off = down_off;
    dn.w_rows = N;
    dn.w_cols = FF;
    dn.n = n;
    dn.act = p.ha;
    dn.act_rows = rows_total;
    dn.bounds = bounds;
    dn.blk_off = p.blk_off;
    dn.blocks = blocks;
    dn.dst = dm;
    dn.ld_dst = N;
    mxfp8::run(dn, cs);
}

}  // namespace

bool Prefill::Run::Chunk::Experts::mx8_flat() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on the MXFP8 tensor cores (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const Mx8Ptrs p = mx8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T);
    mxfp8::quantize_tokens(m.mixed32(T, m.cs), T, N, N, p.xa, m.cs);
    fused::group(m.ids, T * K, (int) K, E, p.grp, m.slot_dev, m.src_dev, m.cs);
    // moe_fused.hpp's tables: cnt[E], then off[E + 1] (each expert's first row, absolute)
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(p.grp) + E;
    const auto& f = lay.fmt[(size_t) l];
    // batches of at most kTableMax experts in id order, of which at most a third of the ring streamed: the next
    // batch's blobs arrive while one computes
    const size_t per = (size_t) std::min<int>(mxfp8::kTableMax, std::max(1, m.ring / 3));
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    for (int32_t e = 0; e < E;) {
        mxfp8::BlobTable t;
        const int32_t e0 = e;
        const size_t k0 = k;
        for (; e < E && e - e0 < mxfp8::kTableMax; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                t.blob[e - e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                t.blob[e - e0] = m.cache->device_slot(rs);
                if (t.blob[e - e0] == nullptr) {
                    err = "prefill: a resident expert's slot is past the expert cache's live end";
                    return false;
                }
                ++owner.stats_.experts_resident;
            }
        }
        t.n = e - e0;
        if (k > k0) {   // one copy stream, in order: the batch's last blob covers the others
            if (!wait_issued(k - 1) || !chunk.wait_copy((int) ((k - 1) % (size_t) m.ring))) return false;
        }
        core::progress_beat();
        mx8_products(p, t, off_dev + e0, T * K, m.src_dev, T, T * K, f.down_off, m.Dm, m.cs);
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            if (!chunk.record_used(rel, m.cs)) return false;
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

// A layer of NVFP4 and MXFP8 experts (an Aether pack), grouped on the GPU: batches of consecutive experts of one format in
// id order, each through its own format's products, into the same FP32 rows.
bool Prefill::Run::Chunk::Experts::mixed_v8_flat() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on the NVFP4 and MXFP8 tensor cores (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const Fp4FusedPtrs fp = fp4_fused_ptrs(m.Xq, m.Hq, m.GU, m.T, E);
    const Mx8Ptrs mp = mx8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T, al256(fp4_x_bytes((size_t) m.T, E)));
    m.fp4_tokens(T, fp.a4x, fp.gsx, m.cs);
    mxfp8::quantize_tokens(m.mixed32(T, m.cs), T, N, N, mp.xa, m.cs);
    fused::group(m.ids, T * K, (int) K, E, fp.grp, m.slot_dev, m.src_dev, m.cs);
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(fp.grp) + E;
    fp4::plan_blocks(off_dev, E, fp.tile_off, fp.blk_off, m.cs, fp.blk_gate);
    const auto &f4 = format_of(false), &f8 = format_of(true);
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    // expert e's blob: the ring's next slot when it is streamed (false with `more` false at the batch's share of the ring)
    const auto blob_of = [&](int32_t e, size_t k0, size_t per, const uint8_t*& blob, bool& more) {
        if (k < kend && seq[k].e == e) {
            if (k - k0 == per) { more = false; return true; }
            blob = m.stage_dev[k % (size_t) m.ring];
            ++k;
            return true;
        }
        const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
        blob = rs < 0 ? nullptr : m.cache->device_slot(rs);
        if (blob == nullptr) {
            err = rs < 0 ? "prefill: an expert is neither resident nor streamed"
                         : "prefill: a resident expert's slot is past the expert cache's live end";
            return false;
        }
        ++owner.stats_.experts_resident;
        return true;
    };
    for (int32_t e = 0; e < E;) {
        const bool mx8 = lay.gu_type(l, e) == GGML_TYPE_MXFP8;
        const int32_t e0 = e;
        const size_t k0 = k;
        const int cap = mx8 ? mxfp8::kTableMax : fp4::kMaxBatch;
        const size_t per = (size_t) std::min<int>(cap, std::max(1, m.ring / 3));
        mxfp8::BlobTable t;
        fp4::Batch b;
        for (bool more = true; e < E && e - e0 < cap && (lay.gu_type(l, e) == GGML_TYPE_MXFP8) == mx8; ++e) {
            const uint8_t* blob = nullptr;
            if (!blob_of(e, k0, per, blob, more)) return false;
            if (!more) break;
            if (mx8) t.blob[e - e0] = blob;
            else b.blob[e - e0] = blob;
        }
        if (k > k0) {
            if (!wait_issued(k - 1) || !chunk.wait_copy((int) ((k - 1) % (size_t) m.ring))) return false;
        }
        core::progress_beat();
        if (mx8) {
            t.n = e - e0;
            mx8_products(mp, t, off_dev + e0, T * K, m.src_dev, T, T * K, f8.down_off, m.Dm, m.cs);
        } else {
            b.n = e - e0;
            b.bounds = off_dev + e0;
            b.tile_off = fp.tile_off + e0;
            b.blk_off = fp.blk_off + e0;
            b.blk_gate = fp.blk_gate + e0;
            b.ids = m.src_dev;
            b.a4x = fp.a4x;
            b.gsx = fp.gsx;
            b.tokens = T;
            b.total_rows = T * K;
            b.down_off = f4.down_off;
            b.tail_off = f4.bytes - f4.tail;
            b.h_bf16 = reinterpret_cast<uint16_t*>(m.H);
            b.a4h = fp.a4h;
            b.gsh = fp.gsh;
            b.dm = m.Dm;   // FP32 rows, beside the MXFP8 experts' (dm16 null)
            b.n_embd = (int) N; b.ff = (int) FF;
            b.blobs = fp4_blobs(b.blob, b.n, fp.blobs);
            b.two = b.blobs != nullptr;
            fp4::run_batch(b, m.cs);
        }
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            if (!chunk.record_used(rel, m.cs)) return false;
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::mx8_flush() {
    if (fp4_n == 0) return true;
    if (gg_nslots > 0 && !experts.chunk.wait_copy(gg_slots[gg_nslots - 1])) return false;
    const Mx8Ptrs p = mx8_ptrs(m.Xq, m.H, m.Hq, m.GU, m.T, mx8_xq_off());
    mxfp8::BlobTable t;
    t.n = fp4_n;
    for (int i = 0; i < fp4_n; ++i) t.blob[i] = fp4_blob[i];
    // prepare_products' absolute bounds of the walk's experts: the group's rows are contiguous
    const int64_t rows = m.bounds_host[fp4_j0 + (size_t) fp4_n] - m.bounds_host[fp4_j0];
    mx8_products(p, t, m.bounds_dev + fp4_j0, rows, m.src_dev, T, T * K, format_of(true).down_off, m.Dm, m.cs);
    if (gg_nslots > 0) {   // the blobs are read: give the ring slots back
        const int rel_slot = gg_slots[gg_nslots - 1];
        if (!experts.chunk.record_used(rel_slot, m.cs)) return false;
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel_slot;
        gg_nslots = 0;
    }
    fp4_n = 0;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_mx8(size_t j, const uint8_t* blob_dev, int slot) {
    if (fp4_n == 0) fp4_j0 = j;
    fp4_blob[fp4_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    // groups of MMQ_GROUP experts in the staged and resident walks (the staging ring holds two groups, each copy
    // waited for before its expert joins); the streamed walk gives each slot back after its own expert
    if (!stream_all && (mixed_v8_l ? fp4_n < MMQ_GROUP : j % MMQ_GROUP != MMQ_GROUP - 1) && j + 1 < order.size()) return true;
    return mx8_flush();
}

}  // namespace basalt::prefill
