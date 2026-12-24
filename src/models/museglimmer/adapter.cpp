// src/models/museglimmer/adapter.cpp - the Muse-Glimmer-1.5 dense hybrid-attention adapter: registers the
// architecture, loads its pack into the shared dense stack (NVFP4_PLANES / Q8_0 / F8_E4M3 / STQ-PAIR1 dense FFN +
// optional DFlash 2 block drafter) and hands out its sessions.
#include "models/museglimmer/adapter.hpp"

#include "aether/core/diag.hpp"
#include "aether/core/gpu_mem_info.hpp"
#include "aether/core/loader.hpp"
#include "aether/core/mapped_table.hpp"
#include "aether/core/model_file.hpp"
#include "aether/core/on_device.hpp"
#include "aether/kernels/exl3_kernels.hpp"
#include "aether/log.hpp"
#include "aether/model/flags.hpp"
#include "aether/model/rope_flags.hpp"
#include "aether/model/split_hooks.hpp"
#include "aether/models/vram_reserve.hpp"
#include "aether/program/flag_rules.hpp"
#include "aether/program/options.hpp"
#include "models/museglimmer/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace aether::models::museglimmer {
namespace {

program::VramReserve vram_reserve(const model::LoadRequest& req) {
    return program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
}

bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
    const auto u = [&](const char* k) {
        const MetaValue* v = gg.get(std::string("museglimmer.dflash.") + k);
        return v ? (int) v->u : 0;
    };
    const auto f = [&](const char* k) {
        const MetaValue* v = gg.get(std::string("museglimmer.dflash.") + k);
        return v ? (float) v->num() : 0.0f;
    };
    d.block = u("block_size");
    d.mask_id = u("mask_token_id");
    d.conv_group = u("conv_group");
    d.rank = u("selector_rank");
    d.top_k = u("selector_top_k");
    d.window = u("sliding_window");
    d.n_head = u("attention.head_count");
    d.n_kv = u("attention.head_count_kv");
    d.head_dim = u("attention.key_length");
    d.theta = f("rope.freq_base");
    d.eps = f("attention.layer_norm_rms_epsilon");
    const int n_blocks = u("block_count");
    d.target_layers.clear();
    if (const MetaValue* t = gg.get("museglimmer.dflash.target_layers"))
        for (const MetaValue& x : t->items) d.target_layers.push_back((int) x.u);
    bool targets_ok = !d.target_layers.empty();
    for (int tl : d.target_layers) targets_ok = targets_ok && tl >= 0 && tl < n_layers;
    const int ck = u("conv_kernel");
    const bool conv_ok = (ck == 0 && d.conv_group == 0) || (ck == 2 && d.conv_group > 0 && H % d.conv_group == 0);
    if (d.block < 2 || d.block > 16 || !targets_ok || !conv_ok || n_blocks <= 0 || d.n_kv <= 0 || d.n_head <= 0 ||
        d.n_head % d.n_kv != 0 || d.n_head / d.n_kv > 8 || (d.head_dim != 128 && d.head_dim != 256) || d.top_k <= 0 ||
        d.top_k > 64 || d.rank <= 0 || d.window <= 0) {
        err = "museglimmer: the pack's block drafter has a shape the engine does not run";
        return false;
    }
    d.layers.clear();
    for (int l = 0; l < n_blocks; ++l) d.layers.emplace_back();
    d.present = true;
    return true;
}

uint64_t weight_bytes(const TensorInfo& t) { return (tensor_payload_bytes(t) + 255) & ~(uint64_t) 255; }

bool on_card(const std::string& name, const dense::Options& o, int lo, int hi) {
    if (name.starts_with("blk.")) {
        const int il = std::atoi(name.c_str() + 4);
        return il >= lo && il < hi;
    }
    return lo == 0 && (name.starts_with("output") || (o.drafter == dense::Drafter::Block && name.starts_with("dflash.")));
}

dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, const std::string& kv,
                           int64_t kv_resident) {
    const auto has = [&](const char* name) {
        for (const TensorInfo& t : gg.tensors())
            if (t.name == name) return true;
        return false;
    };
    const bool block = draft && has("dflash.fc.0.weight");
    dense::Options o;
    o.max_context = max_context;
    o.sessions = sessions;
    o.spec = spec;
    o.draft = draft;
    o.drafter = block ? dense::Drafter::Block : dense::Drafter::None;
    o.vision = false;
    o.kv_int8 = kv == "int8";
    o.kv_fp4 = false;
    o.kv_k8v5 = false;
    o.kv_resident = kv_resident;
    o.arch = "museglimmer";
    return o;
}

std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers) {
    std::vector<uint64_t> layer((size_t) n_layers, 0);
    for (const TensorInfo& t : gg.tensors()) {
        if (!t.name.starts_with("blk.")) continue;
        const int il = std::atoi(t.name.c_str() + 4);
        if (il >= 0 && il < n_layers) layer[(size_t) il] += weight_bytes(t);
    }
    return layer;
}

model::SplitSpec plan_pack(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                           const std::vector<int>& devices, int reserve_mib, bool stq) {
    const std::vector<uint64_t> layer = layer_weights(gg, g.n_layers);
    uint64_t main_weights = 0;
    for (const TensorInfo& t : gg.tensors())
        if (!t.name.starts_with("blk.") && on_card(t.name, o, 0, 0)) main_weights += weight_bytes(t);
    constexpr uint64_t kMargin = 512ull << 20;
    const uint64_t reserve = ((uint64_t) std::max(reserve_mib, 0) << 20) + kMargin;
    model::SplitSpec s = dense::split_spec(g, o, bd, layer, main_weights, (int) devices.size(), stq);
    for (size_t i = 0; i < devices.size(); ++i) {
        size_t free_b = 0, total = 0;
        const core::OnDevice on(devices[i]);
        aether::core::gpu_mem_info(&free_b, &total);
        const uint64_t keep = i == 0 ? reserve : kMargin;
        s.room.push_back(free_b > keep ? free_b - keep : 0);
    }
    return s;
}

class Loaded final : public model::LoadedModel, private model::SplitHooks {
public:
    ~Loaded() override {
        model_.reset();
        for (auto& [dev, b] : blocks_) {
            const core::OnDevice on(dev);
            cudaFree(b.base);
        }
        if (embd_) cudaFreeHost(embd_);
        if (embd_dev_) {
            const core::OnDevice on(embd_dev_id_);
            cudaFree(embd_dev_);
        }
    }

    const model::ModelDesc& desc() const override { return desc_; }

    std::string gpu_report(int card) const override {
        if (card < 0) return {};
        if (split_at_ > 0) return split_report((size_t) card);
        return {};
    }

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) override {
        std::string err;
        if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
        program::log_vram_reserve("aether museglimmer", vram_reserve(req));
        if (!plan_load(req, reads, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override {
        if (std::string err; !dense::attach_drafter(*model_, err)) return {model::Status::Error, err};
        const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20;
        for (int i = 0; i < slots_; ++i) {
            std::string err;
            if (i > 0 && !dense::room_for_session(*model_, reserve)) {
                aether::log::info("aether museglimmer", "%d slots of %d: the next would leave the KV pool short of one conversation "
                                  "of the whole context", i, req.sessions);
                break;
            }
            std::unique_ptr<model::ModelSession> s = dense::make_session(*model_, err);
            if (!s) return {model::Status::Error, err};
            sessions.push_back(std::move(s));
        }
        if (std::string err; !dense::size_kv_pool(*model_, reserve, err))
            return {model::Status::Error, err};
        return {};
    }

private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err) {
        const std::string& path = req.paths.front();
        const GgufFile gg(path);
        desc_ = describe_meta(gg);
        dense::Geometry g = geometry(gg, err);
        if (!err.empty()) return false;
        if (!stq_layer_types(gg, g.n_layers, stq_gu_, stq_d_, err)) return false;

        g.rope.scaling.freq_base = g.rope.theta;
        g.rope.scaling.orig_ctx = (double) (g.context_length > 0 ? g.context_length : 262144);
        if (!model::resolve_rope_scaling(req.rope, model::rope_keys(gg, "museglimmer"), req.max_context, "aether museglimmer",
                                         g.rope.scaling, err)) {
            err = "museglimmer: " + err;
            return false;
        }
        g.rope.theta = (float) g.rope.scaling.freq_base;
        const int64_t longest = g.rope.scaling.type == kernels::RopeScalingType::None
                                    ? g.context_length
                                    : (int64_t) (g.rope.scaling.orig_ctx / g.rope.scaling.freq_scale());
        if (longest > 0 && req.max_context > longest) {
            err = "museglimmer: --max-context " + std::to_string((long long) req.max_context) + " is beyond the model's " +
                  std::to_string((long long) longest);
            return false;
        }

        for (const TensorInfo& t : gg.tensors()) tensors_[t.name] = t;
        dense::Options o = run_options(gg, req.max_context, req.sessions, req.spec, req.draft, req.kv, req.kv_resident);
        o.kv_pool = req.kv_pool && req.gpus.mode != program::GpuMode::Split && o.kv_resident == 0;
        const bool want_block = o.drafter == dense::Drafter::Block;
        plan_file_ = plan_.file(path);

        dense::BlockDrafter bd_meta;
        if (want_block && !block_meta(gg, bd_meta, g.n_embd, g.n_layers, err)) return false;
        if (want_block) bd_meta.window = (int) std::min<int64_t>(bd_meta.window, req.max_context);

        dense::Weights w;
        const int H = g.n_embd;
        const TensorInfo* te = embedding(gg, H, g.n_vocab, err);
        if (!te) return false;
        const uint64_t embd_bytes = tensor_payload_bytes(*te);
        core::LoadItem embd_it;
        embd_it.file = plan_file_;
        embd_it.off = gg.data_start() + te->offset;
        embd_it.bytes = embd_bytes;
        core::MappedTable embd;
        {
            int main_dev = 0;
            if (!req.gpus.cards.empty()) main_dev = req.gpus.cards[0].device;
            else (void) cudaGetDevice(&main_dev);
            const core::OnDevice on(main_dev);
            auto alloc_embd = [&](uint64_t b) -> void* {
                void* p = nullptr;
                if (cudaMalloc(&p, b) != cudaSuccess) return nullptr;
                embd_dev_ = p;
                return p;
            };
            if (!core::alloc_mapped_or_vram(embd_bytes, embd_it, "aether museglimmer", "the token embedding", alloc_embd, embd, err))
                return false;
        }
        embd_ = embd.host;
        embd_dev_id_ = embd.device;
        plan_.add(embd_it);
        w.embd = embd.dev;
        w.embd_type = (int) te->type;

        if (req.gpus.cards.size() > 1) {
            if (req.gpus.mode != program::GpuMode::Split) {
                err = "museglimmer: multi-GPU uses --gpu-mode split";
                return false;
            }
            gg_ = &gg;
            geo_ = &g;
            opt_ = &o;
            bd_ = &bd_meta;
            req_ = &req;
            if (!split_open(req.gpus, err)) return false;
        }

        const bool many = bounds_.size() > 2;
        if (many) {
            const int nc = (int) bounds_.size() - 1;
            for (int c = 0; c < nc; ++c) {
                const core::OnDevice on(req.gpus.cards[(size_t) c].device);
                if (!reserve_block(gg, o, bounds_[(size_t) c], bounds_[(size_t) c + 1], err)) return false;
            }
        } else {
            const int end = split_at_ > 0 ? split_at_ : g.n_layers;
            if (!reserve_block(gg, o, 0, end, err)) return false;
            if (split_at_ > 0) {
                const core::OnDevice on(req.gpus.cards[1].device);
                if (!reserve_block(gg, o, split_at_, g.n_layers, err)) return false;
            }
        }

        w.out_norm = floats(gg, "output_norm.weight", H, err);
        if (!w.out_norm) return false;
        const auto head_it = tensors_.find("output.weight");
        if (head_it == tensors_.end() || head_it->second.shape.size() < 2) {
            err = "museglimmer: the pack has no output.weight";
            return false;
        }
        const int64_t head_rows = (int64_t) head_it->second.shape[1];
        const int64_t padded_vocab = ((int64_t) g.n_vocab + 127) / 128 * 128;
        if (head_rows != g.n_vocab && head_rows != padded_vocab) {
            err = "museglimmer: output.weight has " + std::to_string((long long) head_rows) + " rows (expected " +
                  std::to_string(g.n_vocab) + " or " + std::to_string((long long) padded_vocab) + ")";
            return false;
        }
        if (!linear(gg, "output", head_rows, H, w.head, err)) return false;

        dense::Weights peer_w;
        std::vector<dense::Weights> chain_w(many ? bounds_.size() - 1 : 0);
        for (int il = 0; il < g.n_layers; ++il) {
            dense::Layer L, P;
            L.kind = P.kind = g.kinds[(size_t) il];
            int owner = 0;
            if (many && il >= bounds_[1]) {
                int c = 1;
                while (c + 1 < (int) bounds_.size() && il >= bounds_[(size_t) c + 1]) ++c;
                owner = c;
                const uint64_t before = dev_bytes_;
                const core::OnDevice on(req.gpus.cards[(size_t) c].device);
                if (!layer(gg, g, il, P, err)) return false;
                peer_bytes_ += dev_bytes_ - before;
                dev_bytes_ = before;
            } else if (split_at_ > 0 && il >= split_at_) {
                const uint64_t before = dev_bytes_;
                const core::OnDevice on(req.gpus.cards[1].device);
                if (!layer(gg, g, il, P, err)) return false;
                peer_bytes_ += dev_bytes_ - before;
                dev_bytes_ = before;
            } else if (!layer(gg, g, il, L, err)) {
                return false;
            }
            w.layers.push_back(L);
            peer_w.layers.push_back(P);
            if (many) {
                const int nc = (int) bounds_.size() - 1;
                for (int c = 1; c < nc; ++c) {
                    dense::Layer E;
                    E.kind = g.kinds[(size_t) il];
                    chain_w[(size_t) c].layers.push_back(c == owner ? P : E);
                }
            }
        }
        if (want_block && !block_drafter(gg, w.dflash, H, g.n_layers, err)) return false;
        if (want_block) w.dflash.window = (int) std::min<int64_t>(w.dflash.window, req.max_context);

        size_t free_b = 0, total_b = 0;
        aether::core::gpu_mem_info(&free_b, &total_b);
        aether::log::info("aether museglimmer", "%zu tensors, %.2f GiB on the GPU, %.2f GiB of embedding in %s; "
                          "%.2f GiB free", n_tensors_, (double) dev_bytes_ / 1073741824.0, (double) embd_bytes / 1073741824.0,
                          embd_ ? "page-locked RAM" : "VRAM", (double) free_b / 1073741824.0);
        if (split_at_ > 0 && !many)
            aether::log::info("aether museglimmer", "layer split: %.2f GiB of layers %d-%d on CUDA%d",
                              (double) peer_bytes_ / 1073741824.0, split_at_, g.n_layers - 1, req.gpus.cards[1].device);

        o.host_embedding_bytes = embd_ ? embd_bytes : 0;
        o.gpu_weight_bytes = dev_bytes_ + peer_bytes_ + (embd_dev_ ? embd_bytes : 0);
        o.layer_end = split_at_;
        o.layer_bytes = layer_weights(gg, g.n_layers);

        const uint64_t full_s = dense::session_bytes(g, o.max_context, false, o.kv_format(), o.kv_resident, 0, split_at_);
        const auto need = [&](int slots) {
            return dense::shared_bytes(g, o.max_context, slots, o.kv_format(), o.kv_resident) +
                   (o.kv_pool ? full_s : (uint64_t) slots * full_s) + (split_at_ > 0 ? dense::stage_main_bytes(g, w.dflash) + dense::split_chunk_bytes(g, w.dflash, has_stq()) : 0);
        };
        const uint64_t reserve = (uint64_t) vram_reserve(req).mib << 20, rest = reserve + (256ull << 20);
        if (o.kv_pool && o.sessions > 1 && need(o.sessions) + rest > free_b && need(1) + rest <= free_b) {
            aether::log::info("aether museglimmer", "1 slot of %d: the memory does not hold several slots' windows", o.sessions);
            o.sessions = 1;
        }
        slots_ = std::max(o.sessions, 1);
        const uint64_t need_b = need(o.sessions);
        if (need_b + rest > free_b) {
            err = "museglimmer: " + std::to_string((long long) o.sessions) + " session(s) of " +
                  std::to_string((long long) o.max_context) + " cells need " +
                  std::to_string((unsigned long long) (need_b >> 20)) + " MiB, " +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB are free; lower --max-context or --max-running";
            return false;
        }

        model_ = dense::make_model(g, w, o, err);
        if (!model_) return false;
        if (many) {
            std::vector<int> devs;
            devs.reserve(req.gpus.cards.size());
            for (const model::GpuCards::Card& c : req.gpus.cards) devs.push_back(c.device);
            if (!dense::attach_split_chain(*model_, devs.data(), bounds_.data(), chain_w.data(), (int) devs.size(), err)) return false;
        } else if (split_at_ > 0 && !dense::attach_split(*model_, req.gpus.cards[1].device, split_at_, peer_w, err)) {
            return false;
        }
        reads.append(plan_);
        return true;
    }

    model::SplitSpec split_spec(const model::GpuCards& c) const override {
        std::vector<int> devices;
        devices.reserve(c.cards.size());
        for (const model::GpuCards::Card& card : c.cards) devices.push_back(card.device);
        return plan_pack(*gg_, *geo_, *opt_, *bd_, devices, vram_reserve(*req_).mib, has_stq());
    }
    bool has_stq() const {
        return std::any_of(stq_gu_.begin(), stq_gu_.end(), [](int t) { return t != 0; });
    }

    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override {
        if (devices.size() < 2) {
            err = "museglimmer: layer split requires at least two GPUs";
            return false;
        }
        for (size_t i = 1; i < devices.size(); ++i)
            if (devices[i] == devices[0]) {
                err = "museglimmer: layer split cannot reuse card 0";
                return false;
            }
        split_at_ = cut.first[1];
        split_need_ = cut.need;
        bounds_.clear();
        if (devices.size() > 2) {
            bounds_.assign(cut.first.begin(), cut.first.end());
            bounds_.push_back(geo_->n_layers);
        }
        std::string line = "layer split:";
        for (size_t i = 0; i < devices.size(); ++i) {
            const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : geo_->n_layers;
            char buf[96];
            std::snprintf(buf, sizeof buf, " layers %d-%d (%.2f GiB) on CUDA%d%s", cut.first[i], end - 1,
                          (double) cut.need[i] / 1073741824.0, devices[i], i + 1 == devices.size() ? "" : ",");
            line += buf;
        }
        aether::log::info("aether museglimmer", "%s", line.c_str());
        return true;
    }

    std::string split_part(size_t card) const override {
        return std::string(card == 0 ? "head, drafter, " : "") + "their cells (" + model::gib(split_need_[card]) + ")";
    }

    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err) {
        const int H = g.n_embd, AQ = g.n_head * g.head_dim, KV = g.n_kv * g.head_dim;
        const std::string p = "blk." + std::to_string(il) + ".";
        L.kind = dense::Mixer::Attention;
        L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
        L.ffn_norm = floats(gg, p + "ffn_norm.weight", H, err);
        if (!L.attn_norm || !L.ffn_norm) return false;
        if (tensors_.count(p + "post_attention_norm.weight")) {
            L.post_attn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            if (!L.post_attn_norm) return false;
        }
        if (tensors_.count(p + "post_ffn_norm.weight")) {
            L.post_ffn_norm = floats(gg, p + "post_ffn_norm.weight", H, err);
            if (!L.post_ffn_norm) return false;
        }
        if (!linear(gg, p + "attn_q", 2 * AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
            !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err))
            return false;
        L.q_norm = floats(gg, p + "attn_q_norm.weight", g.head_dim, err);
        L.k_norm = floats(gg, p + "attn_k_norm.weight", g.head_dim, err);
        if (!L.q_norm || !L.k_norm) return false;

        const int gu_t = il < (int) stq_gu_.size() ? stq_gu_[(size_t) il] : 0;
        const int d_t = il < (int) stq_d_.size() ? stq_d_[(size_t) il] : 0;
        if (gu_t > 0) {
            if (!kernels::exl3_expert_supported(gu_t, d_t, H, g.n_ff)) {
                err = "museglimmer: layer " + std::to_string(il) + " STQ types (" + std::to_string(gu_t) + "," +
                      std::to_string(d_t) + ") not supported at H=" + std::to_string(H) + ", F=" + std::to_string(g.n_ff);
                return false;
            }
            const size_t blob_bytes = kernels::exl3_expert_layout(gu_t, d_t, H, g.n_ff).bytes;
            const TensorInfo* bt = need(gg, p + "ffn_stq", kTypeI8, (int64_t) blob_bytes, err);
            if (!bt) return false;
            L.stq_blob = (const uint8_t*) upload(gg, *bt, err);
            if (!L.stq_blob) return false;
            L.stq_gu_type = gu_t;
            L.stq_d_type = d_t;
            return true;
        }
        if (!linear(gg, p + "ffn_gate", g.n_ff, H, L.gate, err) || !linear(gg, p + "ffn_up", g.n_ff, H, L.up, err) ||
            !linear(gg, p + "ffn_down", H, g.n_ff, L.down, err))
            return false;
        return true;
    }

    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err) {
        if (!block_meta(gg, d, H, n_layers, err)) return false;
        d.layers.clear();
        d.present = false;
        const auto u = [&](const char* k) {
            const MetaValue* v = gg.get(std::string("museglimmer.dflash.") + k);
            return v ? (int) v->u : 0;
        };
        const int layers = u("block_count"), ff = u("feed_forward_length");
        if (ff <= 0) {
            err = "museglimmer: the pack's block drafter has an invalid feed_forward_length";
            return false;
        }
        const int AQ = d.n_head * d.head_dim, KV = d.n_kv * d.head_dim;
        const int conv = d.conv_group > 0 ? 2 * 2 * (H / d.conv_group) : 0;
        for (size_t j = 0; j < d.target_layers.size(); ++j) {
            d.fc.emplace_back();
            if (!linear(gg, "dflash.fc." + std::to_string(j), H, H, d.fc.back(), err)) return false;
        }
        d.hidden_norm = floats(gg, "dflash.hidden_norm.weight", H, err);
        d.norm = floats(gg, "dflash.norm.weight", H, err);
        if (!d.hidden_norm || !d.norm) return false;
        for (int l = 0; l < layers; ++l) {
            const std::string p = "dflash.blk." + std::to_string(l) + ".";
            dense::BlockDrafter::Layer L;
            L.attn_norm = floats(gg, p + "attn_norm.weight", H, err);
            L.ffn_norm = floats(gg, p + "post_attention_norm.weight", H, err);
            L.q_norm = floats(gg, p + "attn_q_norm.weight", d.head_dim, err);
            L.k_norm = floats(gg, p + "attn_k_norm.weight", d.head_dim, err);
            if (conv > 0) {
                L.base_a = floats(gg, p + "attn_conv.base", 4 * (int64_t) H, err);
                L.base_f = floats(gg, p + "ffn_conv.base", 4 * (int64_t) H, err);
                if (!L.base_a || !L.base_f ||
                    !linear(gg, p + "attn_conv", conv, H, L.conv_a, err) ||
                    !linear(gg, p + "ffn_conv", conv, H, L.conv_f, err))
                    return false;
            }
            if (!L.attn_norm || !L.ffn_norm || !L.q_norm || !L.k_norm ||
                !linear(gg, p + "attn_q", AQ, H, L.q, err) || !linear(gg, p + "attn_k", KV, H, L.k, err) ||
                !linear(gg, p + "attn_v", KV, H, L.v, err) || !linear(gg, p + "attn_output", H, AQ, L.o, err) ||
                !linear(gg, p + "ffn_gate", ff, H, L.gate, err) || !linear(gg, p + "ffn_up", ff, H, L.up, err) ||
                !linear(gg, p + "ffn_down", H, ff, L.down, err))
                return false;
            d.layers.push_back(L);
        }
        d.sel_h = bf16(gg, "dflash.selector.hidden.weight", (int64_t) d.rank * H, err);
        d.pred = bf16(gg, "dflash.selector.pred", (int64_t) d.rank * desc_.n_vocab, err);
        d.succ = bf16(gg, "dflash.selector.succ", (int64_t) d.rank * desc_.n_vocab, err);
        if (!d.sel_h || !d.pred || !d.succ) return false;
        if (gg.find("dflash.selector.unary_scale") != nullptr) {
            d.sel_u_scale = floats(gg, "dflash.selector.unary_scale", d.block - 1, err);
            d.sel_c_scale = floats(gg, "dflash.selector.corr_scale", d.block - 1, err);
            if (!d.sel_u_scale || !d.sel_c_scale) return false;
        }
        d.present = true;
        return true;
    }

    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeBf16, elems, err);
        return t ? (const uint16_t*) upload(gg, *t, err) : nullptr;
    }

    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err) {
        (void) gg;
        auto it = tensors_.find(name);
        if (it == tensors_.end()) {
            err = "museglimmer: the pack has no " + name;
            return nullptr;
        }
        const TensorInfo* t = &it->second;
        if ((int) t->type != type || (int64_t) t->elements() != elems) {
            err = "museglimmer: " + name + " is not the expected type and size";
            return nullptr;
        }
        return t;
    }

    /// The token embedding: BF16, or Q8_0 or Q4_K rows, whose blocks carry every scale the row lookup needs.
    const TensorInfo* embedding(const GgufFile& gg, int H, int64_t n_vocab, std::string& err) {
        const auto it = tensors_.find("token_embd.weight");
        const int stored = it == tensors_.end() ? kTypeBf16 : (int) it->second.type;
        const bool blocks = stored == kTypeQ8_0 || stored == kTypeQ4_K;
        const TensorInfo* t = need(gg, "token_embd.weight", blocks ? stored : kTypeBf16, (int64_t) H * n_vocab, err);
        if (t && blocks && t->shape[0] != (uint64_t) H) {
            err = "museglimmer: token_embd.weight does not hold a token a row";
            return nullptr;
        }
        return t;
    }

    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err) {
        uint64_t bytes = 0;
        for (const TensorInfo& t : gg.tensors())
            if (on_card(t.name, o, lo, hi)) bytes += weight_bytes(t);
        int dev = 0;
        cudaGetDevice(&dev);
        Block& b = blocks_[dev];
        if (cudaMalloc((void**) &b.base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            blocks_.erase(dev);
            err = "museglimmer: out of device memory for " + std::to_string((unsigned long long) (bytes >> 20)) +
                  " MiB of weights on CUDA" + std::to_string(dev);
            return false;
        }
        b.size = bytes;
        return true;
    }

    void* take(uint64_t bytes, const std::string& name, std::string& err) {
        int dev = 0;
        cudaGetDevice(&dev);
        const auto it = blocks_.find(dev);
        const uint64_t need_b = (bytes + 255) & ~(uint64_t) 255;
        if (it == blocks_.end() || it->second.used + need_b > it->second.size) {
            err = "museglimmer: " + name + " does not fit the weights' block on CUDA" + std::to_string(dev);
            return nullptr;
        }
        void* d = it->second.base + it->second.used;
        it->second.used += need_b;
        ++n_tensors_;
        return d;
    }

    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err) {
        void* d = take(tensor_payload_bytes(t), t.name, err);
        if (!d) return nullptr;
        core::LoadItem it;
        it.file = plan_file_;
        it.off = gg.data_start() + t.offset;
        it.bytes = tensor_payload_bytes(t);
        it.dev = d;
        cudaGetDevice(&it.device);
        plan_.add(it);
        dev_bytes_ += tensor_payload_bytes(t);
        return d;
    }

    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err) {
        const TensorInfo* t = need(gg, name, kTypeF32, elems, err);
        return t ? (const float*) upload(gg, *t, err) : nullptr;
    }

    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err) {
        auto it = tensors_.find(base + ".weight");
        if (it == tensors_.end()) {
            err = "museglimmer: the pack has no " + base + ".weight";
            return false;
        }
        const int type = (int) it->second.type;
        if (err = linear_type_error(base, it->second.type, rows, cols); !err.empty()) return false;
        const TensorInfo* t = need(gg, base + ".weight", type, rows * cols, err);
        if (!t || (int64_t) t->shape[0] != cols) {
            if (err.empty()) err = "museglimmer: " + base + ".weight has the wrong shape";
            return false;
        }
        l.type = type;
        l.rows = rows;
        l.cols = cols;
        l.w = upload(gg, *t, err);
        if (!l.w) return false;
        if (type == kTypeNvfp4Planes || type == kTypeF8) {
            auto sc = tensors_.find(base + ".scale");
            if (type == kTypeF8 && base == "output" && sc != tensors_.end() && (int64_t) sc->second.elements() == rows && rows > 1) {
                l.row_scales = floats(gg, base + ".scale", rows, err);
                return l.row_scales != nullptr;
            }
            l.scale = floats(gg, base + ".scale", 1, err);
            if (!l.scale) return false;
        }
        return true;
    }

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    std::vector<int> stq_gu_, stq_d_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_dev_id_ = -1;
    core::LoadPlan plan_;
    int plan_file_ = 0;
    int slots_ = 1;   // the slots a start asks for, one where the memory does not hold several slots' windows
    int split_at_ = 0;
    std::vector<uint64_t> split_need_;
    std::vector<int> bounds_;
    uint64_t peer_bytes_ = 0;
    const GgufFile* gg_ = nullptr;
    const dense::Geometry* geo_ = nullptr;
    const dense::Options* opt_ = nullptr;
    const dense::BlockDrafter* bd_ = nullptr;
    const model::LoadRequest* req_ = nullptr;
};

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "museglimmer"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    PreTokenizer pretokenizer() const override { return {"museglimmer", pretok_glimmer, kIgnoreMerges}; }
    model::TokenNames token_names() const override {
        return {{"<|end_of_text|>", "<|eot|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "\n</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger = f.call_open + f.fn_open;
        // several calls are messages of one reply: <|eom|>, then the next one to its tool; the last ends on <|eot|>
        f.call_join = "<|eom|><|start|>assistant to=";
        f.call_join_end = "<|message|>";
        return f;
    }
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.header = "<|start|>assistant";
        f.think_open = " to=self<|message|>";
        f.think_close = "<|eom|>";
        f.answer_open = " to=user<|message|>";
        return f;
    }

    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    bool pooled_slots(const program::CommonOptions& o) const override {
        const size_t b = o.gpu_mode.find_first_not_of(" \t"), e = o.gpu_mode.find_last_not_of(" \t");
        const bool split = b != std::string::npos && o.gpu_mode.compare(b, e - b + 1, "split") == 0;
        return o.kv_pool && o.kv_resident == 0 && !split;
    }
    bool reads_beside(const program::CommonOptions& o) const override {
        return o.gpu_mode.find_first_not_of(" \t") == std::string::npos;
    }
    program::GpuModes gpu_modes() const override { return {0, 8, 0}; }   // layer split across up to 8 cards

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        (void) code;
        if (model::parse_rope_flag(a, args, o.rope)) {}
        else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
        else if (a == "--kv") o.kv = args.next("--kv");
        else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
        else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
        else if (a == "--draft-log") aether::core::diagnostics().draft_log = args.next("--draft-log");
        else return false;
        return true;
    }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? 16 : 0;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "int8") {
            aether::log::error("aether museglimmer", "--kv %s: fp16 (the default) or int8", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "aether museglimmer")) return code;
        if (o.kv_resident < 0) {
            aether::log::error("aether museglimmer", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            aether::log::error("aether museglimmer", "--spec %d: 0 (off) to 16", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? 16 : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            aether::log::warn("aether museglimmer", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && t->get("dflash.fc.0.weight") != nullptr;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace aether::models::museglimmer
