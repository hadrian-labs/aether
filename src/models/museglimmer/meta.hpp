// src/models/museglimmer/meta.hpp - what a museglimmer pack's metadata says about the model.
#pragma once

#include "aether/artifact/gguf_reader.hpp"
#include "aether/dense/model.hpp"
#include "aether/kernels/exl3_kernels.hpp"
#include "aether/kernels/nvfp4_planes.hpp"
#include "aether/model/adapter.hpp"

#include <string>
#include <vector>

namespace aether::models::museglimmer {

constexpr int kTypeF32 = 0, kTypeQ8_0 = 8, kTypeQ4_K = 12, kTypeI8 = 24, kTypeBf16 = 30, kTypeNvfp4 = 40, kTypeF8 = 44, kTypeNvfp4Planes = 45;

/// Why `<base>.weight`, of tensor type `type` and rows x cols, is not a matrix the dense kernels read; empty when it is.
inline std::string linear_type_error(const std::string& base, uint32_t type, int64_t rows, int64_t cols) {
    if (type == kTypeNvfp4)
        return "museglimmer: " + base + ".weight is NVFP4 in ggml blocks from an older pack format (NVFP4_PLANES is required)";
    if (type != kTypeQ8_0 && type != kTypeNvfp4Planes && type != kTypeF8)
        return "museglimmer: " + base + ".weight is " + ggml_type_name(type) + "; the dense kernels read Q8_0, NVFP4_PLANES and F8_E4M3";
    if (type == kTypeNvfp4Planes && !kernels::nvfp4p::fits(rows, cols))
        return "museglimmer: " + base + ".weight: NVFP4_PLANES of " + std::to_string(rows) + " x " + std::to_string(cols) +
               " (planes need rows in 128s and 64-value groups)";
    if (type == kTypeF8 && cols % 256 != 0)
        return "museglimmer: " + base + ".weight: F8_E4M3 rows of " + std::to_string(cols) + " values (the kernels read multiples of 256)";
    return {};
}

inline const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string("museglimmer.") + suffix);
}
inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}
inline bool key_bool(const GgufFile& g, const char* suffix, bool def) {
    const MetaValue* v = key(g, suffix);
    return v ? (v->u != 0) : def;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "museglimmer") return "architecture is '" + arch->s + "', this adapter requires 'museglimmer'";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "rope.dimension_count"})
        if (key_u(g, k) == 0) return std::string("missing or zero museglimmer.") + k;
    if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = "museglimmer";
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    return d;
}

/// Optional per-layer STQ-PAIR1 types (`museglimmer.stq.gu_types` / `museglimmer.stq.d_types`).
inline bool stq_layer_types(const GgufFile& g, int n_layers, std::vector<int>& gu, std::vector<int>& d, std::string& err) {
    gu.assign((size_t) n_layers, 0);
    d.assign((size_t) n_layers, 0);
    const MetaValue* vgu = key(g, "stq.gu_types");
    const MetaValue* vd = key(g, "stq.d_types");
    if (!vgu && !vd) return true;
    if (!vgu || !vd || vgu->items.size() != (size_t) n_layers || vd->items.size() != (size_t) n_layers) {
        err = "museglimmer: stq.gu_types and stq.d_types must both have block_count entries";
        return false;
    }
    for (int il = 0; il < n_layers; ++il) {
        gu[(size_t) il] = (int) vgu->items[(size_t) il].u;
        d[(size_t) il] = (int) vd->items[(size_t) il].u;
        if ((gu[(size_t) il] == 0) != (d[(size_t) il] == 0)) {
            err = "museglimmer: layer " + std::to_string(il) + " has mismatched stq types";
            return false;
        }
    }
    return true;
}

/// The dense stack's geometry from the metadata; empty `err` when it is whole.
inline dense::Geometry geometry(const GgufFile& g, std::string& err) {
    dense::Geometry o;
    o.n_layers = (int) key_u(g, "block_count");
    o.n_embd = (int) key_u(g, "embedding_length");
    o.n_ff = (int) key_u(g, "feed_forward_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) o.n_vocab = (int) t->count;
    o.n_head = (int) key_u(g, "attention.head_count");
    o.n_kv = (int) key_u(g, "attention.head_count_kv");
    o.head_dim = (int) key_u(g, "attention.key_length");
    o.context_length = (int64_t) key_u(g, "context_length");
    o.eps = 1e-5f;
    if (const MetaValue* e = key(g, "attention.layer_norm_rms_epsilon")) o.eps = (float) e->num();
    o.post_norm_eps = 1e-8f;
    if (const MetaValue* e = key(g, "attention.post_norm_rms_epsilon")) o.post_norm_eps = (float) e->num();
    o.embed_norm = key_bool(g, "embed_norm", true);
    if (const MetaValue* s = key(g, "output_multiplier")) o.logit_scale = (float) s->num();
    if (const MetaValue* c = key(g, "final_logit_softcapping")) o.logit_softcap = (float) c->num();
    o.dflash_logit_transform = key_bool(g, "dflash.logit_transform", false);

    o.rope.rot = (int) key_u(g, "rope.dimension_count");
    o.rope.theta = 500000.0f;
    if (const MetaValue* f = key(g, "rope.freq_base")) o.rope.theta = (float) f->num();
    for (int i = 0; i < 64; ++i) o.rope.axis[i] = 0;

    const int swa = (int) key_u(g, "attention.sliding_window");
    const int interval = (int) key_u(g, "attention.full_attention_interval");
    const MetaValue* nope_arr = key(g, "attention.nope_layers");
    o.kinds.assign((size_t) o.n_layers, dense::Mixer::Attention);
    o.layer_window.assign((size_t) o.n_layers, 0);
    o.layer_nope.assign((size_t) o.n_layers, false);
    for (int il = 0; il < o.n_layers; ++il) {
        const bool is_full = nope_arr && nope_arr->items.size() == (size_t) o.n_layers
                                 ? (nope_arr->items[(size_t) il].u != 0)
                                 : (interval > 0 ? ((il + 1) % interval == 0) : true);
        o.layer_nope[(size_t) il] = is_full;
        o.layer_window[(size_t) il] = is_full ? 0 : swa;
    }
    if (err.empty()) err = o.check();
    return o;
}

}  // namespace aether::models::museglimmer
