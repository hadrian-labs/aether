// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section.
#include "models/mistral5/pack.hpp"

#include "basalt/kernels/packed_expert.hpp"
#include "basalt/model/pack_json.hpp"

#include <cmath>
#include <cstring>
#include <sstream>

namespace basalt::models::mistral5 {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

constexpr int kTypeMxfp4 = 39;

}  // namespace

bool parse_pattern(const std::string& pattern, std::vector<Block>& blocks, int& n_moe, std::string& err) {
    blocks.clear();
    n_moe = 0;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        Block b;
        b.layer = (int) i;
        if (c == 'M' || c == '*') {
            b.kind = c == 'M' ? Kind::Gdp : Kind::Sdsa;
            if (i + 1 < pattern.size() && pattern[i + 1] == 'E') {
                b.moe = n_moe++;
                ++i;
            }
        } else if (c == '-') {
            b.kind = Kind::Mlp;
        } else {
            err = std::string("layer pattern: sublayer ") + std::to_string(i) + " is '" + c + "' (M, *, - or E after a mixer)";
            return false;
        }
        blocks.push_back(b);
    }
    return true;
}

bool read_packed_dense(const Json& t, TensorRef& r, std::string& err) {
    namespace pd = kernels::packed_dense;
    const auto bad = [&](const std::string& what) {
        err = "tensor " + r.name + ": " + what;
        return false;
    };
    const Json* list = t.get("packed");
    if (!list || list->items.empty() || list->items.size() > 2 || r.shape.size() != 2) return bad("no list of one or two packed parts");
    uint64_t rows = 0, bytes = 0;
    for (const Json& j : list->items) {
        const auto number = [&](const char* k) { return j.get(k) ? j.get(k)->num() : 0.0; };
        for (const char* k : {"rows", "runs", "bits", "mid", "unit"})
            if (!j.get(k) || !j.get(k)->is_number()) return bad(std::string("a packed part without its ") + k);
        pd::Matrix m;
        const double nr = number("rows"), nn = number("runs"), nb = number("bits");
        if (!(nr >= 1 && nr <= (double) r.shape[1]) || !(nn >= 1 && nn <= pd::kMaxRuns) || (nb != 4 && nb != 5)) return bad("a packed part of a size this engine does not run");
        m.rows = (int) nr, m.runs = (int) nn, m.bits = (int) nb;
        m.mid = (float) number("mid"), m.unit = (float) number("unit");
        const Json* lv = j.get("levels");
        const size_t n = (size_t) 2 << m.bits;
        if (!lv || !lv->is_string() || lv->s.size() != 2 * n) return bad("a packed part without its " + std::to_string(n) + " levels");
        for (size_t i = 0; i < n; ++i) {
            int v = 0;
            for (const char c : {lv->s[2 * i], lv->s[2 * i + 1]}) {
                const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : 256;
                v = 16 * v + d;
            }
            if (v > 127) return bad("a packed level that is no whole number up to 127");
            m.level[i] = (uint8_t) v;
        }
        if (!(m.unit > 0.f) || !std::isfinite(m.unit) || !(m.mid >= 0.f && m.mid <= 127.f)) return bad("a packed part whose mid or unit makes no sense");
        if ((uint64_t) m.runs * pd::kRun != r.shape[0]) return bad("a packed part of another width");
        rows += (uint64_t) m.rows, bytes += pd::bytes(m.rows, m.runs, m.bits);
        r.packed.push_back(m);
    }
    if (r.name == "output") return bad("the head cannot be packed: its rows are gathered and screened one by one");
    if (r.shape[1] % 16) return bad("a packed matrix whose rows are no multiple of 16");
    if (rows != r.shape[1] || bytes != r.bytes) return bad("packed parts that do not make up the matrix");
    if (r.packed.size() == 2 && (r.packed[0].bits != 4 || r.packed[1].bits != 5)) return bad("two packed parts are 4 bits above 5");
    return true;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("mistral5." + s);
        if (!j && missing.empty()) missing = "mistral5." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    auto opt = [&](const std::string& s, double d) { return num_or(kv->get("mistral5." + s), d); };
    Geometry& g = p.geo;
    if (const Json* j = k("layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length");
    g.top_k = (int) num("attention.indexer.top_k");
    g.idx_eps = (float) num("attention.indexer.layer_norm_epsilon");
    g.gdp.heads = (int) num("gdp.head_count");
    g.gdp.n = (int) num("gdp.householder_count");
    g.gdp.conv = (int) num("gdp.conv_kernel");
    const int gk = (int) num("gdp.key_length"), gv = (int) num("gdp.value_length");
    const int streams = (int) num("residual.stream_count");
    g.max_forget = (float) num("residual.max_forget");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("expert_latent_length");
    g.routed_scale = (float) num("expert_weights_scale");
    g.clamp = (float) num("activation_clamp");
    g.mtp_layers = (int) opt("nextn_predict_layers", 0);
    g.mtp_depth = (int) opt("nextn_depth", 0);
    if (kv->get("mistral5.vision.block_count")) {
        g.vision = true;
        g.v_layers = (int) num("vision.block_count");
        g.v_width = (int) num("vision.embedding_length");
        g.v_ff = (int) num("vision.feed_forward_length");
        g.v_heads = (int) num("vision.head_count");
        g.v_patch = (int) num("vision.patch_size");
        g.v_image = (int) num("vision.image_size");
        g.v_merge = (int) num("vision.spatial_merge_size");
        g.v_theta = (float) num("vision.rope.freq_base");
        g.img_token = (int) num("vision.image_token_id");
        g.img_break = (int) num("vision.image_break_token_id");
        g.img_end = (int) num("vision.image_end_token_id");
    }
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int n_moe = 0;
    if (!parse_pattern(g.pattern, g.blocks, n_moe, err)) return false;
    g.n_moe = n_moe;
    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff % 256 || streams != kStreams || gk != kGdpK || gv != kGdpV ||
        g.gdp.n < 1 || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = path + ": a Mistral 5 geometry this engine does not run";
        return false;
    }
    if (g.vision && (g.v_width % 256 || g.v_heads <= 0 || g.v_width / g.v_heads != 128 || g.v_merge != 2)) {
        err = path + ": a vision tower this engine does not run";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        const core::ModelFile::Section* sec = p.file.find("gguf");
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        if (r.type == kTypePackedDense && !read_packed_dense(t, r, err)) {
            err = path + ": " + err;
            return false;
        }
        p.tensors.emplace(name, std::move(r));
    }

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    const int n_layers = g.n_moe + (g.mtp_layers > 0 ? 1 : 0);
    p.experts.assign((size_t) n_layers, ExpertLayer{});
    std::vector<bool> seen((size_t) n_layers, false);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= n_layers || seen[(size_t) l] || gu != kTypeMxfp4 ||
            dt != kTypeMxfp4) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        p.experts[(size_t) l] = {(int) gu, (int) dt, off, by};
        seen[(size_t) l] = true;
    }
    for (int l = 0; l < n_layers; ++l)
        if (!seen[(size_t) l]) {
            err = "experts.layout lists no experts for layer " + std::to_string(l);
            return false;
        }
    if (p.file.find("experts.packed")) {   // u32 [layer][expert]: the bytes of each packed expert
        std::vector<uint8_t> raw;
        if (!p.file.read("experts.packed", raw, err)) return false;
        const size_t n = (size_t) n_layers * g.n_expert;
        if (raw.size() != n * 4) {
            err = "experts.packed: " + std::to_string(raw.size()) + " bytes, not " + std::to_string(n * 4);
            return false;
        }
        for (int l = 0; l < n_layers; ++l) {
            ExpertLayer& el = p.experts[(size_t) l];
            for (int e = 0; e < g.n_expert; ++e) {
                uint32_t b = 0;
                std::memcpy(&b, raw.data() + ((size_t) l * g.n_expert + e) * 4, 4);
                if (b < kernels::packed::expert_bytes(0) || b > kernels::packed::expert_bytes(kernels::packed::kUnits) ||
                    (b - kernels::packed::expert_bytes(0)) % (kernels::packed::kUnitLong - kernels::packed::kUnitShort)) {
                    err = "experts.packed: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " cannot have " + std::to_string(b) + " bytes";
                    return false;
                }
                el.packed_bytes.push_back(b);
            }
            if (el.offset + el.ram_bytes(g.n_expert) > p.experts_range.size()) {
                err = "experts.packed: layer " + std::to_string(l) + " ends past the experts section";
                return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::models::mistral5
