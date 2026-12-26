// src/models/mistral5/packed_tensor_test.cpp - a pack's entry for a packed dense matrix (read_packed_dense): what a good one
// gives, and that every broken one is refused with its reason.
#include "models/mistral5/pack.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::mistral5;
namespace pd = basalt::kernels::packed_dense;

namespace {

std::string levels(int n, int step = 1) {
    std::string s;
    char b[3];
    for (int i = 0; i < n; ++i) std::snprintf(b, sizeof b, "%02x", i * step), s += b;
    return s;
}
std::string part(int rows, int runs, int bits, const std::string& lv, const char* mid = "61.5", const char* unit = "0.001") {
    return "{\"rows\":" + std::to_string(rows) + ",\"runs\":" + std::to_string(runs) + ",\"bits\":" + std::to_string(bits) + ",\"mid\":" + mid +
           ",\"unit\":" + unit + ",\"levels\":\"" + lv + "\"}";
}

int g_fail = 0;
bool take(const std::string& parts, uint64_t rows, uint64_t K, uint64_t bytes, TensorRef& r, std::string& err, const char* name = "blk.0.weight") {
    basalt::core::Json j;
    const std::string text = "{\"packed\":[" + parts + "]}";
    if (!basalt::core::parse_json(text.data(), text.size(), j, err)) return std::fprintf(stderr, "FAIL json: %s\n", err.c_str()), ++g_fail, false;
    r = {};
    r.name = name, r.type = kTypePackedDense, r.shape = {K, rows}, r.bytes = bytes;
    return read_packed_dense(j, r, err);
}
void refused(const char* what, const std::string& parts, uint64_t rows, uint64_t K, uint64_t bytes) {
    TensorRef r;
    std::string err;
    if (take(parts, rows, K, bytes, r, err) || err.rfind("tensor blk.0.weight: ", 0) != 0) std::fprintf(stderr, "FAIL %s was taken (%s)\n", what, err.c_str()), ++g_fail;
}

}  // namespace

int main() {
    const std::string l4 = levels(32, 4), l5 = levels(64);
    const uint64_t in = pd::bytes(16384, 12, 4), gate = pd::bytes(2048, 12, 5);
    TensorRef r;
    std::string err;
    if (!take(part(16384, 12, 4, l4) + "," + part(2048, 12, 5, l5), 18432, 3072, in + gate, r, err) || r.packed.size() != 2 || r.packed[0].rows != 16384 ||
        r.packed[1].bits != 5 || r.packed[0].level[31] != 124 || r.packed[1].level[63] != 63 || r.packed[0].mid != 61.5f ||
        r.packed[0].unit != 0.001f || in != 26738688 || gate != 4128768)
        std::fprintf(stderr, "FAIL two parts: %s\n", err.c_str()), ++g_fail;
    if (!take(part(3072, 48, 5, l5), 3072, 12288, pd::bytes(3072, 48, 5), r, err)) std::fprintf(stderr, "FAIL one part: %s\n", err.c_str()), ++g_fail;
    refused("no part", "", 3072, 3072, 0);
    refused("another size", part(3072, 12, 5, l5), 3072, 3072, pd::bytes(3072, 12, 5) - 4);
    refused("too few rows", part(3056, 12, 5, l5), 3072, 3072, pd::bytes(3056, 12, 5));
    refused("another width", part(3072, 12, 5, l5), 3072, 4096, pd::bytes(3072, 12, 5));
    refused("3 bits", part(3072, 12, 3, levels(16)), 3072, 3072, pd::bytes(3072, 12, 3));
    refused("5 bits above 4", part(2048, 12, 5, l5) + "," + part(16384, 12, 4, l4), 18432, 3072, in + gate);
    refused("32 levels at 5 bits", part(3072, 12, 5, l4), 3072, 3072, pd::bytes(3072, 12, 5));
    refused("a level of 252", part(3072, 12, 4, levels(32, 8)), 3072, 3072, pd::bytes(3072, 12, 4));
    refused("a level that is no number", part(3072, 12, 4, "zz" + l4.substr(2)), 3072, 3072, pd::bytes(3072, 12, 4));
    refused("no unit", part(3072, 12, 5, l5, "63.0", "0"), 3072, 3072, pd::bytes(3072, 12, 5));
    refused("49 runs", part(3072, 49, 5, l5), 3072, 12544, pd::bytes(3072, 49, 5));
    refused("rows below 0", part(-5, 12, 5, l5), 3072, 3072, 0);
    std::string lacks = part(3072, 12, 5, l5);
    lacks.replace(lacks.find("\"mid\""), 5, "\"mud\"");
    refused("no mid", lacks, 3072, 3072, pd::bytes(3072, 12, 5));
    refused("a mid that is text", part(3072, 12, 5, l5, "\"63\""), 3072, 3072, pd::bytes(3072, 12, 5));
    refused("rows no multiple of 16", part(3070, 12, 5, l5), 3070, 3072, pd::bytes(3070, 12, 5));
    if (take(part(3072, 12, 5, l5), 3072, 3072, pd::bytes(3072, 12, 5), r, err, "output")) std::fprintf(stderr, "FAIL a packed head was taken\n"), ++g_fail;
    std::printf("mistral5_packed_tensor_test: %s\n", g_fail ? "FAILED" : "all ok");
    return g_fail != 0;
}
