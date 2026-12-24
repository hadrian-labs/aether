// src/models/museglimmer/adapter.hpp - the museglimmer (Muse-Glimmer-1.5 dense hybrid attention) adapter.
#pragma once

#include "aether/model/adapter.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace aether::models::museglimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

/// The museglimmer pre-tokenizer (o200k split): `ends` gets where each piece of the text ends.
void pretok_glimmer(const char* text, size_t size, std::vector<size_t>& ends);

/// The checkpoint's tokenizer.json sets ignore_merges: a piece that is a vocabulary entry is that one token.
inline constexpr bool kIgnoreMerges = true;

}  // namespace aether::models::museglimmer
