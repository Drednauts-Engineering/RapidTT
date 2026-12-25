#pragma once
#include "v41_graph.hpp"

namespace fly {
constexpr uint32_t block = RAPIDTT_TILED_FLY, chunks = RAPIDTT_TILED_CHUNKS;
constexpr uint32_t ring = RAPIDTT_FLY_RING, top = 512, local = 128;
constexpr uint32_t record = 64 + top*4;
static_assert(block == 6 && chunks == (top+local+block+31)/32 && ring > 32);

// The public length is target-only. Both products and softmax additionally
// see every private key, even for the first proposal query.
struct View {
    uint32_t n;
    explicit View(const volatile uint32_t* meta) : n(meta[0]+block) {}
    uint32_t tiles() const { return (n+31)/32; }
};
} // namespace fly
