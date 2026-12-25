#pragma once
#include "v41_graph.hpp"

// Each route op reserves an extra line so its NoC transfers do not depend
// on the allocator's alignment for circular buffer zero.
inline uint32_t* route_buf() {
    const uintptr_t base = reinterpret_cast<uintptr_t>(graph_buf());
    return reinterpret_cast<uint32_t*>((base + 63) & ~uintptr_t(63));
}
