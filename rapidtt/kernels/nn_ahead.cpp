#include "nn_ring.hpp"

// Tells the memory of the room in NN_RINGS rings of this core that nobody has told it yet, takes units out of them and throws these away: from all rings at
// once, because the memory pushes for them in turn (nn/ahead.py). For each ring: the page about it (that of nn_dense_io.cpp), the units of room, and those to
// take.
void kernel_main() {
    nn::word *sent[NN_RINGS], *taken[NN_RINGS];
    uint32_t rest[NN_RINGS], left = 0;
    const auto config = [](uint32_t r) { return get_common_arg_val<uint32_t>(3*r); };
    for (uint32_t r = 0; r < NN_RINGS; ++r) {
        const auto page = nn::words(config(r));
        sent[r] = nn::words(config(r)+page[7]), taken[r] = nn::words(config(r)+page[8]);
        nn::ring::tell(config(r), get_common_arg_val<uint32_t>(3*r+1));
        rest[r] = get_common_arg_val<uint32_t>(3*r+2), left += rest[r] > 0;
    }
    while (left) {
        invalidate_l1_cache();
        for (uint32_t r = 0; r < NN_RINGS; ++r) {
            const uint32_t there = *sent[r]-*taken[r], n = there < rest[r] ? there : rest[r];
            if (!n) continue;
            *taken[r] = *taken[r]+n;
            nn::ring::tell(config(r), n);
            rest[r] -= n, left -= rest[r] == 0;
        }
    }
    noc_async_atomic_barrier();
}
