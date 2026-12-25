#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "internal/tt-1xx/cache.h"
#include "nn_experts_table.hpp"

// Three more processors for the sums of the counts, on the cores that write pairs and on the one that plans
void kernel_main() {
    using namespace table;
    cb_wait_front(cb_counts, 1);
    // The others wait for the unpacker here.
    const uint32_t counts = get_tile_address(cb_counts, 0), places = (get_tile_address(cb_places, 0)+63) & ~63u, next = get_tile_address(cb_next, 0);
    invalidate_l1_cache();
    const auto part = [&](uint32_t processor) {
        if constexpr (NN_PLANS) collect(counts, places, next, processor);
        else number(counts, places, next, spread::number(), processor);
    };
    UNPACK((part(2)));
    MATH((part(3)));
    PACK((part(4)));
}
