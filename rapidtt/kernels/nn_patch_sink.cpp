// Takes what nn_patch_source.cpp sends, a block of the first core, then one of the second: the buffer is at the same address on all cores.
#include "nn_io.hpp"
#include "nn_patch_args.hpp"

void kernel_main() {
    using namespace patch;
    constexpr uint32_t cb = NN_CB, tiles = NN_BLOCK, depth = NN_DEPTH;
    const uint32_t group = group_of(nn::me()), total = record(group, BLOCKS)*common(PASSES);
    if (worker(nn::me()) >= common(ACTIVE)) return;                                     // no row for this core
    uint32_t asked = 0, taken = 0;                                                      // blocks
    while (taken < total) {
        if (asked < total && asked-taken < depth && cb_pages_reservable_at_back(cb, (asked-taken+1)*tiles)) {
            nn::raise(source(group, asked%sources), get_semaphore(NN_READY+asked%depth));                 // this place is free
            ++asked;
        }
        invalidate_l1_cache();
        if (*nn::words(get_semaphore(NN_THERE+taken%sources)) > taken/sources) {
            cb_push_back(cb, tiles);
            ++taken;
        }
    }
    noc_async_atomic_barrier();
}
