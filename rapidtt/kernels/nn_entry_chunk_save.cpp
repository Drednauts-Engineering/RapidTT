#include "nn_io.hpp"
#include "nn_entry_chunk.hpp"

// On NoC 1: the normed rows to GDDR, and once more those that the slot can need (nn_entry_keep.cpp): the last row of tiles of the chunk, and the one before
// it. One card has them, and the others write zeros in their place, so that the sum over the cards is what it has.
using namespace entry;

void kernel_main() {
    invalidate_l1_cache();
    const uint32_t first = get_arg_val<uint32_t>(0), last = get_arg_val<uint32_t>(1), self = nn::me(), nothing = get_write_ptr(cb_nothing);
    const uint32_t n = get_common_arg_val<uint32_t>(0), kept = get_common_arg_val<uint32_t>(1), card = *nn::words(get_common_arg_val<uint32_t>(3));
    const uint32_t end = (*nn::words(get_common_arg_val<uint32_t>(2))-1)/32;
    for (uint32_t k = 0; k < 512; ++k) nn::words(nothing)[k] = 0;
    nn::settle(nn::words(nothing)+511);
    for (uint32_t t = first; t < last; ++t)
        for (uint32_t b = 0; b < blocks; ++b) {
            cb_wait_front(cb_normed, block*streams);
            const uint32_t from = get_read_ptr(cb_normed);
            for (uint32_t i = 0; i < block; ++i) {
                const uint32_t c = (i+self)%block;
                for (uint32_t s = 0; s < streams; ++s)
                    noc_async_write(from+2048*(streams*c+s), nn::page(n, 2048, (s*tall+t)*parts+b*block+c), 2048);
            }
            for (uint32_t w = 0; w < 2; ++w) {
                const bool there = end+w > 0;                   // a chunk of one row of tiles has none before it
                const uint32_t row = there ? end+w-1 : 0;
                if (t != row%tall) continue;
                for (uint32_t i = 0; i < block*streams; ++i)
                    noc_async_write(there && row/tall == card ? from+2048*i : nothing, nn::page(kept, 2048, (i%streams*2+w)*parts+b*block+i/streams), 2048);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_normed, block*streams);
        }
    noc_async_write_barrier();
}
