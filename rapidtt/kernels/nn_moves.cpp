#include "nn_io.hpp"

// Copies a part of every page between interleaved buffers in GDDR, whatever they mean. The table has 16 words for each move: where the parts
// come from and where they go to (addresses in the first pages of the two buffers), their bytes, the number of the first page there and
// here, how many pages, and the bytes of a page there and here. Core i takes the pages i, i+NN_COUNT, ... of every move. NoC 0 does both
// directions (docs/engine.md, 5).
void kernel_main() {
    const uint32_t table = get_common_arg_val<uint32_t>(0), moves = get_common_arg_val<uint32_t>(1);
    const uint32_t room = get_write_ptr(0), data = room+64;
    auto* move = nn::words(room);
    for (uint32_t m = 0; m < moves; ++m) {
        noc_async_read(nn::page(table, 64, m), room, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t from = move[0], to = move[1], size = move[2], there = move[3], here = move[4], pages = move[5], wide = move[6], broad = move[7];
        const uint32_t together = NN_ROOM/size;
        for (uint32_t i = nn::me(); i < pages; i += together*NN_COUNT) {
            const auto each = [&](auto&& f) {
                for (uint32_t k = 0, p = i; k < together && p < pages; ++k, p += NN_COUNT) f(p, data+k*size);
            };
            each([&](uint32_t p, uint32_t l1) { noc_async_read(nn::page(from, wide, there+p), l1, size); });
            noc_async_read_barrier();
            each([&](uint32_t p, uint32_t l1) { noc_async_write(l1, nn::page(to, broad, here+p), size); });
            noc_async_write_barrier();
        }
    }
}
