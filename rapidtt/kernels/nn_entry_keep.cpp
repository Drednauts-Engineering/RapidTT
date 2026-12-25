#include "nn_rows.hpp"

// What the ring of a slot (nn_entry_io.cpp) gets of a chunk, for the sequence can go on at the beginning of the last tile, or behind any of its rows: the
// row before this tile, and those in it. A core has 32 columns of the four streams, two tiles of each (nn_entry_chunk_save.cpp).
void kernel_main() {
    invalidate_l1_cache();
    constexpr uint32_t streams = 4, ring = 64, bytes = streams*rows::whole;
    const auto table = nn::words(get_common_arg_val<uint32_t>(0));
    const uint32_t before = (table[0]-1)/32*32, count = table[0]-before, slot = table[2], start = table[3]+before, c = nn::me();
    const uint32_t tiles = get_write_ptr(0), out = tiles+2*streams*rows::tile;
    for (uint32_t i = 0; i < 2*streams; ++i) noc_async_read(nn::page(get_common_arg_val<uint32_t>(2), rows::tile, i*NN_PARTS+c), tiles+rows::tile*i, rows::tile);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t r = before ? 0 : 1; r <= count; ++r) {        // 0: the row before the tile
        for (uint32_t s = 0; s < streams; ++s) rows::take(tiles+rows::tile*(2*s+(r > 0)), 32, r ? r-1 : 31, out+r*bytes+s*rows::whole);
        nn::settle(out+(r+1)*bytes-4);
    }
    const auto to = [&](uint32_t position) { return nn::page(get_common_arg_val<uint32_t>(1), ring*bytes, slot*NN_PARTS+c, position%ring*bytes); };
    if (before) noc_async_write(out, to(start-1), bytes);
    noc_async_write(out+bytes, to(start), count*bytes);
    noc_async_write_barrier();
}
