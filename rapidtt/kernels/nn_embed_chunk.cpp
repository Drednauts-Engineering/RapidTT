#include "nn_embed.hpp"

// The rows of a chunk from a table [tokens, hidden] in BF16: nn/embed.py. On NoC 0 a core reads those of 32 tokens after
// the other, nn_embed_tiles.cpp makes tiles of them, and on NoC 1 these go to GDDR. The tokens are a page, for the rows of NN_SHARES cards, one card behind
// the other. From token NN_END on, if it is not 0, the rows are in another table.
//
// If the table is divided over the cards, this one has NN_MINE of the NN_COLUMNS times 32 columns, and makes only these. The other table has them all.
void kernel_main() {
    constexpr uint32_t cb_rows = 0, cb_tokens = 1, cb_tiles = 16, width = 64, mine = NN_MINE*width;    // bytes of a row: in a tile, and here
    const uint32_t first = get_arg_val<uint32_t>(0), last = get_arg_val<uint32_t>(1);
    const auto common = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
    if constexpr (noc_index == 1) {
        for (uint32_t t = first*NN_MINE; t < last*NN_MINE; t += NN_PIECE) {
            cb_wait_front(cb_tiles, NN_PIECE);
            for (uint32_t i = 0; i < NN_PIECE; ++i) noc_async_write(get_read_ptr(cb_tiles)+2048*i, nn::page(common(3), 2048, t+i), 2048);
            noc_async_writes_flushed();
            cb_pop_front(cb_tiles, NN_PIECE);
        }
        noc_async_write_barrier();
        return;
    }
    const uint32_t card = *nn::words(common(1)), before = NN_MINE == NN_COLUMNS ? 0 : card*mine, start = NN_SHARES > 1 ? card*NN_TALL : 0;
    const uint32_t tokens = get_write_ptr(cb_tokens);
    for (uint32_t t = first; t < last; ++t) {
        noc_async_read(nn::page(common(2), 4*32*NN_TALL*NN_SHARES, 0, 128*(start+t)), tokens, 128);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(cb_rows, NN_MINE);
        for (uint32_t r = 0, to = get_write_ptr(cb_rows); r < 32; ++r, to += mine) {
            const uint32_t token = nn::words(tokens)[r];
            if (NN_END && token >= NN_END) noc_async_read(nn::page(common(4), width*NN_COLUMNS, token-NN_END, before), to, mine);
            else embed::fetch(common(0), token, 0, to, mine);
        }
        noc_async_read_barrier();
        cb_push_back(cb_rows, NN_MINE);
    }
}
