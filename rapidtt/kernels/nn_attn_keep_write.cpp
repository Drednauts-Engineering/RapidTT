#include "nn_attn_keep.hpp"
#include "nn_io.hpp"

// On NoC 1: keys and values into the cache. Common arguments: the table of the rows, that of the pages, the cache of the keys and that of the values.
//
// The cache is [pages, KV heads, 32*NN_HEIGHT, 128] in BFP8, and a chunk begins at a multiple of 32. So whole tiles go there. The rows behind the end
// of the chunk are not written: in a ring they would take the place of older ones. So in the last tiles the new rows are put among the old ones. In
// BFP8 each half of a row is 16 numbers of a byte and the byte of their exponent, which no other row shares; the 64 exponents stand in front.
//
// The rows that the slot has already are not written either: others may read the page where they are.
//
// NN_REACH: pages of a slot in the table of the pages. 0: slot s has page s, a ring.
using namespace keep;

namespace {
// Four tiles with `have` new rows, 1..31. The rows below them become those of the cache, from tile `place` of it on.
void fill_up(uint32_t tiles, uint32_t cache, uint32_t place, uint32_t have) {
    const uint32_t old = get_write_ptr(cb_old);
    for (uint32_t t = 0; t < 4; ++t) noc_async_read(nn::page(cache, bfp8, place+t), old+t*bfp8, bfp8);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t t = 0; t < 4; ++t) {
        const uint32_t from = old+t*bfp8, to = tiles+t*bfp8;
        for (uint32_t r = have; r < 32; ++r) {
            for (uint32_t right = 0; right < 2; ++right) {
                const uint32_t half = 16*(r/16*2+right)+r%16;
                reinterpret_cast<volatile tt_l1_ptr uint8_t*>(to)[half] = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(from)[half];
                for (uint32_t i = 0; i < 4; ++i) nn::words(to+64+16*half)[i] = nn::words(from+64+16*half)[i];
            }
        }
        nn::settle(to+bfp8-4);
    }
}
}  // namespace

void kernel_main() {
    const auto table = nn::words(get_common_arg_val<uint32_t>(0)), pages = nn::words(get_common_arg_val<uint32_t>(1));
    invalidate_l1_cache();
    const uint32_t rows = table[0], slot = table[2], start = table[3], again = table[4];
    const Share mine(nn::me(), rows);
    for (uint32_t n = mine.first; n < mine.end; ++n) {
        const Piece p(n);
        const uint32_t row = start/32+p.row, page = NN_REACH ? pages[slot*NN_REACH+row/NN_HEIGHT] : slot, have = rows-32*p.row;
        const uint32_t to = get_common_arg_val<uint32_t>(2+p.value), place = 4*((page*kv+p.head)*NN_HEIGHT+row%NN_HEIGHT);
        cb_wait_front(cb_kept, 4);
        const uint32_t from = get_read_ptr(cb_kept);
        if (have < 32) fill_up(from, to, place, have);
        if (32*p.row >= again)
            for (uint32_t t = 0; t < 4; ++t) noc_async_write(from+t*bfp8, nn::page(to, bfp8, place+t), bfp8);
        noc_async_writes_flushed();
        cb_pop_front(cb_kept, 4);
    }
    noc_async_write_barrier();
}
