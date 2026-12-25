#include "nn_rows.hpp"

// The row before each row of a step: nn/next.py. The ring in GDDR has the last NN_RING rows of every slot by position, a page for 32 columns.
using namespace rows;

namespace {
constexpr uint32_t ring = NN_RING;
inline uint64_t kept(uint32_t slot, uint32_t column, uint32_t position) {
    return nn::page(get_common_arg_val<uint32_t>(0), ring*whole, slot*NN_COLUMNS+column, position%ring*whole);
}
}

void kernel_main() {
    invalidate_l1_cache();
    const auto table = nn::words(get_common_arg_val<uint32_t>(1));
    const uint32_t room = get_write_ptr(1);
#if NN_CHUNK
    // The rows of the last tile go to the ring, and the one above it: the sequence goes on behind any of them. A chunk starts with a tile.
    const uint32_t count = table[0], slot = table[2], x = get_common_arg_val<uint32_t>(2), first = (count-1)&~31u, position = table[3]+first;
    const uint32_t line = room+2*tile, above = line+32*whole;
    for (uint32_t c = nn::me()*NN_EACH; c < (nn::me()+1)*NN_EACH && c < NN_COLUMNS; ++c) {
        if (first) noc_async_read(nn::page(x, tile, (first/32-1)*NN_COLUMNS+c), room, tile);
        noc_async_read(nn::page(x, tile, first/32*NN_COLUMNS+c), room+tile, tile);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (first) take(room, 32, 31, above);
        for (uint32_t r = 0; r < count-first; ++r) take(room+tile, 32, r, line+r*whole);
        nn::settle(above+whole-4);
        nn::settle(line+(count-first)*whole-4);
        if (first) noc_async_write(above, kept(slot, c, position-1), whole);
        noc_async_write(line, kept(slot, c, position), (count-first)*whole);
        noc_async_write_barrier();
    }
#else
    const auto position = table+NN_POSITION, slot = table+NN_SLOT, first = table+NN_FIRST;
    const auto is_there = [&](uint32_t r) { return position[r] != NONE && position[r]; };
    const uint32_t out = get_write_ptr(16);
    for (uint32_t e = 0, at = room; e < NN_EACH; ++e)
        for (uint32_t r = 0; r < NN_ROWS; ++r, at += whole)
            if (is_there(r) && (NN_ALONE || first[r] == r)) noc_async_read(kept(slot[r], nn::me()*NN_EACH+e, position[r]-1), at, whole);
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t e = 0, at = room; e < NN_EACH; ++e) {
        const uint32_t y = out+e*NN_HEIGHT*whole;
#if !NN_ALONE
        const uint32_t x = get_read_ptr(0)+e*NN_HEIGHT*whole;
#endif
        for (uint32_t r = 0; r < NN_HEIGHT; ++r) {
            if (r >= NN_ROWS || !is_there(r)) clear(y, NN_HEIGHT, r);
#if !NN_ALONE
            else if (first[r] != r) {                   // the row before is in x
                copy(y+left(r, NN_HEIGHT), x+left(r-1, NN_HEIGHT), half);
                copy(y+left(r, NN_HEIGHT)+face(NN_HEIGHT), x+left(r-1, NN_HEIGHT)+face(NN_HEIGHT), half);
            }
#endif
            else put(y, NN_HEIGHT, r, at+r*whole);
        }
#if !NN_ALONE
        for (uint32_t r = 0; r < NN_ROWS; ++r)
            if (position[r] != NONE) {
                take(x, NN_HEIGHT, r, at+r*whole);
                nn::settle(at+(r+1)*whole-4);
                noc_async_write(at+r*whole, kept(slot[r], nn::me()*NN_EACH+e, position[r]), whole);
            }
#endif
        at += NN_ROWS*whole;
    }
#endif
    noc_async_write_barrier();
}
