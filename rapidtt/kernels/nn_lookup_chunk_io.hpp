#pragma once
#include "nn_io.hpp"
#include "nn_lookup_chunk.hpp"
#include "nn_lookup_turns.hpp"

// What the data movement kernels for a whole chunk read from GDDR. The arguments 2, 3 and 5 that all cores get are for all of them the
// addresses of the table of the pages, the scales and the turns. The last two are those of the projections and of the numbers that the rows
// turn by. A tensor has the rows of this card, but for the numbers: these are there for all rows of the chunk.
namespace lookup {
constexpr uint32_t bf16 = 2048;                             // bytes of a tile

// Tiles c.. of 32 rows of the chunk, `block`, from a tensor with so many columns of tiles. Returns where they are.
inline uint32_t take(uint32_t cb, uint32_t tensor, uint32_t width, uint32_t block, uint32_t c, uint32_t n) {
    cb_reserve_back(cb, n);
    const uint32_t size = get_tile_size(cb), to = get_write_ptr(cb);
    for (uint32_t t = 0; t < n; ++t) noc_async_read(nn::page(tensor, size, block*width+c+t), to+t*size, size);
    noc_async_read_barrier();
    cb_push_back(cb, n);
    return to;
}
inline uint32_t take_projections(uint32_t cb, uint32_t block, uint32_t c, uint32_t n) {
    return take(cb, get_common_arg_val<uint32_t>(NN_COMMONS-2), NN_WIDTH, block, c, n);
}

// Tiles of scales (nn/lookup.py): 0 for the keys of the index, 1 for queries, 2 for K, 3 for the queries for the index, or 1 to 4 for what
// these get behind their layer norm. There is a copy in every bank.
inline void take_scales(uint32_t cb, uint32_t which, uint32_t n = 1) {
    const uint32_t size = get_tile_size(cb), to = get_write_ptr(cb), scales = get_common_arg_val<uint32_t>(3);
    for (uint32_t t = 0; t < n; ++t) noc_async_read(nn::page(scales, size, (which+t)*nn::banks+nn::me()%nn::banks), to+t*size, size);
    noc_async_read_barrier();
    cb_push_back(cb, n);
}

// The numbers that row r of a block turns by. room: where take_numbers() has put them, if there can be images
inline Turn turn_of(const Chunk& chunk, uint32_t block, uint32_t r, uint32_t room) {
    return NN_TURNS ? turn_in(room, r) : turn_of(chunk.start+32*block+r);
}
inline void take_numbers(const Chunk& chunk, uint32_t block, uint32_t room) {
    if (NN_TURNS) take_numbers(get_common_arg_val<uint32_t>(NN_COMMONS-1), chunk.before+block, room);
}

// cos and sin of a block, a tile each. scratch: a buffer with room for them as they come, and for the numbers of the rows
inline void take_turns(uint32_t cb, uint32_t scratch, const Chunk& chunk, uint32_t block) {
    cb_reserve_back(cb, 2);
    const uint32_t room = get_write_ptr(scratch), numbers = room+32*angle, to = get_write_ptr(cb);
    take_numbers(chunk, block, numbers);
    place_turns(get_common_arg_val<uint32_t>(5), 32, room, [&](uint32_t r) { return turn_of(chunk, block, r, numbers); },
                [&](uint32_t r, uint32_t h) { return to+h/2*bf16+half(32, r, h%2, 32); });
    cb_push_back(cb, 2);
}
}  // namespace lookup
