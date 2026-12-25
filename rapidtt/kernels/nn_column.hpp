#pragma once
// A core that computes one column of tiles of a product by itself. It takes x from its line or nn_column_cast, and its column of the matrix
// from GDDR. The tiles of a column stand one behind the other, `page` of them in a bank, and an odd number of pages lets the columns begin in
// different banks (nn/moe.py: by_columns). Both movers bring part of every page, each on its own NoC, and hand it over in a buffer of its own.
// These two buffers have the same memory.
//
// With NN_BROUGHT the memory has brought the column already (nn/early.py: Early.expect), and counts its pages in a word of this core.
//
// Such cores are not beside each other, for a wire of the NoC brings a row of the grid less than its cores can take: of every NN_PERIOD cores
// NN_SHARE are taken, from NN_FIRST on.
#include <cstdint>

namespace nn::column {
constexpr uint32_t page = 8;                            // tiles
constexpr uint32_t place(uint32_t i) { return NN_FIRST+i/NN_SHARE*NN_PERIOD+i%NN_SHARE; }               // the i-th of the cores
constexpr uint32_t number(uint32_t core) { return (core-NN_FIRST)/NN_PERIOD*NN_SHARE+(core-NN_FIRST)%NN_PERIOD; }
}  // namespace nn::column

#ifndef COMPILE_FOR_TRISC
#include "nn_io.hpp"
#include "nn_room.hpp"

namespace nn::column {
constexpr uint32_t piece = (NN_INPUTS/page+3)/4*page;    // of x, handed over whole pages at a time
constexpr uint32_t asked = 15;                          // the transaction of what is asked for before the matrix: x and one tile
static_assert(nn::counted(NN_INPUTS+1));

// Ask for x: so many tiles of so many bytes, `each` of them on a core of the line. This is the i-th of n cores that do it. Each begins with
// another tile, for otherwise all of them would stand at the same door at a time.
inline void ask(uint32_t x, uint32_t to, uint32_t tiles, uint32_t bytes, uint32_t each, uint32_t i, uint32_t n) {
#if !NN_CAST
    noc_async_read_set_trid(asked);
    for (uint32_t k = 0; k < tiles; ++k) {
        const uint32_t t = (k+i*tiles/n)%tiles;
        noc_async_read_one_packet(nn::at(t/each, x+t%each*bytes), to+t*bytes, bytes);
    }
#endif
    nn::mark(1);
}

// The two senders have one flag each. Wait for a piece only when the weights that go with it are due.
inline void give_x(uint32_t cb, uint32_t p) {
#if NN_CAST
    if (p*page%piece) return;
    const uint32_t i = p*page/piece, left = NN_INPUTS-p*page;
    nn::until(nn::words(get_semaphore(1+i%2)), 1+i/2);
    cb_push_back(cb, left < piece ? left : piece);
#else
    if (!p) cb_push_back(cb, NN_INPUTS);
#endif
}

#if NN_BROUGHT
// matrix: the word with the number of pages that have come
template <uint32_t cb, uint32_t tiles, uint32_t bytes, typename There>
inline void read(uint32_t matrix, uint32_t, There there) {
    cb_reserve_back(cb, tiles);
    noc_async_read_set_trid(0);
    noc_async_read_barrier_with_trid(asked);
    nn::until(nn::words(matrix), tiles/page);
    for (uint32_t p = 0; p < tiles/page; ++p) {
        there(p);
        if (!p) nn::mark(2);
        cb_push_back(cb, page);
    }
    nn::mark(3);
}
// One of the movers, when the product is there: both have seen the word, and the next pages come only when somebody asks for them.
inline void forget(uint32_t matrix) {
    *nn::words(matrix) = 0;
    nn::settle(matrix);
}
#else
inline void forget(uint32_t) {}
// Column i of the matrix. bytes: of a page. there(p): give the input that goes with page p.
template <uint32_t cb, uint32_t tiles, uint32_t bytes, typename There>
inline void read(uint32_t matrix, uint32_t i, There there) {
    // With both products, leave room on the NoC for x. Six pages of 16 columns still cover a round trip to GDDR.
    constexpr uint32_t pages = tiles/page, stride = pages | 1;
#if NN_CAST && defined(NN_BEFORE) && NN_BEFORE == 48 && NN_INPUTS == 176 && NN_TALL == 8 && NN_PAGE == 8704
    // Flash: the last pages of the router on NoC 1 hold up both products. Give six tiles to NoC 0, two to NoC 1.
    constexpr uint32_t split = 6*bytes/page;
#else
    constexpr uint32_t split = bytes/2;
#endif
    const uint32_t offset = noc_index*split, part = noc_index ? bytes-split : split;
#if NN_CAST
    constexpr uint32_t depth = 6;
#else
    constexpr uint32_t depth = 14;
#endif
    cb_reserve_back(cb, tiles);
    const uint32_t to = get_write_ptr(cb)+offset;
    auto hand_over = [&](uint32_t p) {
        if (!p) noc_async_read_barrier_with_trid(asked);
        there(p);
        if (!p) nn::mark(2);
        noc_async_read_barrier_with_trid(1+p%depth);
        cb_push_back(cb, page);
    };
    for (uint32_t p = 0; p < pages; ++p) {
        if (p >= depth) hand_over(p-depth);
        noc_async_read_set_trid(1+p%depth);
        noc_async_read_one_packet(nn::page(matrix, bytes, i*stride+p, offset), to+p*bytes, part);
    }
    for (uint32_t p = pages > depth ? pages-depth : 0; p < pages; ++p) hand_over(p);
    noc_async_read_set_trid(0);
    nn::mark(3);
}
#endif
}  // namespace nn::column
#endif
