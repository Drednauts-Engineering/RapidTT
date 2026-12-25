#pragma once
#include "nn_lookup.hpp"

// The first program of a step of nn/lookup.py: what its kernels have in common.
namespace lookup {
constexpr bool queries = NN_QUERIES, facts = NN_FACTS;      // facts: K, V and the keys of the index. Rows have one or both.
constexpr uint32_t cb_line = 0;                             // the projections, on the cores of the line
constexpr uint32_t cb_raw = 1, cb_queries = 16;             // a block of queries before and after the norm
constexpr uint32_t cb_fresh = 2, cb_packed = 17;            // K and V of a quad in BF16 and in BFP8, a tile each
constexpr uint32_t cb_scale = 3, cb_turns = 4, cb_inverse = 5;
constexpr uint32_t cb_part = 6, cb_key = 18;                 // the index: projections of a quad, like K, and a page with its keys
constexpr uint32_t cb_key_scale = 7, cb_key_turns = 8;
constexpr uint32_t cb_iq_raw = 9, cb_iq = 19;               // a block of queries for the index before and after the norm
constexpr uint32_t cb_iq_scale = 10, cb_iq_turns = 11, cb_iq_inverse = 12;
constexpr uint32_t cb_x = 13, cb_sums = 20, cb_all_sums = 14;           // of a layer norm: see below
constexpr uint32_t cb_apart = 15;                           // like cb_line, if what the index gets is a line of its own: NN_APART tiles
constexpr uint32_t sem_raw = 0, sem_queries = 1, sem_fresh = 2, sem_part = 3, sem_iq_raw = 4, sem_iq = 5;

// Cores: first those of the queries, then those of the keys for the index, then those of the queries for it. K and V are at the other end.
constexpr uint32_t first_key = blocks*kv, first_iq = first_key+most;

// What the queries for the index are projected from can have a layer norm: (x-mean)/deviation*scale+bias. The matrix has the scale in it,
// and takes the mean off, so what is left to do is to divide by the deviation of the row, and to add the product of the bias. Every core
// that has a part of x makes the sum over its columns, and that of the squares. Row i of a block gets those of core c in the row 8(i%4) +
// c/16 of tile i/4: two numbers.
constexpr uint32_t x_tiles = NN_X_TILES, x_each = NN_X_EACH, x_cores = (x_tiles+x_each-1)/x_each, sum_tiles = (iq_rows+3)/4;

// For the key of a group, a slot keeps the projections of its last 64 positions, and the three numbers that each of them turns by.
constexpr uint32_t ring = 64, ring_page = 320;
constexpr bool whole(uint32_t last) { return (last+1)%every == 0; }     // whether a quad of the step that ends here has keys

// For a single row of a quad in a batch, the writers of K, V and the index key fetch their row on NoC 1. This frees the columns of
// the separate index line to send queries without first sending a row and a flag per user. A longer quad is cheaper to send by column.
inline bool pull(const Rows& rows, uint32_t r, uint32_t end) {
    return NN_APART && NN_NORM && most > 1 && rows.n > 1 && end == r+1;
}

// A tile of K or V has all 256 numbers of four positions: 64 times 16 of them with an exponent. Which one has the left or right half of
// tile t of a position? Four positions next to each other are a page in GDDR as they stand here. A page of one position is a face.
constexpr uint32_t place(uint32_t t, uint32_t right, uint32_t position) {
    return every == 4 ? half(32, 4*t+position, right, 1) : 16*position+2*t+right;
}
}  // namespace lookup
