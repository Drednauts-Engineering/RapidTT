#pragma once
// The gated streams of a chunk (nn/gated_chunk.py): what its three kernels have to know.
//
// The cores are a grid. A line of it has some of the rows of tiles of the chunk, and in these every column has some of the 32 columns
// of all four streams, its `places`, and the weights for them:
//
//     h[s] <- h[s]+take[s] y                              and the sums of the squares of its rows
//     n[s] = h[s]/rms[s]                                  and its part of the products with down and inject
//     x = sum over s of scale[s] n[s] 2 sigmoid(z up)     z = silu(n down)
//
// To write the streams takes GDDR longer than all else. So the first of two parts can read h+take y without anybody writing it, and behind the second
// one the streams take both y at once.
//
// A sum over all columns is made by one core for its line: core 0 adds up the squares, core 1+q the q-th column of tiles of n down, and the one behind
// them n inject. It fetches the parts from the others, and they fetch the result. The rows go through the three steps one behind the other: a core
// does the first step for row t, the second for row t-1, and the third for row t-2. In between it adds up what the others have made before
// that. So nobody waits for what is under way, and most buffers need room for two rows: before a core gives its part of row t, it is
// done with what it got for row t-2. The streams have more room, `early` rows on the way in and `late` rows on the way out: GDDR needs as much time for
// a row as the cores do, and neither should wait for the other each time.
//
// The rows are divided over the lines. To give them out in turn, by the value that an atomic brings back, was 5 % faster with 2,048 rows and more, but on
// Blackhole that value is wrong now and then (docs/engine.md, 5): a row was left out, once in some hundred programs.
#include <cstdint>

namespace gated {
constexpr uint32_t streams = 4, parts = NN_PARTS, rank = NN_RANK, tall = NN_TALL;       // tiles: of a stream, of z, rows of the chunk
constexpr uint32_t wide = NN_WIDE, high = NN_HIGH;                                      // the grid
constexpr bool adds = NN_UPDATE == 1, begins = NN_UPDATE == 2, reads = NN_READ, takes = NN_TAKES;       // takes: there is an inject
constexpr uint32_t ys = NN_YS;                                                          // how many y there are
constexpr bool stores = NN_STORES;                                                      // the streams are written
constexpr uint32_t sums = rank+takes;                                                   // over all columns, behind that of the squares

constexpr uint32_t first_place(uint32_t column) { return column*parts/wide; }
constexpr uint32_t first_row(uint32_t line) { return line*tall/high; }

// The places c of a core follow each other, and so do the streams s of a place: tile 4c+s.
constexpr uint32_t cb_h = 0, cb_y = 1, cb_take = 2;                 // from GDDR, of a row. Of two y one behind the other, and so what is taken of them
constexpr uint32_t cb_down = 3, cb_inject = 4, cb_up = 5, cb_scale = 6;                 // down [c][s][q], up [c][q][s], row s of scale tile c
constexpr uint32_t cb_shares = 7, cb_factors = 8, cb_z = 9;         // from other cores: parts of a sum; 1/rms; z
constexpr uint32_t cb_saved = 10;                                   // says that the streams of a row are in GDDR again
constexpr uint32_t cb_halves = 13;                                  // the first two streams of x and the others
constexpr uint32_t cb_new = 16, cb_normed = 17;                     // h and n in BF16
constexpr uint32_t cb_squares = 18, cb_parts = 19, cb_inverse = 20, cb_mixed = 21;      // for other cores
constexpr uint32_t cb_x = 22, cb_taken = 23, cb_fresh = 24;         // for GDDR. fresh: the streams of a row are in `new`

// A number for every row and stream s, in `take` and `factors`, stands in column 4s of a tile, for 32 bits have 4 bytes, and an address counts 16. So a
// tile that begins at page s has it in its first column. From there the FPU can multiply whole rows with it.
constexpr uint32_t pages = 256;                                     // of such a tile

// The kernels note when they have what of the first seven rows (nn_mark.hpp).
inline void note(uint32_t first, uint32_t t) {
    if (t < 7) nn::mark(first+t);
}

// Flags count. The last three kinds have one byte for each core that raises them, in 3 words: so that of row t is there when its byte is more than t.
constexpr uint32_t sem_weights = 0, sem_squares = 1, sem_parts = 4, sem_sums = 7;
constexpr uint32_t early = NN_EARLY, late = NN_LATE;
}  // namespace gated
