#pragma once
// What n-gram rows add to the streams of a chunk (nn/ngrams.py). nn_ngrams.hpp has the formulas. Of n cards each has 1/n of the rows, one behind the
// other. The cores of a card are a grid: each line of it has some of the rows of tiles, and in these every column has some of the 32 columns of all
// streams, its places.
//
// Two programs. The first one makes the gates and the normed values. The first core of a line adds up what the cores of the line have of the products of a
// row, and all of them fetch the gates from there. The second one computes the convolution, which sees nine rows back, and adds everything to the
// streams. In between stand in GDDR:
//   gates    a tile for each row of tiles, as nn_ngrams_math.hpp has the factors
//   normed   the normed values, tiles as those of the streams
//   seams    what else the convolution needs of rows before it, and what comes behind the chunk: [4 streams, n+2 rows of tiles]. Row k < n is the row of
//            tiles before the first one of card k. The last two are the last one that is used at all, and before it the one before that. Of all but the
//            last one only the rows 23..31 count. A card writes those that it has, and zeros for the others: so the sum over the cards has all of them.
//
// A sequence can go on at the beginning of the last row of tiles, or behind any row of it. So the slot gets these rows and the nine before them.
#include "nn_ngrams.hpp"

namespace ngrams_chunk {
using ngrams::streams, ngrams::taps, ngrams::parts, ngrams::before, ngrams::row_bytes, ngrams::head;
constexpr uint32_t tall = NN_TALL, wide = NN_WIDE, high = NN_HIGH, cards = NN_CARDS;        // rows of tiles of a card, and its grid
static_assert(ngrams::step == 3 && ngrams::height == 32);
constexpr uint32_t first_place(uint32_t column) { return column*parts/wide; }
constexpr uint32_t first_row(uint32_t line) { return line*tall/high; }

// The places c of a core follow each other, and so do the streams s of a place: tile 4c+s. The scales and the taps are the upper halves of tiles in FP32.
constexpr uint32_t cb_h = 0, cb_key = 1, cb_value = 2, cb_scales = 3, cb_taps = 4, cb_factors = 5, cb_shares = 6, cb_rows = 7, cb_before = 8, cb_scratch = 9;
constexpr uint32_t cb_part = 16, cb_result = 17, cb_normed = 18, cb_out = 19;

// Flags: of the parts one byte for each core that raises them, as many as rows are there
constexpr uint32_t sem_parts = 0, sem_factors = 3;

constexpr uint32_t seam_rows = cards+2;

// Of `used` rows of the chunk, how many rows of tiles does this card have to compute?
inline uint32_t rows_of(uint32_t used, uint32_t card) {
    const uint32_t before = 32*tall*card, there = used > before ? used-before : 0;
    return there < 32*tall ? (there+31)/32 : tall;
}
}  // namespace ngrams_chunk
