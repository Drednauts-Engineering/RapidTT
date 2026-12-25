#pragma once
// The residual streams of a step (nn/streams.py): what the kernels of both kinds of cores have to know.
//
// Line cores have the streams, one tile or two of each. Each adds the update to them, mixes them, and sends the sum of the squares
// of every row of the mix to the root, a core of its own. The root adds them up and tells all of them 1/rms of every row.
//
// With NN_PREFIX the update is this card's part of a sum, and the program begins with that (nn_sum.hpp). The sum has the first so many common arguments, and
// the buffers 0 to 3.
//
// Everything small stands in faces of 16 x 16. A tile of 8 rows is a face as well: the rows 0..7 have the first 16 columns, the
// rows 8..15 the others. For what happens here it does not matter.
#ifndef NN_PREFIX
#define NN_PREFIX 0
#endif

namespace streams {
constexpr uint32_t count = NN_STREAMS, rows = NN_ROWS, each = NN_EACH, reads = NN_READS, parts = NN_PARTS;
constexpr uint32_t root = parts/each;                   // number of the core behind the line
constexpr bool big = rows == 32;
constexpr uint32_t halves = big ? 2 : 1;                // groups of 16 rows, or the only one of 8
// A part: the sums of a tile, for every read and half 16 words. With 8 rows both reads share the 16 words.
constexpr uint32_t blocks = big ? reads*halves : 1;
constexpr uint32_t faces = (parts+15)/16;               // of the root, for a block: a part in each row
constexpr uint32_t pairs = (faces+1)/2;                 // two faces to a tile, all of them in DST at once

// The root sends one face per block: rows 0..3 hold 1/rms, row 4 of the last face marks the end of the packet.
constexpr uint32_t cb_state = 20, cb_update = 21, cb_scale = 22, cb_mix = 23, cb_sums = 24, cb_parts = 26, cb_inverses = 27;
constexpr uint32_t cb_kept = 16, cb_line = 17;          // and 18: the second read
constexpr uint32_t together = 3;                        // columns that a chunk norms at a time: with scales and sums they fill DST
static_assert(!big || rows == 32);
static_assert(rows == 8 || rows == 32);
static_assert(reads <= 2);
}  // namespace streams
