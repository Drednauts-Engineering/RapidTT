#pragma once
#include "nn_line.hpp"
// The residual of a step and the norms around it (nn/residual.py): what the kernels of a core of the line and of the root have to know.
namespace residual {
using line::rows, line::big;
constexpr uint32_t each = NN_EACH, cores = NN_PARTS;
constexpr uint32_t blocks = big ? 2 : 1;                    // groups of 16 rows, or of 8
constexpr uint32_t block_bytes = 256;                       // what a core sends for each: 4 sums x 16 rows in FP32, four rows of a face

// The rows that there are: with NN_COUNTED so many as the table of the step says (nn/rows.py), at address `table`, otherwise all. Nobody computes or
// sends anything for the others, but in fours. Whoever makes a line for a step leaves in their places what the L1 had there. So they are 0 here from
// the first program of a step on, each by itself, whatever comes in.
struct Some {
    uint32_t n, fours, blocks;                              // rows, of four, and of 16
    uint32_t tiles;                                         // of the root: 16 blocks in each. An odd number
    explicit Some(uint32_t table) {
        n = NN_COUNTED ? *reinterpret_cast<volatile uint32_t*>(table) : rows;
        if (!n) n = 1;
        fours = (n+3)/4, blocks = (n+15)/16, tiles = (cores*blocks+15)/16 | 1;
    }
};
// What a core gets for each: two faces. The first has 16 times the factors of the rows behind the part, the other those before the next one.
constexpr uint32_t factor_tiles = big ? 1 : 2, factor_bytes = 2*blocks*1024;

// cb_scale only tells the format of the scales: they are read where they stand.
constexpr uint32_t cb_x = 0, cb_y = 1, cb_scale = 2, cb_sums = 3, cb_factor = 4, cb_parts = 5, cb_factors = 6, cb_times = 7;
constexpr uint32_t cb_kept = 16, cb_out = 17, cb_tap = 18;
}  // namespace residual
