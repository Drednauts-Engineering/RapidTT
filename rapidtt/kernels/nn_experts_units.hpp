#pragma once
// How the 8 cores of a block (nn_experts_blocks.hpp) share the work of an expert in a chunk. Its weights come in units, as in nn_experts.hpp:
// each has `columns` tiles of the inner values, with their columns of up and their rows of down. Core i computes the units from first_unit(i)
// to first_unit(i+1), and the i-th part of the columns of y, from all of them.
//
// The weights of an expert can be too many for a block. Then it is computed in SLICES, each with some of its units, as if they were experts: any blocks
// take them, and a pair has a result for each.
#include <cstdint>
#include "nn_experts_blocks.hpp"
namespace experts {
constexpr uint32_t width = NN_WIDTH, columns = NN_COLUMNS, outs = columns*(1+NN_GATED);     // tiles of x, of a unit, and of up for a unit
constexpr uint32_t up_tiles = width*outs, unit_tiles = up_tiles+columns*width;              // of a unit
constexpr uint32_t slices = NN_SLICES;
constexpr uint32_t units = NN_UNITS, inner = units*columns;             // that a slice of an expert has here at most, and its inner tiles
static_assert(units && (slices == 1 || !NN_SHARED));                    // with 0 a core would send its part of h without an end, over the L1 of the others
constexpr uint32_t mine = (units+size-1)/size;                          // units of a core at most
constexpr uint32_t piece = width/size, line = 64*piece;                 // tiles of a core of a block, and bytes of a row in BF16
constexpr uint32_t page = 8;                                            // tiles of weights
constexpr uint32_t first_unit(uint32_t i, uint32_t n) { return i*n/size; }  // of core i, if the expert has n units here
static_assert(width % size == 0 && unit_tiles % 64 == 0);

// The weights: each of the two movers hands over its half of them in a buffer of its own. Those of the shared expert can have more bits. They
// are in the same memory, one slot in place of all others.
constexpr uint32_t cb_weights = 1, cb_twin = 4, cb_shared = 10, cb_shared_twin = 11, cb_plan = 7;
constexpr uint32_t twin(uint32_t cb) { return cb == cb_shared ? cb_shared_twin : cb_twin; }
// Tiles in DST at a time, of the n that belong together: half of it has room for 4. of: such a number has to be a multiple of that.
constexpr uint32_t in_half(uint32_t n, uint32_t of = 1) {
    uint32_t most = 4;
    while (n % most || most % of) --most;
    return most;
}

// The inner values of page i of pairs, for a second program: in the L1 of all cores as far as there is room (NN_NEAR pages), then in the GDDR
constexpr uint32_t inner_bytes = inner*2048;
}  // namespace experts
