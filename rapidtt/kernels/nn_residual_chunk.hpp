#pragma once
#include "nn_line.hpp"
// The residual of a chunk (nn/residual.py, LongResidual): NN_TALL rows of NN_COLUMNS tiles. NN_PARTS cores beside each other, a group, have a row of
// tiles together. NN_GROUPS groups take the rows in turn. x stays in the L1 of these cores, row behind row.
//
// A core first sums over its columns, for all of its rows. The cores of a group send each other these sums, once, and then every core has the factors
// of the rows, and goes over its tiles again.
namespace chunk {
constexpr uint32_t columns = NN_COLUMNS, tall = NN_TALL, parts = NN_PARTS, groups = NN_GROUPS;
constexpr uint32_t most = 2*((columns/2+parts-1)/parts);    // tiles that a core has of a row, at most
constexpr uint32_t bf16 = 2048, bfp8 = 1088, fp32 = 4096, of_y = NN_BYTES_Y;           // bytes of a tile
constexpr uint32_t terms = NN_TERMS;                        // y is the sum of so many tensors
constexpr uint32_t scale_tiles = (most+31)/32;              // of a norm, with 32 numbers for every column of tiles
constexpr uint32_t begin(uint32_t part) { return 2*(part*(columns/2)/parts); }

struct Mine {                                               // of core i: its first row of tiles and how many, its part, and which columns that are
    uint32_t row, rows, part, first, tiles;
    explicit Mine(uint32_t i) : row(i/parts), rows((tall-row+groups-1)/groups), part(i%parts), first(begin(part)), tiles(begin(part+1)-first) {}
};

// x, and in the same place kept: `most` tiles for every row. y: all rows, and the terms of a tile stand beside each other. The scales: those for the
// norm behind the part, and then the others. The sums of a part stand together.
constexpr uint32_t cb_x = 0, cb_y = 1, cb_scale = 2, cb_sums = 3, cb_parts = 4, cb_factors = 5, cb_kept = 16, cb_out = 17, cb_tap = 18;
}  // namespace chunk
