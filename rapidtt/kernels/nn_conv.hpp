#pragma once
#include "nn_line.hpp"
// A convolution over the rows of a line (nn/conv.py): what the kernels of its cores have to know.
namespace conv {
constexpr uint32_t rows = line::rows, each = NN_EACH;       // tiles of the line on a core
constexpr uint32_t group = 16;                              // numbers beside each other whose kernels change together: a row of a face
constexpr uint32_t cb_x = 0, cb_before = 1;                 // the rows, and the row before each of them
// What the input adds to the kernels: a tile for the row itself, one for that before it. In the 16 columns on the left 16 groups stand beside
// each other, and those of a core are among them.
constexpr uint32_t cb_change = 2;
constexpr uint32_t cb_base = 3;                             // the kernels without it. It only tells their format: they are read where they stand
constexpr uint32_t cb_out = 16;
static_assert(each <= 2);
}  // namespace conv
