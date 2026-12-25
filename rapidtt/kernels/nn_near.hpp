#pragma once
// The words that can be the best ones once more, with the matrix itself (nn/near.py): what its kernels have to know together.
//
// A copy of the matrix in fewer bits has said what every word of a row gets, and nn_pick_io.hpp has left on every core the largest of every eight of these (pick::Peaks). nn_pick_all.cpp says for each row
// how large such a number has to be, so that the word can still be the best one of all cards. Now every core multiplies the input with those of its own columns of tiles that have such a word for some row,
// however many: it reads the column of the matrix itself, and what the 32 words of it get are the same sums to the last bit as those of the whole product. Then it sends the best word of each row home.
#include "nn_dense.hpp"

namespace near {
constexpr uint32_t rows = NN_ROWS, tall = NN_TILE/64;                   // that a step can have, and of a tile
constexpr uint32_t busy = NN_SPAN;                                      // the first cores have columns
constexpr uint32_t homes = rows < NN_ALL ? rows : NN_ALL;               // row r is at home on core r%homes
constexpr uint32_t half = dense::portion;                               // the inputs come in two pieces

constexpr uint32_t cb_x = 0, cb_w = 2;                                  // the halves of the input, and of a column: what comes on NoC 0, and on NoC 1
constexpr uint32_t cb_room = 4, cb_plan = 5, cb_home = 6, cb_peaks = 7; // some memory for each mover, for the number of columns, at home, and what the copy has left there
constexpr uint32_t cb_y = 16;                                           // a tile of the outputs, in FP32
}  // namespace near
