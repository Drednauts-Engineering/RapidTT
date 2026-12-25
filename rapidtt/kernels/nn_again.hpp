#pragma once
// The best words of a coarse product once more, with the matrix itself (nn/again.py): what its kernels have to know together.
//
// Before this program every row has a list of its best NN_MANY words on this card, by a copy of the matrix in fewer bits (nn/best.py). A word that is
// not much worse there than the first one can be the best one by the matrix itself. So for each of them a core reads the column of tiles that has
// the word, multiplies the input with it like nn_dense.hpp, and sends what the word gets to the home of the row, which keeps the best one. The
// sums are the same to the last bit as those of the whole product.
//
// Unit u is word u/NN_ROWS of the list of row u%NN_ROWS. So the first words of all rows, for which there nearly always is something to do, are on
// different cores.
#include "nn_dense.hpp"

namespace again {
constexpr uint32_t tall = NN_TILE/64, rows = NN_ROWS, many = NN_MANY;   // rows of a tile, those that a step can have, words of a list
constexpr uint32_t units = rows*many, workers = NN_WORKERS, apart = NN_APART;       // the workers stand `apart` cores from each other
constexpr uint32_t mine = (units+workers-1)/workers;                    // units of a worker at most
constexpr uint32_t homes = rows < NN_ALL ? rows : NN_ALL;
constexpr uint32_t half = dense::portion;               // the inputs come in two pieces

constexpr uint32_t cb_x = 0, cb_w = 2;                                  // the halves of the input, and of a column: what comes on NoC 0, and on NoC 1
constexpr uint32_t cb_lists = 4, cb_plan = 5, cb_room = 6;              // some memory for each mover, for the plan of a core, and at home
constexpr uint32_t cb_y = 16;                                           // a tile of the outputs, in FP32
}  // namespace again
