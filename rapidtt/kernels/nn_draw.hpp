#pragma once
// What the host has to know of the logits of a step to draw tokens from them (nn/draw.py).
//
// Every core has some columns of the logits, a word each. It finds the largest number of every row among them. These go to the first core
// of its row of cores, from there to core 0, and the largest of all back to every core. Then it adds up the weights of its words,
// exp((x-largest)*heat), and finds those whose weight is exp(-NN_REACH) or more. If the model has a soft cap (NN_CAP), limit*tanh(gain*x)
// stands there for x. What is told are the numbers before it. The host gets 64 bytes from every core about every row:
//
//   word 0   how many words it names. In the upper half how much smaller than the largest number the best one is that it had to leave out
//   word 1   the sum of all its weights, FP32
//   word 2   the largest number of all cores, FP32
//   others   column << 16 | how much smaller it is: its best words, in any order. These differences are in BF16. So near the largest number
//            they have more digits than the numbers would have
#include <cstdint>

namespace draw {
constexpr uint32_t rows = NN_ROWS, each = NN_EACH, cores = NN_PARTS;    // rows of a tile of the line, its tiles on a core, its cores
constexpr uint32_t most = 13, told = 64, none = 0x7f80;                 // words that a core names, bytes, infinity
constexpr uint32_t cb_x = 0, cb_row = 1, cb_room = 2, cb_told = 3, cb_best = 16, cb_sums = 17, cb_found = 18;
constexpr uint32_t masks = (each+31)/32;                                // tiles. Column t of a row has a bit for each word of tile t
static_assert((rows == 8 || rows == 32) && masks <= 4);

// Tiles of a core that have words. The last card can have fewer than the others, and the last cores none.
inline uint32_t tiles(uint32_t card, uint32_t self) {
    const uint32_t first = card*NN_WORDS+self*each, end = (card+1)*NN_WORDS < NN_VOCABULARY ? (card+1)*NN_WORDS : NN_VOCABULARY;
    return first >= end ? 0 : end-first < each ? end-first : each;
}

// Where a number is in a tile of 32 rows
constexpr uint32_t place(uint32_t row, uint32_t column) { return (row/16*2+column/16)*256+row%16*16+column%16; }
}  // namespace draw
