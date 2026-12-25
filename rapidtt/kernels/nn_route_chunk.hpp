#pragma once
// What the kernels of a router's chunk have to know (nn/moe.py). Core number t (nn_experts_spread.hpp) has `mine` rows from t*mine on, one or
// more rows of tiles: it computes the logits of all experts for them, and chooses. What it has chosen goes to the GDDR, NN_CHOICE bytes for each
// row, one behind the other in pages of 4,096. To the wires between the cards (nn/wire.py) these are tiles in FP32. Each card can choose for its own
// rows. For a row there are
//
//   the weights of the `chosen` experts, in FP32
//   their numbers in 16 bits, rising
//   the weight of the shared expert, which all rows take, if there is one
//
// nn_experts_table.hpp says what becomes of them. Rows that are not there choose as well, and nobody looks at it.
#include <cstdint>
#include "nn_experts_spread.hpp"
namespace route {
constexpr uint32_t workers = NN_WORKERS, mine = NN_ROWS/workers, laps = mine/32;         // cores, rows of a core, and rows of tiles
constexpr uint32_t rows = 32, inputs = NN_INPUTS;                       // of a tile, and tiles of x
constexpr uint32_t experts = NN_EXPERTS, chosen = NN_CHOSEN;
constexpr uint32_t columns = experts/32, all = columns+NN_SHARED;       // tiles of logits, and with that of the shared expert
static_assert(experts % 32 == 0 && (experts & (experts-1)) == 0 && chosen <= 16 && inputs % 8 == 0 && workers < NN_ALL && laps <= 8);

// The last core reads the matrix, and sends it to all others, a block of up to 64 tiles at a time: as many columns as there is room for in DST,
// with all rows of tiles, and as many inputs as there is room for in the block. The tiles of an input stand behind each other: with one of x the
// FPU multiplies them all. For x in BFP8 two phases are exact. BF16 has one bit more, and without it some rows choose another expert: that takes a third.
// f(how many columns, first input, how many)
constexpr uint32_t source = NN_ALL-1, page = 8, wide = 8/laps, block = 64, depth = NN_DEPTH;
constexpr uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }
template <typename F>
constexpr void for_blocks(uint32_t first, F f) {                        // of the columns first..first+wide-1
    const uint32_t many = least(all-first, wide), deep = block/many/page*page;
    for (uint32_t k = 0; k < inputs; k += deep) f(many, k, least(deep, inputs-k));
}

// Semaphores: for each place of a block, how often the cores have had room there; the blocks that have come; what the source sends as that
enum : uint32_t { ROOM, THERE = NN_DEPTH, SENT };

// The scores are integers in the same order. Instead of their last bits they have the number of the expert, counted backwards: of equal ones
// the first is the largest.
constexpr uint32_t expert_of(int32_t key) { return experts-1-(key & (experts-1)); }

constexpr uint32_t ids_at = 4*chosen, gate_at = ids_at+(chosen+1)/2*4, choice_bytes = NN_CHOICE;       // of a row
constexpr uint32_t together = 4096/choice_bytes;                        // rows of a page
constexpr uint32_t cb_x = 0, cb_matrix = 1, cb_bias = 2, cb_out = 6, cb_done = 8;
constexpr uint32_t cb_logits = 16, cb_scores = 17, cb_values = 18, cb_shares = 19, cb_gate = 20;
// x: 8 tiles of the first row of tiles, 8 of the next one, and so on, then the next 8 inputs. Logits: of 32 experts for all rows, then of the
// next ones. cb_scores: the same, and behind each tile one with the values, if those are not the logits.
constexpr uint32_t step = 1+NN_BIAS;
}  // namespace route
