#pragma once
// What the kernels of a router (nn/moe.py) have to know. Its cores are those of nn_column.hpp: the i-th one is place(NN_BEFORE+i).
//
// The c-th core computes the logits of the experts 32c..32c+31 for all rows, and picks the best of them for every row. The last of these cores
// computes the weight of the shared expert, if there is one. Behind them is a core for every row, which makes the choice for its row; if
// the step has only one, the root does that itself. The root, the core behind all, turns the values of the choices into weights, and makes
// the table of the chosen experts, which goes to all cores (nn_experts.hpp has its form).
// With NN_INPUT the first NN_OUTPUTS of the NN_BEFORE cores before them compute the input of the experts (nn/early.py), a tile each, with the kernels of the columns: so the
// cards send these to one rectangle.
// With NN_FUSED the order of cores is instead that of the experts, and the root is their sender. See nn_experts_choose.hpp.
#ifndef NN_FUSED
#include "nn_column.hpp"
#endif

namespace route {
constexpr uint32_t most = NN_MOST, rows = NN_TALL;                      // rows of the step, and of a tile
constexpr uint32_t inputs = NN_INPUTS;                                  // tiles of x
constexpr uint32_t experts = NN_EXPERTS, chosen = NN_CHOSEN;
constexpr uint32_t columns = experts/32, last = columns+NN_SHARED;      // cores with 32 experts, and with the shared one
#ifdef NN_FUSED
constexpr uint32_t cores = NN_ALL, root = cores-1, first = 16, after = first+last;
constexpr uint32_t sets = most < 16 ? (most+1)/2 : 8;   // pairs of movers that choose from a column
static_assert(after+sets*columns <= root && NN_UNITS <= first && chosen == 8);
#else
constexpr uint32_t root = last+most, cores = NN_ALL;                    // the root, and the cores of the card
constexpr uint32_t place(uint32_t i) { return nn::column::place(NN_BEFORE+i); }
inline uint32_t me(uint32_t core) { return nn::column::number(core)-NN_BEFORE; }
#endif
constexpr uint32_t none = 0xffffffff;                                   // position of an empty row
constexpr uint32_t page = 8;                                            // tiles
static_assert(experts % 32 == 0 && chosen <= 16 && inputs % page == 0 && root < cores);

// A router that looks ahead (nn_route_soon.cpp) does nothing for fewer rows than NN_LEAST. table: that of the rows
#ifndef NN_LEAST
#define NN_LEAST 0
#endif
inline bool few(uint32_t table) {
    uint32_t live = 0;
    for (uint32_t r = 0; r < most; ++r) live += reinterpret_cast<const volatile uint32_t*>(table)[4+most+r] != none;
    return live < NN_LEAST;
}

// In words: what a core offers a row, [key, value, number] of its best experts, the best first; and the choice of a row, [value, number].
constexpr uint32_t offer = (3*chosen+3)/4*4, choice = (2*chosen+3)/4*4;

#ifdef NN_FUSED
constexpr bool direct = rows == 8;
constexpr uint32_t cb_x = direct ? 20 : 0, cb_matrix = 8, cb_offers = 9, cb_choices = 10, cb_values = 12, cb_entries = 14;
constexpr uint32_t cb_scores = 18, cb_shares = 19;
#else
constexpr uint32_t cb_x = 0, cb_matrix = 1, cb_bias = 2, cb_offers = 3, cb_choices = 5, cb_values = 6, cb_places = 7, cb_entries = 8;
constexpr uint32_t cb_post = 9, cb_scores = 16, cb_shares = 17, cb_input = 18;
#endif
}  // namespace route
