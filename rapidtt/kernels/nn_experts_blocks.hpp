#pragma once
// The blocks of cores that compute the experts of a chunk (nn_experts_chunk.hpp), and the list of what there is to do for them, which
// nn_experts_table_plan.cpp makes. Blocks are not equally fast: where the weights come from and who else reads decide that. So nobody plans
// which block computes what. A block takes the next one of the list whenever it has room for its weights.
//
// The list, of which there is a copy for every block (nn_experts_pages.hpp), in words: how many there are, the number of the post for those who carry
// experts from RAM (nn_carry.hpp), 6 x 0. Then for each: its first page of pairs, how many pairs it has, the number of the first one, the address of its
// weights, its units on this card, its pages, 1 if it is the shared expert, and its number. The upper half of the units says how many experts have to come
// from RAM until this one is there. The pages of the shared expert, which has a pair for every row, stand there in `sharers` parts of their own, and the
// last blocks begin with one each. The others come behind it, those with the most pages first, but those that have to come behind all that are there. In
// real texts half of all rows can take the same expert. So one that has more than 3/4 of the pages that a block gets on the average is there in parts,
// too: several blocks read its weights.
#include <cstdint>
namespace experts {
// Blocks stand upright in all columns of the grid, and below them others lie in the rows that are left.
constexpr uint32_t size = 8;                                            // cores of a block
constexpr uint32_t high = NN_ALL/NN_WIDE, tall = high/size, lying = NN_WIDE/size, blocks = tall*NN_WIDE+high % size*lying;
constexpr uint32_t sharers = !NN_SHARED ? 0 : blocks < 3 ? blocks : 3;  // each of them reads the weights of the shared expert
constexpr uint32_t more = 2*blocks;                                     // that there can be, for experts in parts
constexpr uint32_t entries = NN_EXPERTS+sharers+more, list_bytes = (32*(entries+1)+63) & ~63u;

constexpr uint32_t core_of(uint32_t b, uint32_t i) {
    if (b < tall*NN_WIDE) return NN_WIDE*(b/NN_WIDE*size+i)+b % NN_WIDE;
    b -= tall*NN_WIDE;
    return NN_WIDE*(tall*size+b/lying)+b % lying*size+i;
}
// The last core is in no block. It has the counters that say which entry of the list is next. The answer to an atomic can be wrong on Blackhole while
// the core that is asked has an atomic of its own under way on the same NoC, or gets one that wants no answer (tt-isa-documentation,
// WormholeB0/NoC/Atomics.md). So a program that asks this core must not let it send any.
constexpr uint32_t counter = NN_ALL-1;
static_assert(high % size && lying*size < NN_WIDE);
struct Seat { uint32_t block, i; };                                     // block: `blocks` for a core that belongs to none
inline Seat seat() {
    const uint32_t x = get_absolute_logical_x(), y = get_absolute_logical_y();
    if (y < tall*size) return {y/size*NN_WIDE+x, y % size};
    if (x < lying*size) return {tall*NN_WIDE+(y-tall*size)*lying+x/size, x % size};
    return {blocks, 0};
}
}  // namespace experts
