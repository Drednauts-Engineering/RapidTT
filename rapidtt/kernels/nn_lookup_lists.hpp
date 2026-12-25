#pragma once
#include "nn_lookup_chunk.hpp"

// What a block of 32 rows looks at: the groups that at least one of them has chosen, the smaller numbers first, in tiles of 32 positions.
// Some tiles are not full, and nobody looks at the rest of them. The last tile has the positions of the block itself.
//
// If all rows of a block see everything, its list has all groups in front of the block. Nobody writes it: listed() says so.
//
// A page in GDDR has a batch, four tiles: the numbers of their groups, and then for every row a bit for each group, the highest one for the
// first group of a tile. If a group is four positions, a word has the bits of four rows, a byte for each. The words stand as a tile in DST
// has them: a vector there has eight of them in every other column, and the next tile of the list has the columns in between.
namespace lookup {
constexpr uint32_t chunks = NN_CHUNKS;                      // tiles of a batch
constexpr uint32_t in_tile = 32/every, in_batch = chunks*in_tile;       // groups
constexpr uint32_t bits_words = in_batch, list_page = 4*(in_batch+bits_words);

// Whether nn_lookup_pick.hpp makes the list of a block. The blocks that have none stand in front of the others.
inline bool listed(const Chunk& chunk, uint32_t block) { return NN_INDEX && chosen(chunk.last(block)); }
// How many tiles a list has that nobody writes
inline uint32_t tiles_of_all(const Chunk& chunk, uint32_t block) { return (chunk.start+32*block)/32+1; }

// The word of tile t of a batch with the bits of a row, and the bit of its group q
constexpr uint32_t word_of(uint32_t t, uint32_t row) {
    return every == 4 ? 16*(t/2)+2*(row/4)+t%2 : 64*(t/2)+32*(row/16)+16*(row%2)+row%16/2*2+t%2;
}
constexpr uint32_t bit_of(uint32_t row, uint32_t q) { return every == 4 ? 8*(row%4)+7-q : 31-q; }
}  // namespace lookup
