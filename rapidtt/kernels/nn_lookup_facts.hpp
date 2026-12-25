#pragma once
#include "nn_lookup_chunk.hpp"

// K, V and the keys of the index go to GDDR for a whole chunk. A block is 32 rows of it, as the projections have them in tiles. Core i
// makes K and V of the blocks and KV heads i, i+cores.., and core cores-1-i the keys of the blocks i, i+cores..
namespace lookup {
constexpr uint32_t cb_raw = 0, cb_packed = 17;              // K and then V of a block, before and behind the norm: BF16 and BFP8
constexpr uint32_t cb_part = 6, cb_key = 18;                // the projections of a block for the index, and tiles with its keys
constexpr uint32_t cb_key_scale = 7, cb_scale = 8, cb_turns = 9, cb_inverse = 10, cb_scratch = 11, cb_key_turns = 12, cb_room = 13;
constexpr uint32_t ring = 64, ring_page = 320;              // as in nn_lookup_write.hpp

// Whole groups that end in the first n rows of a block, and where the first of them stands in a tile of keys.
constexpr uint32_t keys_of(uint32_t n) { return n/every; }
constexpr uint32_t place_of(uint32_t block) { return block*(32/every)%32; }
}  // namespace lookup
