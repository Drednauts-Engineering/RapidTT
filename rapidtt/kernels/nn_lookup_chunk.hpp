#pragma once
#include "nn_lookup.hpp"

// What the programs for a whole chunk share. The first arguments that all cores get are the addresses of its table (nn/rows.py), and of the word
// that says which card this is.
//
// nn_lookup_facts_*: K, V and the keys of the index go to GDDR. nn_lookup_pick_*: the index chooses, and every 32 rows get a list of all
// that they look at. nn_lookup_gather_*: they attend to it.
//
// All cards need K, V and the keys of all rows. But the others are for some of the rows: each of NN_CARDS cards has an n-th of the chunk, one card
// behind the other. A short text can leave some of them without rows.
namespace lookup {
struct Chunk {
    uint32_t n, slot, start, end;                           // rows of this card, the first position, and how many the last row sees
    uint32_t blocks;                                        // of 32 rows
    uint32_t before = 0;                                    // blocks of the cards in front of this one
    Chunk() {
        invalidate_l1_cache();
        const auto word = [](uint32_t argument, uint32_t i) {
            return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(argument))[i];
        };
        n = word(0, 0), slot = word(0, 2), start = word(0, 3);
        if (NN_CARDS > 1) {
            constexpr uint32_t mine = most/NN_CARDS;
            const uint32_t others = word(1, 0)*mine;
            n = n > others ? least(n-others, mine) : 0, start += others, before = others/32;
        }
        end = start+n, blocks = (n+31)/32;
    }
    bool picks() const { return n && end/every > budget/every; }
    uint32_t last(uint32_t block) const { return least(start+32*block+32, end)-1; }         // the position of its last row
    uint32_t rows(uint32_t block) const { return least<uint32_t>(32, n-32*block); }
};
}  // namespace lookup
