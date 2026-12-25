#pragma once
// Which word stands where in a head that has the words of a draft on the cores that have them there (nn/head.py: Order): a core, one of NN_HOLDERS, has NN_COLUMNS columns of tiles, first NN_THEIRS of
// the draft. The draft has NN_THEIR_TILES of them on every card, those of the first NN_THEIR_FIRST and, behind a gap, of others, NN_THEIR_ALL on all cards. They go round the cards, and on each card round
// its cores: the words that are said most often stand side by side, and so every card and every core has as many of them to look at again. Where the draft has no word for the last of these columns there is
// one of the others here, and in the matrices of the draft itself (NN_DOUBLES) one that it has already. The other words fill the last columns of every core. Without NN_HOLDERS all words stand in their
// order.
#include <cstdint>

namespace order {
// The number in the vocabulary of column `column` of this card
inline uint32_t tile(uint32_t card, uint32_t column) {
#ifdef NN_HOLDERS
    constexpr uint32_t rest = NN_HOLDERS*NN_THEIRS-NN_THEIR_TILES;      // what the draft leaves of its columns
    const uint32_t core = column/NN_COLUMNS, there = column%NN_COLUMNS;
    uint32_t of_draft = there*NN_HOLDERS+core;
    if (NN_DOUBLES && of_draft >= NN_THEIR_TILES) of_draft -= NN_THEIR_TILES;
    if (there < NN_THEIRS && of_draft < NN_THEIR_TILES) {
        const uint32_t t = of_draft*NN_CARDS+card;
        return t < NN_THEIR_FIRST ? t : t+NN_THEIR_GAP;
    }
    const uint32_t t = card*(NN_WORDS/32-NN_THEIR_TILES)+(there < NN_THEIRS ? of_draft-NN_THEIR_TILES : rest+core*(NN_COLUMNS-NN_THEIRS)+there-NN_THEIRS);
    return t+(t < NN_THEIR_GAP ? NN_THEIR_FIRST : NN_THEIR_ALL);
#else
    return card*(NN_WORDS/32)+column;
#endif
}
}  // namespace order
