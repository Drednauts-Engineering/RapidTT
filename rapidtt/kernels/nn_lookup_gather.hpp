#pragma once
#include "nn_lookup_lists.hpp"

// The rows of a chunk attend to what the index has chosen for them: nn_lookup_pick.hpp.
//
//   block   32 rows of the chunk: a tile of the projections has them below each other
//   list    the groups that some row of a block looks at. As positions they are the rows of tiles, and the last tile has those of the block
//           itself. Four tiles are a batch, a page in GDDR (nn_lookup_lists.hpp)
//   lane    the heads of a KV head, or some of them, that go over a list together
//   crew    the cores that have the lanes of a KV head, one beside the other. They go over a list at the same time
//   part    what a crew has of a list
//
// All lists stand one behind the other, for one KV head after the other, and are cut into pieces that take the same time, one for a crew. So
// it does not matter how much a block wants to see. What has to be done once for a list, for its queries and its outputs, counts as
// `behind` tiles behind it. If a list goes on in the next piece, its cores get the sums so far. A core begins with such a part, and ends
// with the one that has begun before: until then the sums are there.
//
// K and V of a batch come from GDDR, K on NoC 0 and V on NoC 1. Each core of a crew brings some of the tiles, and gives them to the others,
// too: most of the time goes to put the numbers of a position where the tiles have them. A weight is exp(logit-base). If queries
// and keys are normed, all rows have the same base. If not, K comes by twice, and the first time only for the largest logit that each row
// has in the part, which is its base. A core adds up the weights, and weight x V, and divides at the end.
namespace lookup {
constexpr uint32_t hands = NN_HANDS, crew = fans/hands, pieces = cores/crew;            // hands: heads of a lane
constexpr uint32_t batch_tiles = chunks*tiles;                          // of K or V
constexpr bool folded = !NN_NORM && crew > 1;
constexpr uint32_t keys_in_batch = batch_tiles+folded*chunks;          // the masks behind K in the second pass
constexpr uint32_t cb_identity = 28;                                   // BF16: the left operand that adds those masks
constexpr uint32_t cb_help = 29;                                       // first pass: the records of K and where they go, from NoC 0 to NoC 1
constexpr uint32_t brought = (chunks+crew-1)/crew*in_tile;              // groups of a batch that a core brings at most
constexpr uint32_t behind = NN_END;

constexpr uint32_t cb_raw = 0, cb_queries = 1;              // a head before the norm, and all of the lane behind it
constexpr uint32_t cb_keys = 2, cb_values = 3;              // batches: K has tile 4t+c, V has 8c+t
constexpr uint32_t cb_weights = 4;
constexpr uint32_t cb_outs = 5, cb_sums = 6;                // FP32: weight x V, and the weights
constexpr uint32_t cb_gates = 7, cb_scale = 8, cb_turns = 9, cb_inverse = 10, cb_scratch = 11, cb_out = 16;
constexpr uint32_t cb_seen = 12;                            // of a batch: which of its groups each row looks at
constexpr uint32_t cb_through = 15;                         // The packer says that a batch is done.
constexpr uint32_t cb_landing = 17, landing = hands*(tiles+1+!NN_NORM);         // cb_outs, cb_sums and cb_shifts of the core before
constexpr uint32_t passes = NN_NORM ? 1 : 2;                // of K
constexpr uint32_t cb_tops = 13, cb_shifts = 14;            // of the heads: the largest logits so far, and the shifts (nn_lookup_weigh.hpp)
constexpr uint32_t cb_bases = 26;                           // the shifts as the FPU adds them to the logits
constexpr uint32_t cb_masks = 27;                           // for the maxima: one tile of masks for all heads of the lane
constexpr uint32_t cb_ones = 25, ones = NN_NORM ? 1 : chunks;                   // tiles in which every number is 1
constexpr uint32_t cb_full = 18, cb_sent = 19;              // The sums can go to the next core, and they have gone.
constexpr uint32_t cb_lengths = 20;                         // of all lists, in tiles
constexpr uint32_t cb_room = 21, cb_list = 23;              // and 22, 24 on NoC 1: records as they come, of two batches, and a page of a list
constexpr uint32_t sem_landed = 0, sem_room = 1, sem_there = 3;         // 2 and 4 on NoC 1: the others of the crew have room for a batch, and
                                                                        // their tiles of it have come

struct Part {
    uint32_t v, place, block, from, to, all;                // the KV head, the place in the crew, and tiles of the list: from..to-1 of all
    bool begins() const { return !from; }
    bool ends() const { return to == all; }
    uint32_t head(uint32_t u) const { return (v*crew+place)*hands+u; }
};

class Parts {
    const volatile tt_l1_ptr uint32_t* const lengths;
    const uint32_t blocks;
    uint32_t whole = 0;                                     // of all lists

public:
    Parts(uint32_t lengths, uint32_t blocks) : lengths(reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(lengths)), blocks(blocks) {
        invalidate_l1_cache();
        for (uint32_t b = 0; b < blocks; ++b) whole += this->lengths[b];
    }

    // Where a piece begins: with a batch.
    uint32_t begin(uint32_t piece) const {
        const uint32_t with = whole+blocks*behind, at = kv*with*piece/pieces;
        uint32_t rest = at%with, before = at/with*whole;
        for (uint32_t b = 0; b < blocks; before += lengths[b++]) {
            if (rest < lengths[b]+behind) return before+least<uint32_t>((rest+chunks/2)/chunks*chunks, lengths[b]);
            rest -= lengths[b]+behind;
        }
        return before;
    }

    // f(part) for all that a core has, in the order that is above
    template <typename F> void each(uint32_t core, F f) const {
        const uint32_t piece = core/crew;
        if (piece >= pieces) return;
        const uint32_t from = begin(piece), end = begin(piece+1);
        if (from == end) return;
        const auto walk = [&](auto g) {
            uint32_t v = from/whole, rest = from%whole, b = 0, at = from;
            while (rest >= lengths[b]) rest -= lengths[b++];
            for (uint32_t i = 0; at < end; ++i, rest = 0) {
                const uint32_t length = lengths[b], n = least(length-rest, end-at);
                g(i, Part{v, core%crew, b, rest, rest+n, length});
                at += n;
                if (++b == blocks) b = 0, ++v;
            }
        };
        uint32_t last = 0;
        bool goes_on = false;
        walk([&](uint32_t i, const Part& part) { last = i, goes_on = !part.ends(); });
        if (goes_on && last) walk([&](uint32_t i, const Part& part) { if (i == last) f(part); });
        walk([&](uint32_t i, const Part& part) { if (i && !(goes_on && i == last)) f(part); });
        walk([&](uint32_t i, const Part& part) { if (!i) f(part); });
    }

    // The core with the next piece for the same heads
    uint32_t next(uint32_t core) const {
        uint32_t piece = core/crew+1;
        while (begin(piece) == begin(piece+1)) ++piece;
        return piece*crew+core%crew;
    }
};
}  // namespace lookup
