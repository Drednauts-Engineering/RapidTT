#pragma once
#include "nn_lookup_lists.hpp"

// Makes the lists of a chunk (nn_lookup_lists.hpp). A row looks at the groups with the best scores, as many as the budget has, and at the
// positions since the last whole group. If scores are equal, the smaller numbers come first.
//
//   page    the keys of 32 groups
//   share   some of the pages that a block sees, for a core. All pages of all blocks stand in one line, block behind block, and this is cut
//           into pieces of the same size. If the scores of a piece find no room on a core, some blocks come after the others: a pass
//   team    the cores with the shares of a block, one beside the other. The first one leads
//
// 1. A core scores its pages for the 32 rows: a tile for a page, whose rows are groups. The leader gets the sum of the scores of every row,
//    that of their squares and that of their cubes, and guesses three marks around the worst of the best scores, the threshold.
// 2. The cores count the scores that are as large as each of the marks. The leader finds better ones. This is done again until few scores
//    are left between two marks for every row. With real texts twice are enough: the guess is .08 deviations off, and some 20 are left.
// 3. These go to the leader, which finds the threshold among them.
// 4. Each core makes its part of the list.
//
// A record has four numbers for each row, and goes from a core to its leader: the sums, or three counts. A tile of marks comes back. It has
// the state of the leader in it, too.
namespace lookup {
constexpr uint32_t best = budget/every;                     // groups for a row
constexpr uint32_t trials = 4;                             // guesses for the upper tail before falling back to ordinary interpolation
constexpr uint32_t room = NN_ROOM;                          // pages whose scores a core has room for
constexpr uint32_t shares_most = NN_SHARES_MOST;            // of a core, in a pass
constexpr uint32_t records_most = 8*NN_LANDED;              // cores of a team: a tile has room for the records of 8
constexpr uint32_t landed_most = shares_most+NN_LANDED;     // Only the last share of a core goes on in others. So it has its records behind
                                                            // those of the others, which have a tile each.
constexpr uint32_t record_bytes = 512;                      // two rows of 16 numbers for each of the four: the first rows of a tile

constexpr uint32_t cb_raw = 0, cb_asks = 1;                 // a head before the norm, and all queries of a block: tile t*asks + head
constexpr uint32_t cb_pages = 2;                            // and 3: every other page of keys, from each data movement kernel
constexpr uint32_t cb_scores = 4, cb_sums = 5;              // of all pages of a core. The sums of each share
constexpr uint32_t cb_records = 6, cb_landed = 7;           // of each share, and those of the teams that this core leads
constexpr uint32_t cb_scale = 8, cb_turns = 9, cb_inverse = 10, cb_scratch = 11;
constexpr uint32_t cb_next = 16, cb_marks = 17;             // from the leader, and as each share has them
constexpr uint32_t cb_words = 18;                           // which scores are as large as the two marks around the threshold
constexpr uint32_t cb_few = 19, cb_places = 20;             // the scores in between, one row behind the other, and where they come from:
                                                            // 32 p + the number of the group in page p of the share
constexpr uint32_t few_most = 1280;                         // of a block. Rows without room take the smaller numbers.
constexpr uint32_t cb_cut = 21;                             // for every row the last score that it takes, and its number among them
constexpr uint32_t cb_later = 22, cb_page = 23;             // what the cores in front of this one have told it, and pages of a list
// If the queries come from behind a layer norm (nn_lookup_write.hpp): x, the sums over its columns, what the queries get behind the norm, a
// row for a head, and the weights of the heads for every row
constexpr uint32_t cb_x = 12, cb_x_sums = 13, cb_bias = 14, cb_share = 15, x_tiles = NN_X_TILES, x_some = 6;

// A block too big for one pass still has all cores. Its tail goes through the last six tiles of cb_scores. The flags
// protect these tiles between PACK and NoC 1 (saved), NoC 0 and UNPACK (back), and NoC 1 and UNPACK (last).
constexpr uint32_t cb_saved = 24, cb_back = 25, cb_last = 26;
constexpr uint32_t together = 6, kept = (room/together-1)*together;
static_assert(!NN_SPILL || (room >= 2*together && kept+NN_SPILL <= 8*kept && (kept+NN_SPILL)*32 <= 65536));

constexpr uint32_t sem_records = 0, sem_marks = 1, sem_counts = 2, sem_few = 3, sem_cut = 4, sem_tiles = 5, sem_done = 6, sem_go = 7;

// A tile of marks: every number stands in four rows, for the 32 rows of the block beside each other. The first half of the tile has three
// marks, from the smallest one on, and what is added to a count to know how many groups too many that would be. The second half has the
// two marks around the threshold, and how many too many are above the lower one (none or more), and above the upper one (less than none).
// In the second row of the fourth quantity is a flag: nothing is left to be done with these scores.
constexpr uint32_t quantity(uint32_t half, uint32_t q, uint32_t row) { return half*512+row/16*256+64*q+row%16; }      // a word of the tile
constexpr uint32_t flag_at = quantity(0, 3, 0)+16;

struct Share {
    uint32_t block, from, to, all;                          // the pages from..to-1 of `all`
    uint32_t first, cores;                                  // the leader, and how many cores are in the team
    uint32_t pages() const { return to-from; }
    bool spills() const { return NN_SPILL && pages() > room; }
    bool leads() const { return !from; }
    bool tail() const { return every == 1 && all > best/4; }    // the best eighth or less of the scores of weighted heads
    uint32_t landed() const { return (cores+7)/8; }         // tiles with the records of the team
};

// The blocks of a chunk for which the index chooses, some of them at a time.
class Pass {
    const Chunk& chunk;
    uint32_t begin, end;                                    // blocks
    uint32_t whole, piece;                                  // pages of all of them, and for a core

    void size() {
        const uint32_t rest = chunk.blocks-begin, some = greatest<uint32_t>(1, room*cores/pages(chunk.blocks-1));      // room for so many
        const uint32_t passes = (rest+some-1)/some;
        end = begin+(rest ? (rest+passes-1)/passes : 0), whole = 0;
        for (uint32_t b = begin; b < end; ++b) whole += pages(b);
        piece = begin < end ? greatest((whole+cores-1)/cores, (pages(end-1)+records_most-2)/(records_most-1)) : 1;
    }

public:
    // The first block with a list to make
    static uint32_t first(const Chunk& chunk) {
        uint32_t b = 0;
        while (b < chunk.blocks && !listed(chunk, b)) ++b;
        return b;
    }
    explicit Pass(const Chunk& chunk) : chunk(chunk), begin(first(chunk)) { size(); }
    bool any() const { return begin < end; }
    void next() { begin = end, size(); }

    // Those with the groups that the last row of a block sees, also the one that is not whole
    uint32_t pages(uint32_t block) const { return (chunk.last(block)/every)/32+1; }

    // f(share) for all that a core has, the smaller blocks first. Only the first one can have begun before, and only the last one goes on.
    template <typename F> void shares(uint32_t core, F f) const {
        const uint32_t from = core*piece, to = least(from+piece, whole);
        uint32_t at = 0;
        for (uint32_t b = begin; b < end && at < to; ++b) {
            const uint32_t n = pages(b), first = at/piece;
            if (at+n > from) f(Share{b, greatest(from, at)-at, least(to, at+n)-at, n, first, (at+n-1)/piece-first+1});
            at += n;
        }
    }
};

// What a core has in a pass
struct Mine {
    uint32_t n = 0;
    Share of[shares_most];
    Mine(const Pass& pass, uint32_t core) { pass.shares(core, [&](const Share& share) { of[n++] = share; }); }
    uint32_t before(uint32_t i) const {                     // pages of the shares in front of the i-th
        uint32_t all = 0;
        for (uint32_t j = 0; j < i; ++j) all += of[j].pages();
        return all;
    }
};
}  // namespace lookup
