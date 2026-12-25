#pragma once
#include "nn_lookup.hpp"

// The program in the middle of a step of nn/lookup.py: the index chooses the groups for the rows that see more than the budget.
//
//   scan    the rows of a run for which it chooses. They look at the same keys, as far as the last of them sees
//   score   of a group for a row: the sum of relu(query key) over the heads, each with its weight if they have some
//   marks   scores with which the others are compared
//   pass    all of this for some of the rows, one pass behind the other: very long sequences have more scores than a core has room for
//
// The first cores, as many as there are pages of keys, are workers. Each of them scores the pages of its part of the scans, and keeps the
// scores. Then the worst score of the best groups is found, for all rows at the same time: all workers count for 16 marks how many scores
// are as large, core r adds that up for row r, and sees between which two marks the wanted score is. The next marks are between those two.
// Core 0 gets the marks of all rows and sends them to all cores. After some rounds the two are as close as the scores are exact.
//
// What is above both marks is chosen, and of the scores in between the first ones. So the workers count again, and core r tells each of
// them where its numbers go in the list of row r, and how many of those in between it may add.
namespace lookup {
constexpr uint32_t best = budget/every;                     // groups for a row
constexpr uint32_t batch = 4, batches = 4;                  // pages of keys that are scored together, and how often there is room for them
constexpr uint32_t marks = 16;
constexpr float absent = -3e38f, lowest = -1e38f;           // the score of a group that a row does not see, and a mark below all others
constexpr uint32_t close = 1 << 11;                         // marks are as close as that in units of the last place: 1/4096 of the score

constexpr uint32_t cb_iq = 0;                               // the queries of all rows: tile shares + block*4 + t
constexpr uint32_t cb_pages = 10;                           // and 11: the pages of a batch that each data movement kernel reads
constexpr uint32_t cb_scores = 3, room = NN_ROOM;           // a tile for a batch and a block of rows: vector 4*row + page
constexpr uint32_t cb_marks = 4;                            // of all rows. The first word says whether these are the last ones
constexpr uint32_t cb_gather = 5, cb_totals = 17;           // core r: the counts of the workers, 64 bytes from each, and their sum
constexpr uint32_t cb_counts = 16, cb_masks = 18;
constexpr uint32_t cb_next = 6;                             // core 0: what the cores r send for all
constexpr uint32_t cb_places = 7, cb_scratch = 8;
constexpr uint32_t sem_counts = 0, sem_decided = 1, sem_round = 2, sem_sizes = 3, sem_placed = 4, sem_places = 5, sem_free = 6;

// In a page of marks those of row r begin here. For the last ones: the lower and the upper mark.
constexpr uint32_t marks_of(uint32_t r) { return 64+64*r; }
// Numbers for worker w of the scan of row r: where its groups go in the list, and how many of those between the marks
constexpr uint32_t places_of(uint32_t r) { return r*((cores+3)/4*16); }

// Whole rows for each card, sometimes with a quarter of the keys to score for everyone first. A single very long row instead has its
// pages on consecutive cards. In that case all workers are busy, there is only one pass, and cards exchange counts in every round.
struct Division {
    uint32_t card = 0, begin = 0, end, skip = 0, pages = 0, quarters = 0;
    bool across = false;
    uint32_t first(uint32_t rows, uint32_t c) const { return rows*c/NN_CARDS; }

    explicit Division(const Rows& r) : end(r.n) {
#if NN_ACROSS
        card = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(1));
        if (r.n == 1) {
            const uint32_t all = ((r.position(0)+1)/every+31)/32;
            if (all < NN_DIVIDE) return;
            skip = first(all, card), pages = first(all, card+1)-skip;
        } else {
            // A run shares one read of the keys. On long drafts the rounds of counting
            // for all its rows cost more than exchanging the lists, even with that read.
            if (!r.first(r.n-1) && (r.n < 4 || r.position(0)+1 < 32*NN_DIVIDE)) return;
            begin = first(r.n, card), end = first(r.n, card+1);
#if NN_QUARTERS
            if (r.n == 4 && !r.first(3) && r.position(0)+1 >= 131072 && r.position(3) < cores*16*batch*32)
                quarters = (r.position(3)+32)/32;
#endif
        }
        across = true;
#endif
    }
};

// A worker has up to sixteen batches. Rotate the short quarters among the cards.
struct Quarter {
    uint32_t first, end, tiles;
    Quarter(uint32_t w, uint32_t card, uint32_t pages) {
        const uint32_t i = (w+card)%4, mine = (w+1)*pages/cores-w*pages/cores;
        tiles = (mine+batch-1)/batch;
        first = i*tiles/4, end = (i+1)*tiles/4;
    }
};

struct Scan {
    uint8_t first, count;           // rows
    uint32_t pages, before;         // before: pages of the scans in front of it
};

// Those of a pass
struct Scans {
    uint32_t n = 0, rows = 0, pages = 0, workers, end;      // end: the first row of the next pass
    const Division& division;
    Scan scan[most];
    uint8_t of[most];               // the scan of a row

    // From row `begin` on as many rows as there is room for their scores. One finds room in any case.
    Scans(const Rows& r, uint32_t begin, const Division& d) : division(d) {
        uint32_t wide = 1;                                  // blocks of queries for a scan
        for (end = begin; end < d.end; ++end) {
            if (!chosen(r.position(end))) continue;
            const bool more = n && r.first(end) == r.first(scan[n-1].first);
            const uint32_t before = more ? scan[n-1].before : pages;
            const uint32_t length = d.quarters ? d.quarters : d.pages ? d.pages : (groups(r, end)+31)/32;
            const uint32_t blocks = more ? end/iq_rows-scan[n-1].first/iq_rows+1 : 1;
            if (rows && tiles(before+length, greatest(wide, blocks)) > room) break;
            if (!more) scan[n++] = {uint8_t(end), 0, 0, before};
            ++scan[n-1].count, scan[n-1].pages = length, of[end] = n-1, ++rows;
            pages = before+length, wide = greatest(wide, blocks);
        }
        workers = least(pages, cores);
    }

    static uint32_t groups(const Rows& r, uint32_t i) { return (r.position(i)+1)/every; }

    // Tiles of scores that a worker has at most. For that, nn/lookup.py does the same calculation. A batch has pages of one scan, and none
    // of these is shorter than the budget.
    static constexpr uint32_t tiles(uint32_t pages, uint32_t blocks) {
        const uint32_t mine = (pages+cores-1)/cores, parts = 2+mine/(best/32+1);
        return blocks*((mine+3*parts)/batch+1);
    }

    // Worker w has the pages w*pages/workers.. of all scans, one behind the other: f(scan, from, to) with the pages of each of them.
    template <typename F> void parts(uint32_t w, F f) const {
        const uint32_t from = w*pages/workers, to = (w+1)*pages/workers;
        for (uint32_t i = 0; i < n; ++i) {
            const Scan& s = scan[i];
            const uint32_t a = greatest(from, s.before), b = least(to, s.before+s.pages);
            if (a < b) f(s, division.skip+a-s.before, division.skip+b-s.before);
        }
    }
    // Only for the keys and products. With quarters, leave holes in the scores for the batches that the other cards make.
    template <typename F> void keys(uint32_t w, F f) const {
        if (division.quarters) {
            const Quarter q(w, division.card, pages);
            const uint32_t from = w*pages/cores;
            f(Scan{0, 4, pages, 0}, from+batch*q.first, least((w+1)*pages/cores, from+batch*q.end), q.first, q.tiles-q.end);
        } else parts(w, [&](const Scan& s, uint32_t a, uint32_t b) { f(s, a, b, 0, 0); });
    }
    uint32_t worker(uint32_t page) const { return ((page+1)*workers-1)/pages; }
    uint32_t first_worker(const Scan& s) const { return worker(s.before); }
    uint32_t workers_of(const Scan& s) const { return worker(s.before+s.pages-1)-first_worker(s)+1; }

    // Whether row r gets its groups in this pass. Then core r adds up for it.
    bool has(const Rows& rows, uint32_t begin, uint32_t r) const { return r >= begin && r < end && chosen(rows.position(r)); }
};

// f(b) for the blocks of queries in which a scan has rows
template <typename F> inline void each_block(const Scan& s, F f) {
    for (uint32_t b = s.first/iq_rows; b*iq_rows < uint32_t(s.first+s.count); ++b) f(b);
}
inline bool has(const Scan& s, uint32_t row) { return row >= s.first && row < uint32_t(s.first+s.count); }
}  // namespace lookup
