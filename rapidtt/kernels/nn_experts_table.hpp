#pragma once
// The first program of a chunk of the experts (nn/moe.py): from the choices of all rows (nn_route_chunk.hpp) pairs of a row and an expert, for
// the experts that are on this card as a whole or in part. The pairs are numbered in the order of the experts, and for each expert in the
// order of the rows. The chunk can have several parts with NN_PART rows each: here they are one behind the other, and all but the last one are full.
// Core number t (nn_experts_spread.hpp) has `mine` rows from t*mine on. All cores tell each other how many rows of theirs
// take each expert. So each knows the numbers of its pairs, and nobody has to collect them. Tables in L1 (nn_experts_pages.hpp) say everything:
//
//   pairs      pages of 32 pairs of one expert, [row, weight in FP32]. Behind the pairs of an expert the last page has anything
//   lines      a page for every row: the numbers of its pairs, in the order of the experts. NONE behind them, and in a row that is not
//              there
//   list       of what there is to compute (nn_experts_blocks.hpp). The last core makes it, while the others write pairs
//   counts     in one page of the GDDR, for each expert: its first page of pairs, how many it has, the number of the first one, and how many rows
//              take it, on whatever card it is. For whoever wants to know what the experts will have to do
//
// Those experts that live in the RAM of the host begin to come as soon as the counts are there (nn_carry.hpp): the last core calls them, and asks where they
// will be. So a chunk whose router reads something that is there early can have its tables early, too.
//
// The number of a pair counts only real ones. It is the place of what the expert gives for it. The shared expert, which all rows take,
// comes last: it has a pair for every row of a part of the chunk, 1/n on each of n cards. Those of rows that are not there weigh nothing.
//
// Most rows of a text take the same few experts, and other texts take others. So however whole experts are divided among the cards, one card
// often has much more to do than the rest. Therefore two cards have the last `twice` experts, and when all rows have chosen, the one of them
// that has less to do so far takes an expert, those with the most pages first: deal(). All cards know the choices of all rows, so they agree.
#include <cstdint>
#include "nn_experts_spread.hpp"
namespace table {
constexpr uint32_t rows = 32;                                           // pairs of a page
constexpr uint32_t workers = NN_WORKERS, mine = NN_ROWS/workers, half = mine/2;          // cores, rows of each, and of each of its movers
constexpr uint32_t planner = NN_ALL-1;                                  // the core that makes the list
constexpr uint32_t experts = NN_EXPERTS, chosen = NN_CHOSEN;
constexpr uint32_t none = 0xffffffff, words = experts/4, processors = 5;                // words: of the counts of a core, a byte for each expert
constexpr uint32_t twice = NN_TWICE, cards = NN_CARDS, single = experts-twice;     // experts, and between how many cards they are divided
static_assert(experts % 32 == 0 && chosen < 16 && workers < NN_ALL && mine % 32 == 0 && mine < 256);
static_assert(!twice || (twice <= 256 && cards > 1));

// The common arguments of the movers. ROWS: the table of the last part of the chunk (nn/rows.py). From BOX to STAGE they are for experts from RAM, or 0:
// where the posts go, the layer, where the answers are told, and where they are. From CHOICES on: what has been chosen for each part
enum : uint32_t { ROWS, PLACES, PAIRS, LINES, LIST, COUNTS, BOX, LAYER, LATE, STAGE, CHOICES };
constexpr uint32_t part = NN_PART, parts = NN_ROWS/part;

constexpr uint32_t pair_page = 8*rows, line_page = 64;                  // bytes
constexpr uint32_t choice_bytes = NN_CHOICE, ids_at = 4*chosen, gate_at = ids_at+(chosen+1)/2*4;       // as in nn_route_chunk.hpp
// The choices of a part are those of the cards behind each other. Each has pages for its `own` rows, and the last one can be full in part.
constexpr uint32_t together = 4096/choice_bytes, own = NN_OWN, own_pages = (own+together-1)/together;
constexpr uint32_t cb_choices = 0, cb_counts = 1, cb_places = 2, cb_next = 3, cb_out = 4;

// Semaphores: how many cores have sent their counts. Then what the movers of a core tell each other: choices and places are here, the second one
// has counted its rows, and the counts of all rows of the core are ready.
enum : uint32_t { ARRIVED, HERE, COUNTED, READY };

// In cb_counts: the counts of all cores, those of the rows that the first mover has, and those of the other. Then for each processor
// [done, pages, pairs, added], when it has added up the counts of some of the experts, and how many pages and pairs they have.
constexpr uint32_t halves_at = workers*experts, said_at = halves_at+2*experts, counts_bytes = said_at+16*processors;
using word = volatile uint32_t;

// Four counts are added up in a word as long as none of them can reach 256. Then they get 16 bits.
inline void add(const word* from, uint32_t first, uint32_t last, uint32_t& even, uint32_t& odd) {
    constexpr uint32_t most = 255/mine, fold = most < 7 ? most : 7;
    for (uint32_t u = first; u < last;) {
        uint32_t sum = 0;
        if (last-u >= fold) {
            uint32_t x[fold];                           // L1 answers late, but to many at a time
#pragma GCC unroll 7
            for (uint32_t i = 0; i < fold; ++i) x[i] = from[(u+i)*words];
#pragma GCC unroll 7
            for (uint32_t i = 0; i < fold; ++i) sum += x[i];
            u += fold;
        } else {
            sum = from[u++*words];
        }
        even += sum & 0x00ff00ff;
        odd += sum >> 8 & 0x00ff00ff;
    }
}

constexpr uint32_t first_word(uint32_t processor) { return processor*words/processors; }

// The part of a processor. f(expert, pairs of it in the rows of the cores before t, all its pairs)
template <typename F>
__attribute__((always_inline)) inline void for_counts(uint32_t counts, uint32_t t, uint32_t processor, F f) {
    for (uint32_t w = first_word(processor); w < first_word(processor+1); ++w) {
        const auto from = reinterpret_cast<const word*>(counts)+w;
        uint32_t even = 0, odd = 0;
        add(from, 0, t, even, odd);
        const uint32_t even_before = even, odd_before = odd;
        add(from, t, workers, even, odd);
        f(4*w, even_before & 0xffff, even & 0xffff);
        f(4*w+1, odd_before & 0xffff, odd & 0xffff);
        f(4*w+2, even_before >> 16, even >> 16);
        f(4*w+3, odd_before >> 16, odd >> 16);
    }
}

// Tells the other processors of the core that all is in L1 that this one has written. last: where it has written last
inline void raise(word* flag, const word* last) {
    const uint32_t there = *last;
    asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
    *flag = 1;
}
inline void until(const word* flag) {
    do invalidate_l1_cache();
    while (!*flag);
}

inline void say(uint32_t counts, uint32_t processor, uint32_t pages, uint32_t pairs, const word* last) {
    const auto to = reinterpret_cast<word*>(counts+said_at)+4*processor;
    to[1] = pages;
    to[2] = pairs;
    const uint32_t there = *last+to[2];                 // all of it is in L1 now
    asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
    to[0] = 1;
}

inline uint32_t pages_for(uint32_t pairs) { return (pairs+rows-1)/rows; }

// Who takes the experts that two cards have: the third word of each in `next` becomes 1 if this one does. The second one is how many pairs it has.
// Returns where it has written last.
__attribute__((noinline)) inline const word* deal(uint32_t places, uint32_t next) {         // its arrays only take the stack of who calls it
    constexpr uint32_t longest = NN_ROWS/rows, others = cards > 1 ? cards-1 : 1, some = twice ? twice : 1;
    const uint32_t card = reinterpret_cast<const word*>(places)[2*(experts+NN_SHARED)];
    const auto to = reinterpret_cast<word*>(next);
    uint32_t load[cards] = {};
    for (uint32_t e = 0; e < single; ++e) load[e % cards] += pages_for(to[4*e+1]);
    uint16_t begin[longest+2] = {}, pages[some];        // begin: for each number of pages, how many experts have more
    uint8_t order[some];
    for (uint32_t i = 0; i < twice; ++i) {
        pages[i] = pages_for(to[4*(single+i)+1]);
        ++begin[longest-pages[i]+1];
    }
    for (uint32_t k = 1; k < longest+2; ++k) begin[k] += begin[k-1];
    for (uint32_t i = 0; i < twice; ++i) order[begin[longest-pages[i]]++] = i;
    word* last = to;
    for (uint32_t i = 0; i < twice; ++i) {
        const uint32_t e = single+order[i], a = e % cards, b = (e+1+e/cards % others) % cards, who = load[b] < load[a] ? b : a;     // moe.py: Whole.homes
        load[who] += pages[order[i]];
        last = to+4*e+2;
        *last = who == card;
    }
    return last;
}

// for_counts() with one more word for f: if this card computes the expert
template <typename F>
__attribute__((always_inline)) inline void for_all(uint32_t counts, uint32_t places, uint32_t next, uint32_t t, uint32_t processor, F f) {
    const auto place = reinterpret_cast<const word*>(places);
    if constexpr (!twice) {
        for_counts(counts, t, processor, [&](uint32_t e, uint32_t before, uint32_t all) __attribute__((always_inline)) { f(e, before, all, place[2*e+1]); });
    } else {                                            // first all counts are added up, for they decide it
        const auto to = reinterpret_cast<word*>(next), added = reinterpret_cast<word*>(counts+said_at)+3;
        for_counts(counts, t, processor, [&](uint32_t e, uint32_t before, uint32_t all) __attribute__((always_inline)) {
            to[4*e] = before;
            to[4*e+1] = all;
        });
        const word* last = to+16*first_word(processor+1)-3;
        if (processor == 0) {
            for (uint32_t p = 1; p < processors; ++p) until(added+4*p);
            last = deal(places, next);
        }
        raise(added+4*processor, last);
        until(added);
        for (uint32_t e = 4*first_word(processor); e < 4*first_word(processor+1); ++e) {
            const uint32_t before = to[4*e], all = to[4*e+1], here = e < single ? place[2*e+1] : to[4*e+2];
            f(e, before, all, here);
        }
    }
}

// For each expert, for both movers of core t: where its next pair goes, counted in places of the pages, and its number. Both begin at 0 for the
// first expert of each processor.
inline void number(uint32_t counts, uint32_t places, uint32_t next, uint32_t t, uint32_t processor) {
    const auto before_us = reinterpret_cast<const volatile uint8_t*>(counts+halves_at);
    const auto to = reinterpret_cast<word*>(next);
    uint32_t pages = 0, pairs = 0;
    for_all(counts, places, next, t, processor, [&](uint32_t e, uint32_t before, uint32_t all, uint32_t here) __attribute__((always_inline)) {
        const uint32_t first = before_us[e], slot = rows*pages+before, n = pairs+before;
        to[4*e] = here ? slot : none;                   // another card has it
        to[4*e+1] = n;
        to[4*e+2] = here ? slot+first : none;
        to[4*e+3] = n+first;
        if (here) pages += pages_for(all), pairs += all;
    });
    say(counts, processor, pages, pairs, to+16*first_word(processor+1)-1);
}

// For the list: the first page of each expert, its pairs, the number of the first one, counted in the same way, and all rows that take it
inline void collect(uint32_t counts, uint32_t places, uint32_t next, uint32_t processor) {
    const auto to = reinterpret_cast<word*>(next);
    uint32_t pages = 0, pairs = 0;
    for_all(counts, places, next, 0, processor, [&](uint32_t e, uint32_t, uint32_t all, uint32_t here) __attribute__((always_inline)) {
        const uint32_t n = here ? all : 0;
        to[4*e] = pages;
        to[4*e+1] = n;
        to[4*e+2] = pairs;
        to[4*e+3] = all;
        pages += pages_for(n);
        pairs += n;
    });
    say(counts, processor, pages, pairs, to+16*first_word(processor+1)-1);
}
}  // namespace table
