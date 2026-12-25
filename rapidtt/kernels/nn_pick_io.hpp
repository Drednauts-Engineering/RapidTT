#pragma once
// The best words of every row, from what each core has found (nn_pick.hpp). A row is at home on one core, which gets a list for it from all
// cores, best first, and writes the best of them to its page of the result, for nn_pick_all.cpp. If it is one word on one card, it writes
// only the word: that is the end.
#include "nn_io.hpp"
#include "mcast.hpp"  // one: the root, on each NoC
#include "nn_best.hpp"
#include "nn_dense.hpp"

namespace pick {
constexpr uint32_t rows = NN_LINES, homes = NN_HOMES; // row r is at home on core r%homes
constexpr uint32_t bytes = 4*list, page = (bytes+63)&~63u;
constexpr uint32_t cb_room = 17, cb_lists = 18;         // the first one at home: a slot for each core, for each of its rows
constexpr uint32_t groups = (dense::columns+dense::width-1)/dense::width, rest = dense::columns-(groups-1)*dense::width;

// The rows go home, one half over each NoC.
inline void send(uint32_t self, uint32_t room, uint32_t count) {
    uint64_t core[rows/2];
    uint32_t from[rows/2], to[rows/2];
    for (uint32_t i = 0; i < rows/2; ++i) {
        const uint32_t row = 2*i+noc_index;
        core[i] = nn::at(row%homes, 0);
        to[i] = room+slot*(row/homes*NN_BUSY+self);
    }
    // The group before the last one is in the first tile, the last one behind it. Of equal ones the earlier.
    const uint32_t found = get_read_ptr(dense::cb_y);
#if NN_K == 1
    cb_wait_front(dense::cb_y, groups > 1 ? 2 : 1);
    invalidate_l1_cache();
    nn::mark(9);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < rows/2; ++i) {
        from[i] = found+64*(2*i+noc_index);
        if (groups > 1) from[i] += (keys(from[i])[16*rows] > keys(from[i])[0])*64*rows;
    }
    for (uint32_t i = 0; i < rows/2; ++i) noc_async_write_one_packet(from[i], core[i]+to[i], bytes);
#else
    const uint32_t lists = get_write_ptr(cb_lists), card = NN_CARDS == 1 ? 0 : *nn::words(get_common_arg_val<uint32_t>(0));
    const uint32_t first = card*NN_WORDS+32*(self*dense::each+dense::columns-rest);
    cb_wait_front(dense::cb_y, rest);
    invalidate_l1_cache();
    nn::mark(9);
    for (uint32_t i = 0; i < rows/2; ++i) {
        const uint32_t row = 2*i+noc_index, from = lists+slot*row;
        Best best;
        if (groups > 1) best.load(keys(from));
        else best.clear();
        scan<rows>(best, keys(found), rest, row, first);
        best.store(from);
        noc_async_write_one_packet(from, core[i]+to[i], bytes);
    }
#endif
    noc_async_write_barrier();                          // L1 can take an increment before the write that was sent ahead of it
    nn::mark(10);
    for (uint32_t i = 0; i < rows/2; ++i) noc_semaphore_inc(core[i]+count, 1);
}

// from: the slots of a row
inline void choose(uint32_t row, uint32_t from, uint32_t to, uint32_t result) {
    constexpr uint32_t step = slot/4;
    const Keys slots = keys(from);
    Best best;
    best.clear();
    uint32_t i = 0;
    for (; i+8 <= NN_BUSY; i += 8)
        larger_of_eight<step>(slots+step*i, [&] { return best.last(); }, [&](uint32_t k, int32_t) { best.merge(slots+step*(i+k)); });
    for (; i < NN_BUSY; ++i) best.merge(slots+step*i);
#ifdef NN_GAP
    // The draft reads two ranges. Only the winners need the original token numbers.
    for (uint32_t i = 0; i < NN_K; ++i) if (best.word[i] >= NN_PREFIX) best.word[i] += NN_GAP;
#endif
    if (NN_K == 1 && NN_CARDS == 1) nn::words(to)[0] = best.word[0], settle(nn::words(to));
    else best.store(to);
    noc_async_write(to, nn::page(result, page, row), NN_K == 1 && NN_CARDS == 1 ? 4 : bytes);
}

#ifndef NN_LATE
#define NN_LATE 0
#endif
#if NN_BAR
// Of the 600 words and more of a core nearly always none is among those that count, and to make a list of its best ones for every row takes a core as long as the products do. So first all cores
// tell the root the key of their best word of each row, and it tells them how large a key has to be: that of a logit which is NN_REACH less than the largest one of this card. Then every core looks
// for larger ones, only in the eights of words that have some, and sends these home, NN_K at most. Each NoC has every other row.
//
// On a card that has no good words thousands are not much worse than its first one: to look for the best 64 of these took 47 us for one row, and 108 for 32 (measured, Qwen4 on two cards). But if
// NN_K cores have a word above some key, no word below that one is among the NN_K best. So the root also counts the best words of the cores in steps of an eighth of the reach or less.
//
// The room is at the same place on all cores: what the root says to the rows of a NoC, a packet with its stamp in each of the four streams of L1 (nn_dense_input.hpp), then at the root the best
// keys of all cores, and at home the lists.
constexpr uint32_t half = rows/2, bars = 64+64, all_bars = 2*bars;
using Mine = Peaks<rows, dense::columns>;
constexpr uint32_t behind = all_bars+2*NN_BUSY*Mine::half;                                      // where the lists begin

inline uint32_t live() {                                // the rows that the step has, if there is a table that says so
    const uint32_t table = get_common_arg_val<uint32_t>(NN_COMMONS-2);
    return table ? *nn::words(table) : rows;
}

// The key of what is NN_REACH less, and larger ones are not
inline int32_t bar(int32_t best) {
    if (best == least) return least;
    const uint32_t x = __builtin_bit_cast(uint32_t, __builtin_bit_cast(float, bits(best))-__builtin_bit_cast(float, uint32_t(NN_BAR)));
    return static_cast<int32_t>(x ^ (static_cast<int32_t>(x) >> 31 & INT32_MAX))-1;
}

// The larger one of this key and of one that NN_K of the cores have a word above. best: the largest of the keys, one of every core
inline int32_t higher(int32_t under, int32_t best, Keys from, uint32_t step) {
    if (NN_BUSY < many || best == least) return under;
    const uint32_t range = static_cast<uint32_t>(best)-static_cast<uint32_t>(under), shift = range < 16 ? 0 : 28-__builtin_clz(range);      // 8 to 16 steps
    uint32_t count[17] = {};
    for (uint32_t c = 0; c < NN_BUSY; ++c) {
        const int32_t x = from[c*step];
        if (x > under) ++count[(static_cast<uint32_t>(x)-static_cast<uint32_t>(under)) >> shift];
    }
    for (uint32_t i = 17, all = 0; i--;)
        if ((all += count[i]) >= many) return i ? static_cast<int32_t>(static_cast<uint32_t>(under)+(i << shift)-1) : under;
    return under;
}

inline void finish(uint32_t self, uint32_t result) {
    const uint32_t room = get_write_ptr(cb_room), told = get_semaphore(2+noc_index), count = get_semaphore(4), n = live(), mine = n > noc_index ? (n-noc_index+1)/2 : 0;
    const uint32_t said = room+bars*noc_index, stand = room+all_bars+NN_BUSY*Mine::half*noc_index;
    const auto stamp = nn::words(said+64);
    const uint32_t peaks = get_write_ptr(cb_peaks), tiles = get_read_ptr(dense::cb_y);
    if (NN_COMPUTES) {
        stamp[0] = stamp[4] = stamp[8] = stamp[12] = 0;
        cb_wait_front(dense::cb_y, dense::columns);
        invalidate_l1_cache();
        nn::mark(9);
        for (uint32_t i = 0; i < mine; ++i) {
            const uint32_t row = 2*i+noc_index;
            const auto of = reinterpret_cast<volatile tt_l1_ptr int32_t*>(peaks)+Mine::of_row*row, high = reinterpret_cast<volatile tt_l1_ptr int32_t*>(peaks+Mine::high(row));
            *high = note<rows>(keys(tiles), dense::columns-rest, rest, row, of, groups > 1 ? *high : least);
            for (uint32_t e = 4*dense::columns; e < Mine::of_row; ++e) of[e] = least;
            settle(high);
        }
        nn::settle(stamp+12);
        if (mine) noc_async_write_one_packet(peaks+Mine::high(noc_index), nn::at(NN_ROOT, stand+self*Mine::half), Mine::half);
        nn::tell(NN_ROOT, told);
    }
    if (self == NN_ROOT) {
        nn::until(nn::words(told), NN_BUSY);
        int32_t best[half];
        for (uint32_t i = 0; i < half; ++i) best[i] = least;
        for (uint32_t c = 0; c < NN_BUSY; ++c) {
            const Keys from = keys(stand+c*Mine::half);
            for (uint32_t i = 0; i < mine; i += 4) {
                const int32_t x[4] = {from[i], from[i+1], from[i+2], from[i+3]};
#pragma GCC unroll 4
                for (uint32_t k = 0; k < 4; ++k) best[i+k] = std::max(best[i+k], x[k]);
            }
        }
        if (NN_LATE) {                                  // the other cards say how good theirs are before anybody looks for words (near.py)
            const uint32_t to = ((room+behind+63)&~63u)+32*rows*noc_index;
            for (uint32_t i = 0; i < half; ++i) nn::words(to+64*i)[0] = i < mine ? best[i] : least, nn::words(to+64*i)[1] = 0;
            settle(nn::words(to+64*(half-1))+1);
            for (uint32_t i = 0; i < half; ++i) noc_async_write_one_packet(to+64*i, nn::page(result, 64, 2*i+noc_index), 8);
            return;
        }
        for (uint32_t i = 0; i < mine; ++i) nn::words(said)[i] = higher(bar(best[i]), best[i], keys(stand)+i, Mine::half/4);
        stamp[0] = stamp[4] = stamp[8] = stamp[12] = 1;
        nn::settle(stamp+12);
        mcast::write(said, nn::over(0, NN_LAST, said), bars, NN_LAST+1-(NN_ROOT <= NN_LAST));
    }
    if (NN_LATE) return;
    if (NN_COMPUTES) {
        do invalidate_l1_cache();
        while (!(stamp[0] && stamp[4] && stamp[8] && stamp[12]));
        nn::mark(10);
        const uint32_t card = NN_CARDS == 1 ? 0 : *nn::words(get_common_arg_val<uint32_t>(0)), first = card*NN_WORDS+32*self*dense::each;
        for (uint32_t i = 0; i < mine; ++i) {
            const uint32_t row = 2*i+noc_index, from = peaks+Mine::lists+slot*row;
            const int32_t under = keys(said)[i];
            const Keys of = keys(peaks)+Mine::of_row*row;
            Best best;
            best.clear();
            uint32_t found = 0;
            const auto last = [&] { return std::max(best.last(), under); };
            for (uint32_t e = 0; e < Mine::of_row; e += 8)
                larger_of_eight<1>(of+e, last, [&](uint32_t k, int32_t) {
                    larger_of_eight<1>(eight<rows>(keys(tiles), row, e+k), last, [&](uint32_t w, int32_t key) {
                        best.insert(key, first+8*(e+k)+w);
                        found += found < many;
                    });
                });
            best.store(from);
            noc_async_write_one_packet(from, nn::at(row%homes, room+behind+slot*(row/homes*NN_BUSY+self)), std::min(slot, (8*(found+1)+15)&~15u));        // the first `least` is the end
        }
        noc_async_write_barrier();                      // L1 can take an increment before the write that was sent ahead of it
        for (uint32_t i = 0; i < mine; ++i) nn::raise((2*i+noc_index)%homes, count);
    }
    if (noc_index || self >= homes) return;
    const uint32_t here = (rows-self+homes-1)/homes;
    uint32_t to = (room+behind+slot*here*NN_BUSY+63)&~63u, some = 0;                            // as far behind a multiple of 64 as in GDDR
    for (uint32_t k = 0; k < here; ++k) some += self+k*homes < n;
    nn::until(nn::words(count), some*NN_BUSY);
    invalidate_l1_cache();
    nn::mark(11);
    for (uint32_t k = 0; k < here; ++k, to += page) {
        if (k < some) {
            choose(self+k*homes, room+behind+slot*k*NN_BUSY, to, result);
            continue;
        }
        Best none;                                      // a row that the step does not have
        none.clear();
        none.store(to);
        noc_async_write(to, nn::page(result, page, self+k*homes), bytes);
    }
    nn::mark(12);
}
#else
inline void finish(uint32_t self, uint32_t result) {
    const uint32_t room = get_write_ptr(cb_room), count = get_semaphore(2);
    if (NN_COMPUTES) send(self, room, count);
    if (noc_index || self >= homes) return;
    const uint32_t mine = (rows-self+homes-1)/homes;
    uint32_t to = (room+slot*mine*NN_BUSY+63)&~63u;     // as far behind a multiple of 64 as in GDDR
    nn::until(nn::words(count), mine*NN_BUSY);
    invalidate_l1_cache();
    nn::mark(11);
    for (uint32_t k = 0; k < mine; ++k, to += page) choose(self+k*homes, room+slot*k*NN_BUSY, to, result);
    nn::mark(12);
}
#endif
}  // namespace pick
