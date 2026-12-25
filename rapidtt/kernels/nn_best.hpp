#pragma once
// The best words of a row, the best one first, and of equal ones the first: the part of nn_pick.hpp that any RISC-V processor can do.
//
// Numbers stand as keys, integers in the order that the numbers have for the SFPU, by sign and magnitude. In L1 a key is before its word.
#include <algorithm>
#include <cstdint>

namespace pick {
constexpr uint32_t many = NN_K;                         // words of a row
constexpr int32_t least = INT32_MIN;                    // the key of what is no word
constexpr uint32_t pair = 2, list = pair*many;          // integers
constexpr uint32_t slot = (4*list+15)&~15u;             // bytes from one list in L1 to the next: the NoC wants the same place in 16

using Keys = const tt_l1_ptr int32_t*;
inline Keys keys(uint32_t address) { return reinterpret_cast<Keys>(address); }
inline uint32_t bits(int32_t key) { return key ^ (key >> 31 & INT32_MAX); }     // of the number in FP32

// What this processor has written there is in L1, before anybody is told to read it.
inline void settle(const volatile tt_l1_ptr void* last) {
    const uint32_t there = *static_cast<const volatile tt_l1_ptr uint32_t*>(last);
    asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
}

struct Best {
    int32_t key[many];
    uint32_t word[many];

    void clear() {
        for (uint32_t i = 0; i < many; ++i) key[i] = least, word[i] = 0;
    }
    void load(Keys from) {
#pragma GCC unroll 4
        for (uint32_t i = 0; i < many; ++i) key[i] = from[pair*i], word[i] = from[pair*i+1];
    }
    void store(uint32_t to) const {
        const auto at = reinterpret_cast<volatile tt_l1_ptr int32_t*>(to);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < many; ++i) at[pair*i] = key[i], at[pair*i+1] = word[i];
        settle(at+list-1);
    }
    int32_t last() const { return key[many-1]; }        // only a larger key finds a place
    void insert(int32_t k, uint32_t w) {
        uint32_t i = many-1;
        for (; i && key[i-1] < k; --i) key[i] = key[i-1], word[i] = word[i-1];
        key[i] = k, word[i] = w;
    }
    // A list like this one
    void merge(Keys from) {
        for (uint32_t i = 0; i < many && from[pair*i] > last(); ++i) insert(from[pair*i], from[pair*i+1]);
    }
};

// L1 answers late, but to many at a time. Of eight numbers, step integers apart, f(i) gets those that are larger than what `last` returns.
template <uint32_t step, typename Last, typename F>
inline void larger_of_eight(Keys from, Last last, F f) {
    int32_t x[8];
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) x[i] = from[step*i];
    int32_t most = x[0];
#pragma GCC unroll 8
    for (uint32_t i = 1; i < 8; ++i) most = std::max(most, x[i]);
    if (most <= last()) return;
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        if (x[i] > last()) f(i, x[i]);
    }
}

// The largest of eight numbers that stand behind each other
inline int32_t largest(Keys from) {
    int32_t x[8];
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) x[i] = from[i];
#pragma GCC unroll 8
    for (uint32_t i = 1; i < 8; ++i) x[0] = std::max(x[0], x[i]);
    return x[0];
}

// The keys of eight words of row r: number `eight` of the row in tiles that stand behind each other
template <uint32_t rows>
inline Keys eight(Keys tiles, uint32_t r, uint32_t eight) {
    constexpr uint32_t face = 16*(rows < 16 ? rows : 16);
    return tiles+eight/4*32*rows+(r/16*2+eight%4/2)*face+r%16*16+eight%2*8;
}

// Notes the largest of every eight words of row r in the tiles [at, at+count), and returns the largest of these and `high`.
template <uint32_t rows>
inline int32_t note(Keys tiles, uint32_t at, uint32_t count, uint32_t r, volatile tt_l1_ptr int32_t* peaks, int32_t high) {
    for (uint32_t e = 4*at; e < 4*(at+count); ++e) {
        const int32_t x = largest(eight<rows>(tiles, r, e));
        peaks[e] = x;
        high = std::max(high, x);
    }
    return high;
}

// Row r of tiles of keys that stand behind each other. first: the word of the first column
template <uint32_t rows>
inline void scan(Best& best, Keys tiles, uint32_t count, uint32_t r, uint32_t first) {
    constexpr uint32_t face = 16*(rows < 16 ? rows : 16);
    for (uint32_t t = 0; t < count; ++t, tiles += 32*rows) {
#pragma GCC unroll 4
        for (uint32_t c = 0; c < 32; c += 8)
            larger_of_eight<1>(tiles+(r/16*2+c/16)*face+r%16*16+c%16, [&] { return best.last(); },
                               [&](uint32_t i, int32_t key) { best.insert(key, first+32*t+c+i); });
    }
}

// With NN_BAR the keys of all groups of columns stay in L1, and beside them what note() finds, before the last group is there, then the best key of each row, the rows of a NoC behind each
// other. So nobody makes lists of words that do not count (nn_pick_io.hpp).
#ifndef NN_BAR
#define NN_BAR 0
#endif
constexpr uint32_t cb_peaks = 18;
template <uint32_t rows, uint32_t columns> struct Peaks {
    static constexpr uint32_t of_row = (4*columns+7)&~7u, half = (4*(rows/2)+15)&~15u;         // numbers, bytes
    static constexpr uint32_t highs = 4*of_row*rows, lists = highs+2*half, bytes = lists+rows*slot;         // where they stand, and room for the lists that go home
    static uint32_t high(uint32_t row) { return highs+row%2*half+row/2*4; }
};
}  // namespace pick
