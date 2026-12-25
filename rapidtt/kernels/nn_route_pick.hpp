#pragma once
// The choices of the movers of a router
namespace route {
constexpr uint32_t face_rows = rows == 8 ? 8 : 16, tile_words = rows*32;
// Row r, column c of a tile in FP32. 16 columns stand behind each other.
constexpr uint32_t word_of(uint32_t r, uint32_t c) { return (2*(r/face_rows)+c/16)*face_rows*16+(r % face_rows)*16+c % 16; }

// Keys are integers in the order of the numbers, whose last 5 bits are left out. Instead a key ends with who has the number, counted
// backwards: of equal ones the first is the largest.
constexpr int32_t named(int32_t key, uint32_t who) { return (key & ~31) | (31-who); }
constexpr uint32_t who(int32_t key) { return 31-(key & 31); }
inline int32_t key_of(uint32_t x) {                     // -0 is 0
    const int32_t sign = static_cast<int32_t>(x) >> 31;
    return static_cast<int32_t>((x & 0x7fffffff) ^ sign)-sign;
}

// The largest of the keys that it is given, the largest first. All indices are constants, so they stay in registers, and two of them are put in order by two instructions
// (min, max) without a jump. So keys come eight at a time: they are sorted, and merged with those that are there.
struct Best {
    int32_t key[chosen];

#define NN_INLINE __attribute__((always_inline))
    NN_INLINE Best() {
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) key[k] = INT32_MIN;
    }
    static NN_INLINE void order(int32_t& a, int32_t& b) {
        const int32_t high = a > b ? a : b, low = a > b ? b : a;
        a = high;
        b = low;
    }
    static NN_INLINE void sort(int32_t* x) {            // eight of them
        order(x[0], x[2]), order(x[1], x[3]), order(x[4], x[6]), order(x[5], x[7]);
        order(x[0], x[4]), order(x[1], x[5]), order(x[2], x[6]), order(x[3], x[7]);
        order(x[0], x[1]), order(x[2], x[3]), order(x[4], x[5]), order(x[6], x[7]);
        order(x[2], x[4]), order(x[3], x[5]);
        order(x[1], x[4]), order(x[3], x[6]);
        order(x[1], x[2]), order(x[3], x[4]), order(x[5], x[6]);
    }
    // The last n keys but `behind` first fall and then rise (a bitonic sequence): sort them.
    template <uint32_t behind, uint32_t n>
    NN_INLINE void merge() {
        if constexpr (n > 1) {
            constexpr uint32_t half = 1u << (31-__builtin_clz(n-1)), last = chosen-1-behind;
#pragma GCC unroll 16
            for (uint32_t i = 0; i < n-half; ++i) order(key[last-half-i], key[last-i]);
            merge<behind, half>();
            merge<behind+half, n-half>();
        }
    }
    // n more, the largest first
    template <uint32_t n>
    NN_INLINE void join(const int32_t* x) {
        static_assert(n <= chosen);
#pragma GCC unroll 16
        for (uint32_t i = 0; i < n; ++i) key[chosen-1-i] = key[chosen-1-i] > x[i] ? key[chosen-1-i] : x[i];
        merge<0, chosen>();
    }
    // Eight more
    NN_INLINE void take8(int32_t* x) {
        if constexpr (chosen >= 8) {
            sort(x);
            join<8>(x);
        } else {
#pragma GCC unroll 8
            for (uint32_t i = 0; i < 8; ++i) take(x[i]);
        }
    }
    // The scores of the experts first..first+7 of a row
    NN_INLINE void take8(const nn::word* scores, uint32_t r, uint32_t first) {
        const auto from = scores+word_of(r, first);     // L1 answers late, but to many at a time
        int32_t x[8] = {int32_t(from[0]), int32_t(from[1]), int32_t(from[2]), int32_t(from[3]), int32_t(from[4]), int32_t(from[5]), int32_t(from[6]), int32_t(from[7])};
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) x[i] = named(key_of(x[i]), first+i);
        take8(x);
    }
    template <uint32_t k = chosen-1>
    NN_INLINE void rise() {
        if constexpr (k > 0) {
            if (key[k] > key[k-1]) {
                const int32_t x = key[k];
                key[k] = key[k-1];
                key[k-1] = x;
                rise<k-1>();
            }
        }
    }
    // One more. false: it is not larger than any that is there
    NN_INLINE bool take(int32_t x) {
        if (x <= key[chosen-1]) return false;
        key[chosen-1] = x;
        rise();
        return true;
    }
    NN_INLINE void give(const nn::word* values, uint32_t r, uint32_t first, nn::word* offer) const {
        uint32_t value[chosen];                         // L1 answers late, but to many at a time
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) value[k] = values[word_of(r, who(key[k]))];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) {
            offer[3*k] = key[k];
            offer[3*k+1] = value[k];
            offer[3*k+2] = first+who(key[k]);
        }
    }
#undef NN_INLINE
};

// What a core offers a row: [key, value, number] of the best of its 32 experts. scores, values: tiles
inline void pick(const nn::word* scores, const nn::word* values, uint32_t r, uint32_t first, nn::word* offer) {
    Best best;
#pragma GCC unroll 4
    for (uint32_t c = 0; c < 32; c += 8) best.take8(scores, r, c);
    best.give(values, r, first, offer);
}

// The same for the row of a step that has only one, by two processors of a core at once: each has half of the experts. half: which. The second one leaves its keys at `there` and sets
// the word `ready`, which was 0. The first one makes the offer.
template <uint32_t half>
inline void pick_together(const nn::word* scores, const nn::word* values, uint32_t first, nn::word* there, nn::word* ready, nn::word* offer) {
    Best best;
    best.take8(scores, 0, 16*half);
    best.take8(scores, 0, 16*half+8);
    if constexpr (half) {
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) there[k] = best.key[k];
        nn::settle(there+chosen-1);
        *ready = 1;
        nn::settle(ready);
    } else {
        nn::until(ready, 1);
        int32_t x[chosen];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < chosen; ++k) x[k] = there[k];
        best.join<chosen>(x);
        best.give(values, 0, first, offer);
    }
}

// The choice of a row, [value, number], from the offers of all columns. Each has the best of its experts first.
inline void choose(const nn::word* offers, nn::word* choice) {
    static_assert(columns <= 32);
#ifdef NN_FUSED
    // Eight columns fit in registers. Merge their sorted offers: after each choice only one of their heads changes.
    int32_t head[columns];
    uint8_t taken[columns] = {};
#pragma GCC unroll 8
    for (uint32_t c = 0; c < columns; ++c) head[c] = named(offers[c*offer], c);
    for (uint32_t k = 0; k < chosen; ++k) {
        int32_t best = head[0];
#pragma GCC unroll 8
        for (uint32_t i = 1; i < columns; ++i) best = head[i] > best ? head[i] : best;
        const uint32_t c = who(best), from = c*offer+3*taken[c]++;
        const uint32_t value = offers[from+1], expert = offers[from+2];
        if (k+1 < chosen) {
            const int32_t next = named(offers[from+3], c);
#pragma GCC unroll 8
            for (uint32_t i = 0; i < columns; ++i) if (i == c) head[i] = next;
        }
        choice[2*k] = value;
        choice[2*k+1] = expert;
    }
#else
    // First the best one of each column. Of those that are left only their columns can have more, and few have.
    Best best;
#pragma GCC unroll 4
    for (uint32_t c = 0; c < columns; c += 8) {
        int32_t x[8];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) x[i] = c+i < columns ? offers[(c+i)*offer] : 0;
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) x[i] = c+i < columns ? named(x[i], c+i) : INT32_MIN;
        best.take8(x);
    }
    constexpr uint32_t some = columns < chosen ? columns : chosen;
    int32_t next[some];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < some; ++k) next[k] = offers[who(best.key[k])*offer+3];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < some; ++k) next[k] = named(next[k], who(best.key[k]));
    for (uint32_t k = 0; k < some; ++k) {
        const uint32_t c = who(next[k]);
        for (uint32_t more = 1; best.take(more == 1 ? next[k] : named(offers[c*offer+3*more], c)) && ++more < chosen;) {}
    }
    uint8_t taken[columns] = {};                        // of each column
    uint32_t from[chosen], value[chosen], number[chosen];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < chosen; ++k) {
        const uint32_t c = who(best.key[k]);
        from[k] = c*offer+3*taken[c]++;
    }
#pragma GCC unroll 16
    for (uint32_t k = 0; k < chosen; ++k) value[k] = offers[from[k]+1], number[k] = offers[from[k]+2];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < chosen; ++k) choice[2*k] = value[k], choice[2*k+1] = number[k];
#endif
}
}  // namespace route
