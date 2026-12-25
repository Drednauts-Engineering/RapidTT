#pragma once
// The choices of a router's chunk. All five processors of a core make them, each for some rows: those that compute come later, so they have
// fewer. Include behind nn_route_chunk.hpp.
namespace route {
constexpr uint32_t processors = 5, nothing = NN_SIGMOID ? 0 : 0xf149f2ca;                // 0, or -1e30 for the softmax
constexpr uint8_t turns[16] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 4, 2, 0, 1, 3, 4};
constexpr uint32_t word_of(uint32_t r, uint32_t c) { return (2*(r/16)+c/16)*256+(r % 16)*16+c % 16; }
using word = volatile uint32_t;

// The largest keys, the largest first. All indices are constants, so they stay in registers.
struct Best {
    int32_t key[chosen];
    template <uint32_t k = chosen-1>
    __attribute__((always_inline)) void rise() {
        if constexpr (k > 0) {
            if (key[k] > key[k-1]) {
                const int32_t x = key[k];
                key[k] = key[k-1];
                key[k-1] = x;
                rise<k-1>();
            }
        }
    }
    __attribute__((always_inline)) void take(int32_t x) {
        if (x > key[chosen-1]) {
            key[chosen-1] = x;
            rise();
        }
    }
};

// Addresses in L1. `done` has a word for each processor.
struct Places { uint32_t scores, logits, values, choices, done; };

// The experts with the largest scores for row r of this core, in the order of their numbers: these go to the page of the row, and what the
// weights are made of to a tile.
inline void choose(const Places& at, uint32_t r) {
    const uint32_t lap = r/32, in = r % 32;
    const auto scores = reinterpret_cast<const word*>(at.scores);
    const auto numbers = NN_BIAS ? scores+1024 : reinterpret_cast<const word*>(at.logits);
    const auto tile_of = [&](uint32_t e) __attribute__((always_inline)) { return (e/32*laps+lap)*step*1024; };
    Best best;
#pragma GCC unroll 16
    for (uint32_t k = 0; k < chosen; ++k) best.key[k] = INT32_MIN;
    for (uint32_t e = 0; e < experts; e += 8) {
        const auto from = scores+tile_of(e)+word_of(in, e % 32);        // L1 answers late, but to many at a time
        const int32_t x[8] = {int32_t(from[0]), int32_t(from[1]), int32_t(from[2]), int32_t(from[3]),
                              int32_t(from[4]), int32_t(from[5]), int32_t(from[6]), int32_t(from[7])};
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) best.take(x[i]);
    }
    uint32_t ids[chosen];
    for (uint32_t n = 0; n < chosen; ++n) {
        const uint32_t e = expert_of(best.key[n]);
        uint32_t k = n;
        for (; k && ids[k-1] > e; --k) ids[k] = ids[k-1];
        ids[k] = e;
    }
    const auto to = reinterpret_cast<word*>(at.choices+r*choice_bytes+ids_at), values = reinterpret_cast<word*>(at.values)+lap*1024+word_of(in, 0);
    for (uint32_t k = 0; k < chosen; ++k) values[k] = numbers[tile_of(ids[k])+word_of(in, ids[k] % 32)];
    for (uint32_t k = chosen; k < 16; ++k) values[k] = nothing;
    for (uint32_t k = 0; k < chosen; k += 2) to[k/2] = ids[k] | (k+1 < chosen ? ids[k+1] << 16 : 0);
}

inline void choose_mine(const Places& at, uint32_t processor) {
    uint32_t last = 0;
    for (uint32_t r = 0; r < mine; ++r) if (turns[r % 16] == processor) choose(at, last = r);
    const uint32_t there = *reinterpret_cast<word*>(at.choices+last*choice_bytes+ids_at+(chosen-1)/2*4)
        +reinterpret_cast<word*>(at.values)[last/32*1024+word_of(last % 32, 15)];
    asm volatile("and x0, x0, %0" : : "r"(there) : "memory");           // all of it is in L1 now
    reinterpret_cast<word*>(at.done)[processor] = 1;
}
}  // namespace route
