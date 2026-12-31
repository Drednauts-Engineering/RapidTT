#pragma once
// What the data movement kernels of a step of the linear attention share (nn/delta.py).
#include "nn_io.hpp"
#include "nn_delta_step.hpp"

namespace delta {
constexpr uint32_t heads = NN_HEADS, lanes = NN_LANES, heads_of_all = NN_HEADS_OF_ALL, fans = NN_FANS;
// The number of this core among those of the program, as in nn_column.hpp
inline uint32_t me() { return (nn::me()-NN_FIRST)/NN_PERIOD*NN_SHARE+(nn::me()-NN_FIRST)%NN_PERIOD; }
inline uint32_t my_head() { return me()%heads; }
inline uint32_t my_lane() { return me()/heads; }
inline uint32_t peer(uint32_t lane) {
    const uint32_t i = lane*heads+my_head();
    return NN_FIRST+i/NN_SHARE*NN_PERIOD+i%NN_SHARE;
}

// With three updates lane 1 and its semaphore are for the fold. Otherwise the keys can take them.
constexpr uint32_t key_lane = (updates == 1 && !NN_HELPER) ? 1 : 2, key_tokens = updates == 1 ? 5 : 4;
inline bool sharing_keys(nn::word* table) {
    return NN_KEYS_BESIDE && table[1] == 1 && (updates == 1 ? table[0] >= 5 && table[0] <= 8 : table[0] == key_tokens);
}

// The runs of a core in a step (nn/rows.py), one after the other
struct Runs {
    nn::word* const table;
    uint32_t row = 0, tokens = 0, run = ~0u;                    // of the run where it is
    explicit Runs(nn::word* table) : table(table) {}
    bool next() {
        const auto first = table+4+3*rows;
        do {
            row += tokens;
            if (++run >= table[1]) return false;
            for (tokens = 1; row+tokens < table[0] && first[row+tokens] == row; ++tokens) {}
        } while (run%lanes != my_lane());
        return true;
    }
    bool four() const { return updates == 3 && rows >= 4 && rows <= 8 && tokens == 4 && table[1] == 1; }
    bool five() const { return updates == 1 && rows == 8 && tokens >= 5 && tokens <= 8 && table[1] == 1; }
    uint32_t position() const { return table[4+rows+row]; }
    uint32_t slot() const { return table[4+2*rows+row]; }
};

// Where 16 columns of a row are in a tile of 32 rows, with `bytes` for them
inline uint32_t within(uint32_t row, uint32_t half, uint32_t bytes) { return 16*bytes*(row/16*2+half)+bytes*(row%16); }

// The tile of the projections that is tile t of small row u of a token
inline uint32_t source(uint32_t head, uint32_t u, uint32_t t) {
    if (t < key) return NN_AT_Q+head/fans*key+t;
    if (t < 2*key) return NN_AT_K+(head/fans*updates+u)*key+t-key;
    return NN_AT_V+(head*updates+u)*value+t-2*key;
}

// For a single row or five rows with one update NoC 0 brings q and k, NoC 1 v and the gate. For four rows with three updates the keys alone are
// 96 requests, about half the work: NoC 0 brings them while it waits for the preceding rows.
constexpr bool together = rows == 1 && updates == 1;
template<uint32_t n> inline void first_rows(uint32_t line, uint32_t tile, uint32_t count, uint32_t to) {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = line+(tile+i)%NN_EACH*512;
        noc_async_read_one_packet_set_state(nn::at((tile+i)/NN_EACH, at), 32);
#pragma GCC unroll 8
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t dest = to+64*i+r*wide*piece_bytes;
            noc_async_read_one_packet_with_state(at+32*r, dest);
            noc_async_read_one_packet_with_state(at+32*r+256, dest+32);
        }
    }
}
inline void first_rows_n(uint32_t n, uint32_t line, uint32_t tile, uint32_t count, uint32_t to) {
    if (n == 8) return first_rows<8>(line, tile, count, to);
    if (n == 5) return first_rows<5>(line, tile, count, to);
#pragma GCC unroll 4
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t at = line+(tile+i)%NN_EACH*512;
        noc_async_read_one_packet_set_state(nn::at((tile+i)/NN_EACH, at), 32);
        for (uint32_t r = 0; r < n; ++r) {
            const uint32_t dest = to+64*i+r*wide*piece_bytes;
            noc_async_read_one_packet_with_state(at+32*r, dest);
            noc_async_read_one_packet_with_state(at+32*r+256, dest+32);
        }
    }
}

// A number >= 0 in FP32 as an integer, and an integer of 2^-19 in FP32
inline uint32_t fixed(uint32_t x) {
    const int32_t shift = static_cast<int32_t>(x >> 23)-150;
    const uint32_t m = (x & 0x7fffff) | 0x800000;
    return shift >= 0 ? m << shift : shift > -24 ? m >> -shift : 0;
}
inline uint32_t floating(uint32_t x) {
    if (!x) return 0;
    const uint32_t zeros = __builtin_clz(x);
    return ((127+31-unit-zeros) << 23) | (x << zeros >> 8 & 0x7fffff);
}

// a and b of small row j of a block, for the compute kernel, and what it makes of them
inline nn::word* rate(uint32_t tile, uint32_t j) { return nn::words(tile)+j/8*16+j%8*2; }

// ab(i, j): a (i = 0) or b of token i in FP32, 1+u: b of its small row u. Only the first small row decays.
template<class AB>
inline void rates(uint32_t n, AB ab) {
    cb_reserve_back(cb_rates, 1);
    for (uint32_t j = 0; j < n; ++j) {
        const auto to = rate(get_write_ptr(cb_rates), j);
        to[0] = j%updates ? nn::bits(-1e4f) : ab(j/updates, 0);
        to[1] = ab(j/updates, 1+j%updates);
        nn::settle(to+1);
    }
    cb_push_back(cb_rates, 1);
}

inline void tell(uint32_t job, uint32_t n, uint32_t row, uint32_t flags) {
    cb_reserve_back(cb_job, 1);
    const auto words = nn::words(get_write_ptr(cb_job));
    words[0] = job, words[1] = n, words[2] = row, words[3] = flags;
    nn::settle(words+3);
    cb_push_back(cb_job, 1);
}
}  // namespace delta
