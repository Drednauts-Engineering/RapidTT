#pragma once
// What the data movement kernels of a chunk of linear attention share.
#include "nn_io.hpp"
#include "nn_delta_chunk.hpp"

namespace delta {
constexpr uint32_t mixed = key+updates*(key+value);                 // tiles of the projections of a head that are convolved: q, then k and v
constexpr uint32_t groups = 1+2*updates;                            // matrices of these
constexpr uint32_t inputs = mixed+value+(together-1)*2*value;          // tiles of a piece of work: q, k, v and the gate, then v and the gate of the other heads
constexpr uint32_t mixes = groups+together-1;                          // matrices that are convolved for it
constexpr uint32_t constants = NN_CONSTANTS;                        // bytes of a page of constants, one for every head:
constexpr uint32_t factors_at = 64, scale_at = 320, taps_at = 2368; // its number among those of all cards, exp(A) and the bias of the decay,
                                                                    // the scale of the norm, 1 KB of taps for each matrix: the rows 4t.. are
                                                                    // those of its tile t
// Tile `column` of the row of tiles `row` of the projections
inline uint64_t projection(uint32_t row, uint32_t column, uint32_t offset = 0) {
    return nn::page(get_common_arg_val<uint32_t>(0), 2048, row*NN_EACH+column, offset);
}

// The k-th core of those of a head that take its packets. If there are several, they stand beside each other, the first keeper on the right of the others:
// NoC 1 goes to the left.
inline uint32_t reader(uint32_t head, uint32_t k) {
    if constexpr (readers == 1) return head*cores/heads;
    constexpr uint32_t high = cores/NN_WIDE, beside = NN_WIDE/((heads+high-1)/high);      // columns that a head has in its line
    static_assert(readers == 1 || beside >= readers);
    return head%high*NN_WIDE+head/high*beside+(k < split ? split-1-k : split);
}

// Which cores the makers are: from the last one on, for while all of them read, the GDDR serves the lower lines first, and the first packets are needed first.
inline void find(uint8_t* maker) {
    bool taken[cores] = {};
    for (uint32_t h = 0; h < heads; ++h)
        for (uint32_t k = 0; k < readers; ++k) taken[reader(h, k)] = true;
    for (uint32_t c = cores, m = 0; c-- > 0;) if (!taken[c]) maker[m++] = c;
}

// Only the last tiles can have fewer blocks, and of these a maker has one at most. So it is never one packet short before another one.
static_assert(makers*together >= heads);

// The packets of a head, one after the other, for one of its readers. part: of the keepers, or 0. All but the first keeper get them from the one before.
struct Packets {
    const uint32_t head, part, ready, there = get_write_ptr(cb_packet);       // the address of the packets is the same on all cores
    uint8_t maker[makers];
    uint32_t done = 0;

    Packets(uint32_t head, uint32_t part, uint32_t ready) : head(head), part(part), ready(ready) { find(maker); }
    // Of packet i
    nn::word* flag(uint32_t i) const { return nn::words(ready+4*(i%flags)); }
    uint32_t work(uint32_t i) const { return piece_of(i/blocks, head); }
    uint32_t core(uint32_t i) const { return part ? reader(head, part-1) : maker[work(i)%makers]; }
    uint32_t place(uint32_t i) const { return part ? i%packets : ((work(i)/makers*together+head%together)*blocks+i%blocks)%packets; }
    // Where it has this tile, for the NoC of this kernel
    uint64_t at(uint32_t i, uint32_t t) const { return nn::at(core(i), there+(place(i)*packet+t)*4096); }
    // The next one was read: where it came from it can be forgotten. Gives the decay of the block.
    uint32_t take() {
        const uint32_t decay = *flag(done)-1;
        *flag(done) = 0;
        nn::raise(core(done), get_semaphore(sem_taken(place(done))));
        ++done;
        return decay;
    }
};

// The place of 16 columns of a row in a tile of 32 rows, with `bytes` for them
inline uint32_t within(uint32_t row, uint32_t half, uint32_t bytes) { return 16*bytes*(row/16*2+half)+bytes*(row%16); }

// The tile of the projections that is column t of those that are convolved
inline uint32_t source(uint32_t head, uint32_t t) {
    if (t < key) return NN_AT_Q+head/fans*key+t;
    const uint32_t u = (t-key)/(key+value), i = (t-key)%(key+value);
    return i < key ? NN_AT_K+(head/fans*updates+u)*key+i : NN_AT_V+(head*updates+u)*value+i-key;
}

// The same column in a row of the ring: q, k, v for every small row
inline uint32_t of_ring(uint32_t t) { return t < key ? t : (t-key)/(key+value)*record+key+(t-key)%(key+value); }

// 16 numbers in BF16. L1 answers late, but to many at a time.
inline void copy_half(uint32_t from, uint32_t to) {
    const auto a = nn::words(from), b = nn::words(to);
    const uint32_t x[8] = {a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]};
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) b[i] = x[i];
}

// Small DRAM writes with replies can stall the NoC alongside large reads (docs/engine.md, 5).
inline void post(uint32_t from, uint64_t to, uint32_t size) {
    noc_async_write<NOC_MAX_BURST_SIZE+1, true, true>(from, to, size);
}

// What a slot gets of a head whose page is there (nn_delta.hpp). n: tokens of the chunk.
// A maker sends sums then keys, a keeper S then errors. All for one page on one bank and VC.
// Each sender asks for an ack at the end of its last block. A sender with several heads does so for each.
struct Kept {
    const uint64_t page;
    const uint32_t n;
    Kept(uint32_t matrix, uint32_t slot, uint32_t head, uint32_t n) : page(nn::page(matrix, page_bytes, slot*heads+head)), n(n) {}

    // The small rows of block b of the last tile of tokens: `tiles` tiles of them become the tiles from `first` on.
    void rows(uint32_t from, uint32_t b, uint32_t first, uint32_t tiles) const {
        if constexpr (updates == 1) {
            noc_async_write(from, page+kept_at(0)+4096*first, 4096*tiles);
        } else {
            const uint32_t before = 32*last_row(n)+b*tokens, there = (n-before < tokens ? n-before : tokens)*updates;
            for (uint32_t j = 0, to = b*tokens*updates; j < there; ++j, ++to)
                for (uint32_t t = 0; t < tiles; ++t)
                    for (uint32_t half = 0; half < 2; ++half)
                        post(from+4096*t+within(j, half, 64), page+kept_at(to)+4096*(first+t)+within(to%32, half, 64), 64);
            if (b+1 == blocks_of(last_row(n), n)) {              // repeat the first 64 bytes, with a reply
                const uint32_t to = b*tokens*updates;
                noc_async_write_one_packet(from, page+kept_at(to)+4096*first+within(to%32, 0, 64), 64);
            }
        }
    }

    // The columns of S that a keeper has, as soon as the compute kernel says so. The first one of the head also says before which token that is, and
    // how many small rows stand beside it. room: for these words. When they have left, the compute kernel may go on with S.
    void state(uint32_t start, uint32_t part, uint32_t room) const {
        cb_wait_front(cb_final, 1);
        for (uint32_t k = 0; k < key; ++k) post(get_read_ptr(cb_s)+4096*wide*k, page+state_at+4096*(k*value+part*wide), 4096*wide);
        if (part == 0) {
            nn::words(room)[0] = start+32*last_row(n), nn::words(room)[1] = (n-32*last_row(n))*updates;
            nn::settle(nn::words(room)+1);
            post(room, page, 64);
        }
        noc_async_posted_writes_flushed();
        cb_reserve_back(cb_stored, 1);
        cb_push_back(cb_stored, 1);
    }

    // And its columns of e, of block b of the last tile
    void errors(uint32_t b, uint32_t part) const {
        cb_wait_front(cb_errors, wide);
        rows(get_read_ptr(cb_errors), b, key+part*wide, wide);
        if constexpr (updates != 1) noc_async_posted_writes_flushed();
        noc_async_writes_flushed();
        cb_pop_front(cb_errors, wide);
    }
};

// Numbers >= 0 in FP32 as integers of 2^-unit, if they are given in this unit, and back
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

// The tile of decays, of m small rows, as nn_delta_chunk_math.hpp describes it
inline void decays(const uint32_t* c, const uint32_t* b, uint32_t m) {
    cb_reserve_back(cb_decays, 1);
    const auto to = nn::words(get_write_ptr(cb_decays));
    for (uint32_t j = 0; j < 32; ++j) {
        const bool there = j < m;
        const uint32_t x = there ? floating(c[j]) : never, y = there ? b[j] : 0, column = there ? x : never | 0x80000000;
        const auto row = to+512*(j/16)+16*(j%16), up = to+256+64*(j/16)+j%16, down = to+768+64*(j/16)+j%16;
        for (uint32_t i = 0; i < 16; i += 2) row[i] = x, row[i+1] = y;
        for (uint32_t i = 0; i < 64; i += 16) up[i] = column, down[i] = y;
    }
    const uint32_t last = floating(c[m-1]);
    for (uint32_t i = 0; i < 64; ++i) to[256+128+i] = last;
    if constexpr (updates > 1)
        for (uint32_t t = 0; t < tokens; ++t) {
            const uint32_t x = (t+1)*updates <= m ? floating(c[(t+1)*updates-1]) : never;
            for (uint32_t i = 0; i < 16; i += 2) to[768+128+16*t+i] = x;
        }
    nn::settle(updates > 1 ? to+768+128+16*(tokens-1)+14 : to+256+128+63);
    cb_push_back(cb_decays, 1);
}
}  // namespace delta
