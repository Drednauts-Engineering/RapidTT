// How fast the parts of a card are (tests/test_nn_bench.py). Nothing else uses it.
#include "nn_io.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // one: the root, on each NoC

namespace {
constexpr uint32_t rounds = NN_ROUNDS;
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
}

#if NN_KIND == 0
// One core sends `bytes` to a rectangle of others in packets, then a flag, and all of them answer. Every round begins when the last answer is
// there. The time of a round without data is that of the flag and the answers.
void kernel_main() {
    const uint32_t root = common(0), first = common(1), last = common(2), bytes = common(3), packet = common(4), table = common(5);
    const uint32_t go = get_semaphore(NN_FLAGS), done = get_semaphore(NN_FLAGS+1), self = nn::me();
    const uint32_t room = get_write_ptr(NN_CB), out = table+4*NN_AT;
    const uint32_t cores = nn::count(first, last);
    if (self == root) {
        const bool inside = NN_INSIDE;
        const uint32_t dests = cores-inside;
        nn::word* flag = nn::words(get_semaphore(NN_FLAGS+2));
        for (uint32_t r = 1; r <= rounds; ++r) {
            for (uint32_t at = 0; at < bytes; at += packet) nn::words(room+at)[0] = r, nn::words(room+at+packet)[-1] = r+at;
            *flag = r;
            nn::settle(flag);
            const uint32_t start = nn::clock();
            for (uint32_t at = 0; at < bytes; at += packet) mcast::write(room+at, nn::over(first, last, room+at), packet, dests);
            noc_async_writes_flushed();
            const uint32_t sent = nn::clock();
            mcast::flag((uint32_t)flag, nn::over(first, last, go), dests);
            nn::until(nn::words(done), r*dests);
            const uint32_t end = nn::clock();
            nn::words(out)[2*r-2] = sent-start;
            nn::words(out)[2*r-1] = end-start;
            noc_async_write_barrier();
        }
    } else {
        uint32_t errors = 0;
        for (uint32_t r = 1; r <= rounds; ++r) {
            nn::until(nn::words(go), r);
            for (uint32_t at = 0; at < bytes; at += packet) errors += nn::words(room+at)[0] != r || nn::words(room+at+packet)[-1] != r+at;
            nn::raise(root, done);
        }
        nn::words(out)[0] = errors;
        noc_async_atomic_barrier();
    }
}

#elif NN_KIND == 1
// Every core reads `bytes` from `sources` cores, a piece of each in turn, when the root tells all of them to.
void kernel_main() {
    const uint32_t root = common(0), first = common(1), last = common(2), bytes = common(3), piece = common(4), table = common(5), sources = common(6);
    const uint32_t go = get_semaphore(0), done = get_semaphore(1), self = nn::me();
    const uint32_t room = get_write_ptr(NN_CB), out = table+4*NN_AT;
    const uint32_t cores = nn::count(first, last);
    nn::word* flag = nn::words(get_semaphore(2));
    const uint32_t pieces = bytes/piece;
    uint64_t from[NN_SOURCES];
    for (uint32_t s = 0; s < sources; ++s) from[s] = nn::at(s, room);
    for (uint32_t r = 1; r <= rounds; ++r) {
        uint32_t start = nn::clock();
        if (self == root) {
            *flag = r;
            nn::settle(flag);
            mcast::flag((uint32_t)flag, nn::over(first, last, go), cores-1);
        } else {
            nn::until(nn::words(go), r);
        }
        uint32_t s = self%sources;
        for (uint32_t p = 0; p < pieces; ++p) {
            noc_async_read_one_packet(from[s]+p/sources*piece, room+NN_OFFSET+p*piece, piece);
            if (++s == sources) s = 0;
        }
        noc_async_read_barrier();
        if (self == root) {
            nn::until(nn::words(done), r*(cores-1));
            nn::words(out)[r-1] = nn::clock()-start;
            noc_async_write_barrier();
        } else {
            nn::raise(root, done);
        }
    }
    noc_async_atomic_barrier();
}

#elif NN_KIND == 2
// Every core reads a part of a buffer in GDDR with both of its processors, `ahead` windows of `window` requests at a time. The pages of core i:
// run i*first+k*stride... run after run. halves: each processor takes a half of every page, otherwise every other page.
void kernel_main() {
    const uint32_t root = common(0), last = common(1), buffer = common(2), size = common(3), runs = common(4), run = common(5), stride = common(6),
                   table = common(7), halves = common(8), window = common(9), ahead = common(10), apart = common(11);
    const uint32_t go = get_semaphore(0), done = get_semaphore(1), self = nn::me(), cores = last+1;
    const uint32_t room = get_write_ptr(noc_index), out = table+4*NN_AT;
    nn::word* flag = nn::words(get_semaphore(2));
    const uint32_t bytes = halves ? size/2 : size, offset = halves*noc_index*bytes;
    uint64_t doors[nn::banks];
    for (uint32_t b = 0; b < nn::banks; ++b) doors[b] = nn::bank(b, buffer+offset);
    for (uint32_t r = 1; r <= rounds; ++r) {
        const uint32_t start = nn::clock();
        if (self == root && noc_index == 0) {
            *flag = r;
            nn::settle(flag);
            mcast::flag((uint32_t)flag, nn::over(0, last, go), cores-1);
        } else {
            nn::until(nn::words(self == root ? (uint32_t)flag : go), r);
        }
        uint32_t line = self*apart, id = 1, in = 0, slot = 0, open = 0, old = 1, turn = 0;
        noc_async_read_set_trid(id);
        for (uint32_t k = 0; k < runs; ++k, line += stride, turn ^= run%2 == 0) {      // a column goes to both processors in turn
            for (uint32_t j = 0; j < run; ++j, turn ^= 1) {
                if (!halves && turn != noc_index) continue;
                const uint32_t p = line+j;
                noc_async_read_one_packet(doors[p%nn::banks]+p/nn::banks*size, room+slot*bytes, bytes);
                ++slot;
                if (++in == window) {
                    in = 0;
                    if (++open == ahead) {
                        noc_async_read_barrier_with_trid(old);
                        old = old == ahead ? 1 : old+1;
                        --open;
                    }
                    id = id == ahead ? 1 : id+1;
                    if (slot == window*ahead) slot = 0;
                    noc_async_read_set_trid(id);
                }
            }
        }
        for (uint32_t i = 1; i <= ahead; ++i) noc_async_read_barrier_with_trid(i);
        if (self == root && noc_index == 0) {
            nn::until(nn::words(done), r*(2*cores-1));
            nn::words(out)[r-1] = nn::clock()-start;
            noc_async_write_barrier();
        } else {
            nn::raise(root, done);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}

#elif NN_KIND == 3
// Writes of 1 to 64 bytes at every offset of two lines of 64 bytes in GDDR. All bytes are read again after each: a bit in the table for each write that
// left something else than it should.
void kernel_main() {
    const uint32_t buffer = common(0), table = common(1);
    const uint32_t room = (get_write_ptr(NN_CB)+63)&~63u;       // 128 bytes there, 128 bytes that are written, and those that are read
    auto want = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(room), from = want+128, got = want+256;
    const uint64_t there = nn::page(buffer, 128, nn::me());
    constexpr uint32_t sizes[] = {1, 2, 4, 8, 16, 32, 64};
    for (uint32_t i = 0; i < 128; ++i) want[i] = 0xa5;
    nn::settle(room+124);
    noc_async_write(room, there, 128);
    noc_async_write_barrier();
    uint32_t seed = 1, writes = 0;
    for (uint32_t s = 0; s < 7; ++s) {
        uint32_t wrong = 0;
        for (uint32_t at = 0; at+sizes[s] <= 128; ++at) {
            if (at%sizes[s] && sizes[s] > 2) continue;
            for (uint32_t i = 0; i < 128; ++i) from[i] = seed = seed*197+13;
            for (uint32_t i = 0; i < sizes[s]; ++i) want[at+i] = from[at+i];
            noc_async_write(room+128+at, there+at, sizes[s]);   // the same place in a line on both sides
            noc_async_write_barrier();
            noc_async_read(there, room+256, 128);
            noc_async_read_barrier();
            invalidate_l1_cache();
            bool same = true;
            for (uint32_t i = 0; i < 128; ++i) same &= got[i] == want[i];
            wrong += !same;
            ++writes;
        }
        nn::words(table)[s] = wrong;
    }
    nn::words(table)[7] = writes;
}

#elif NN_KIND == 5
void kernel_main() { nn::words(common(0))[0] = nn::clock(); }

#elif NN_KIND == 6
void kernel_main() {
    for (const uint32_t start = nn::clock(); nn::clock()-start < common(0);) {}
}

#elif NN_KIND == 7
// Is a flag seen before all of the data ahead of it are in L1? (test_order; docs/engine.md, 5)
//
// A sender writes data and lets a flag follow, again and again: the root to all other cores with multicasts, or, in pairs, each core of the even
// rows to the one below it. With each look at the flag, a receiver also reads the last line of the data. L1 answers the loads of a processor in
// their order: what is old there when the flag is new has been overtaken by the flag. nn_bench_compute.cpp keeps the L1 of the receivers busy.
//
// Every word of the data has another value in each of four rounds. A NoC writes a line of L1 in four columns of 16 bytes, independently of each
// other. So the flag stands in each of the four in turn, and each of them is the first one of the data that is read.
namespace {
enum : uint32_t { BYTES, PACKET, HOW, LOAD, TABLE };                        // common arguments
enum : uint32_t { FLUSHED, ANSWERED, AHEAD };       // the flag comes when the data have left, when the NoC has answered, or ahead of the last packet
enum : uint32_t { EARLY, WRONG, NEVER, LONGEST, CLOCKS, COLUMNS = 16, BANK = 126, ORDER };              // words of the table
constexpr uint32_t begin = 1u << 30, stop = 1u << 31, done = 4, said = 5, last = 109;       // in ORDER; semaphores; the last core

inline uint32_t line(uint32_t address) { return (address+63) & ~63u; }
inline uint32_t value(uint32_t round, uint32_t i) { return round%4 << 24 | i; }
}

void kernel_main() {
    const uint32_t self = nn::me(), bytes = common(BYTES), packet = common(PACKET), how = common(HOW), room = line(get_write_ptr(0));
    nn::word* const out = nn::words(common(TABLE));
    if (NN_PAIRS ? self/NN_WIDE%2 == 0 : self == 0) {
        out[ORDER] = stop;
        const uint32_t others = NN_PAIRS ? 1 : nn::count(0, last)-1, source = line(get_write_ptr(1)), word = get_semaphore(said);
        const uint64_t there = NN_PAIRS ? nn::at(self+NN_WIDE, 0) : nn::over(0, last, 0);
        nn::word* const answers = nn::words(get_semaphore(done));
        for (uint32_t v = 0; v < 4; ++v)
            for (uint32_t i = 0; i < bytes/4; ++i) nn::words(source+v*bytes)[i] = value(v, i);
        nn::settle(nn::words(source+4*bytes-4));
        nn::until(answers, others);
        uint64_t clocks = 0;
        for (uint32_t r = 1; r <= rounds; ++r) {
            for (const uint32_t start = nn::clock(); nn::clock()-start < (37*r & 127);) {}      // out of step with the looks of the receivers
            const uint32_t from = source+r%4*bytes, flag = get_semaphore(r%4), next = (r+3)/4, first = how == AHEAD ? bytes-packet : bytes;
            const auto write = [&](uint32_t at, uint32_t end) {
                for (; at < end; at += packet) {
                    if (NN_PAIRS) noc_async_write_one_packet(from+at, there+room+at, packet);
                    else mcast::write(from+at, there+room+at, packet, others);
                }
            };
            *nn::words(word) = next;
            nn::settle(nn::words(word));
            const uint32_t start = nn::clock();
            write(0, first);
            if (how == ANSWERED) {
                if (NN_PAIRS) nn::tell(self+NN_WIDE, flag);
                else nn::tell_all(0, last, flag, next, others);
            } else {
                noc_async_writes_flushed();
                if (NN_PAIRS) noc_semaphore_inc(there+flag, 1);
                else mcast::flag(word, there+flag, others);
            }
            write(first, bytes);
            nn::until(answers, (r+1)*others);
            clocks += nn::clock()-start;
            noc_async_write_barrier();
        }
        out[CLOCKS] = clocks, out[CLOCKS+1] = clocks >> 32;
        noc_async_atomic_barrier();
        return;
    }
    const uint32_t sender = NN_PAIRS ? self-NN_WIDE : 0;
    nn::word* const data = nn::words(room), * const end = data+bytes/4-16;
    for (uint32_t i = 0; i < bytes/4; ++i) data[i] = value(0, i);
    nn::settle(end+15);
    out[BANK] = line(get_write_ptr(2));
    out[ORDER] = begin | common(LOAD);
    nn::raise(sender, get_semaphore(done));
    uint32_t early = 0, wrong = 0, never = 0, longest = 0;
    for (uint32_t r = 1; r <= rounds; ++r) {
        const uint32_t turn = r/4%4, next = (r+3)/4;
        nn::word* const flag = nn::words(get_semaphore(r%4)), * const p0 = end+4*turn, * const p1 = end+4*((turn+1)%4), * const p2 = end+4*((turn+2)%4),
                * const p3 = end+4*((turn+3)%4);
        const auto fresh = [&](nn::word* p) { return value(r, p-data); };
        uint32_t now, a, b, c, d;
        const auto look = [&]() __attribute__((always_inline)) {            // these loads right behind each other
            invalidate_l1_cache();
            now = *flag, a = *p0, b = *p1, c = *p2, d = *p3;
        };
        const auto late = [&]() __attribute__((always_inline)) { return (a-fresh(p0)) | (b-fresh(p1)) | (c-fresh(p2)) | (d-fresh(p3)); };
        do look();
        while (now != next);
        const uint32_t start = nn::clock();
        if (late()) {
            const uint32_t seen[] = {a, b, c, d};
            uint32_t took;
            do look(), took = nn::clock()-start;
            while (late() && took < 1 << 20);
            ++early;
            never += took >= 1 << 20;
            if (took > longest) longest = took;
            for (uint32_t i = 0; i < 4; ++i) {
                const uint32_t column = (turn+i)%4;
                if (seen[i] == fresh(end+4*column)) continue;
                wrong += seen[i] != value(r-1, end+4*column-data);
                ++out[COLUMNS+get_semaphore(r%4)/16%4*4+column];
            }
        }
        if (r%4096 == 0 || r == rounds)
            for (uint32_t i = 0; i < bytes/4; ++i) wrong += data[i] != value(r, i);
        nn::raise(sender, get_semaphore(done));
    }
    out[EARLY] = early, out[WRONG] = wrong, out[NEVER] = never, out[LONGEST] = longest;
    out[ORDER] = stop;
    noc_async_atomic_barrier();
}

#else
void kernel_main() {}
#endif
