#pragma once
// The replaceable homes of a layer on the hub: who has them, and who leaves when somebody else needs one. For v41_expert_jobs.cpp, which knows the experts
// that the rows need, and for v41_expert_guess.cpp, which guesses them before the attention of the layer.
//
// Whoever includes this has homes_arg, the argument with the number of homes. Behind it are the addresses of Gate, Up and Down of 64 homes, and with
// RAPIDTT_ASIDE the address of the queue in the borrowed cores and their places (v41_expert_fetch.hpp).
#include <cstddef>
#include <cstdint>
#if defined(RAPIDTT_ASIDE) || defined(RAPIDTT_FORESEE)
#include "v41_expert_fetch.hpp"
#endif
#include "v41_expert_worth.hpp"

namespace {
constexpr uint32_t experts = 384;

// Only the L1 copy is writable. Incoming modes 0..5 leave room for the
// one-based job index, reset for free with each fresh bank read.
struct Expert {
    uint32_t mode, gate, up, down;
    uint32_t index() const { return mode >> 8; }
    void bind(uint32_t j) { mode |= j << 8; }
};
static_assert(sizeof(Expert) == 16);

struct Slot {
    uint32_t gate, up, down, owner;
};

#ifdef RAPIDTT_FORESEE
// Of a home whose expert the router has only guessed so far (v41_expert_guess.cpp). To everybody else, such as the dispatchers of the prefill, such a home is empty.
// It has the packets as they are in host RAM. The first program that computes with them makes compact ones of them, as if they came just now.
struct Guess {
    static constexpr uint32_t THERE = 0xffffffffu;
    uint32_t owner, record;                     // the expert plus one, 0: none; and the first of its three aside::Records plus one, or THERE
};
#endif

#ifdef RAPIDTT_PANEL_CACHE
struct PanelCache {
    uint32_t hits, fills, bypasses, evictions, clock, capacity, discarded, guessed, right, pad[7];     // guessed experts, and those that were right
    Slot slots[64];
    uint32_t history[experts], reserved[16];
#ifdef RAPIDTT_FORESEE
    Guess guesses[64];
#endif

    struct Dirty {
        uint64_t mask = 1ull;  // header line 0 (clock/counters) always updates
        bool all = false;
        void mark(uint32_t off, uint32_t len) {
            const uint32_t lo = off >> 6, hi = (off + len - 1u) >> 6;
            for (uint32_t b = lo; b <= hi; ++b) mask |= 1ull << b;
        }
    };

    void discard(Dirty& dirty) {
        dirty.all = true;
#ifdef RAPIDTT_FORESEE
        for (auto& guess : guesses) if (guess.record == Guess::THERE) guess = {};           // the others are still on their way
#endif
        for (auto& slot : slots) {
            if (slot.owner < experts) {
                history[slot.owner] = 0;
                ++discarded;
            }
            slot.owner = experts;
        }
    }

    // Replaceable homes have different sizes: two bits for each in reserved[0..3], which expert_jobs._panel_cache sets from the first matrices. Bit 0:
    // pages of Gate and Up in BFP4 fit, bit 1: those of Down in BFP4 fit. BFP2 fits everywhere (the same numbers of pages, but shorter ones).
    template <class Job>
    static uint32_t need(const Job& job) {
        return (job.gate_kind == 4 ? 1u : 0u) | (job.down_kind == 4 ? 2u : 0u);
    }
    bool fits(uint32_t i, uint32_t want) const {
        return !(want & ~((reserved[i/16] >> (2*(i%16))) & 3u));
    }

    bool valid(uint32_t i) const {
        // The graph pins these validated addresses for the whole capture.
        const uint32_t arg = homes_arg+1+3*i;
        const auto& s = slots[i];
        return s.gate && s.up && s.down && !((s.gate | s.up | s.down) & 63) &&
               s.gate == graph_arg(arg) && s.up == graph_arg(arg+1) && s.down == graph_arg(arg+2);
    }

    uint32_t used(uint32_t eid) const { return score::used(history[eid] >> 7, clock) << 7; }
    uint32_t age(uint32_t eid) const { return score::age(history[eid] >> 7, clock); }

    // The home that another expert gets, or `capacity`. want: need() of its matrices.
    uint32_t leaves(const Expert* bank, uint32_t want, uint32_t candidates) const {
        uint32_t target = capacity, oldest = 0;
        for (uint32_t i = 0; i < candidates; ++i) {
            if (!fits(i, want)) continue;
            uint32_t owner = slots[i].owner;
#ifdef RAPIDTT_FORESEE
            if (guesses[i].owner) {
                if (guesses[i].record != Guess::THERE) continue;            // the borrowed cores still write there
                owner = guesses[i].owner-1;
            }
#endif
            if (owner >= experts) {
                target = i;
                break;
            }
            // This also protects pending hits of later jobs and all new fills.
            if (bank[owner].index()) continue;
            const uint32_t age = this->age(owner);
            if (target == capacity || age > oldest) {
                target = i;
                oldest = age;
            }
        }
        return target;
    }

    // Whoever has this home leaves it.
    void leave(uint32_t target, Dirty& dirty) {
        uint32_t old = slots[target].owner;
#ifdef RAPIDTT_FORESEE
        if (guesses[target].owner) {
            old = guesses[target].owner-1;
            guesses[target] = {};
            dirty.mark(offsetof(PanelCache, guesses) + target * sizeof(Guess), sizeof(Guess));
        }
#endif
        if (old < experts) {
            if ((history[old] & 127) == target+1) {
                history[old] &= ~127u;          // its uses go on to count
                dirty.mark(offsetof(PanelCache, history) + old * 4u, 4u);
            }
            ++evictions;
        }
    }

    // O(1) reverse lookup on hits. A miss scans at most 64 owners, only
    // until all remaining slots are protected by this dispatch's full index.
    template <class Job>
    void resolve(const Expert* bank, uint32_t eid, Job& job, uint32_t& candidates, [[maybe_unused]] uint32_t& transient, Dirty& dirty) {
        const uint32_t pos = (history[eid] & 127)-1;
        const uint32_t now = used(eid);
        if (pos < capacity && slots[pos].owner == eid) {
            if (!valid(pos)) {
                ++bypasses;
                return;
            }
            const auto& slot = slots[pos];
            job.gate = slot.gate;
            job.up = slot.up;
            job.down = slot.down;
            job.fill[0] = 0;
            history[eid] = now | (pos+1);
            dirty.mark(offsetof(PanelCache, history) + eid * 4u, 4u);
            ++hits;
            return;
        }
        const uint32_t want = need(job), target = leaves(bank, want, candidates);
        // Only a job that fits every slot proves that no slot is left for later jobs.
        if (target == capacity && !want) candidates = 0;
#ifdef RAPIDTT_TRANSIENT
        // A miss need not displace a more frequent expert. Give this use a head start (in units of v41_expert_worth.hpp), more if
        // several rows agree. Count even a visit to a temporary home, but never put it in the reverse map.
        if (transient < 64 && transient < capacity+RAPIDTT_TRANSIENT && job.gate_kind == 1 && job.down_kind == 1) {
            const uint32_t bonus = 72 + 48*(job.n-1);
            if (target == capacity || (slots[target].owner < experts && score::age(now >> 7, clock) > age(slots[target].owner)+bonus)) {
                const uint32_t arg = homes_arg+1+3*transient++;
                job.fill[1] = graph_arg(arg);
                job.fill[2] = graph_arg(arg+1);
                job.coeff[aside::DOWN_RECORD-5] = graph_arg(arg+2);  // until Bring::post. No writeback.
                history[eid] = now;
                dirty.mark(offsetof(PanelCache, history) + eid * 4u, 4u);
                ++bypasses;
                return;
            }
        }
#endif
        if (target == capacity || !valid(target)) {
            ++bypasses;
            return;
        }
        leave(target, dirty);
        auto& slot = slots[target];
        slot.owner = eid;
        history[eid] = now | (target+1);
        dirty.mark(offsetof(PanelCache, slots) + target * sizeof(Slot), sizeof(Slot));
        dirty.mark(offsetof(PanelCache, history) + eid * 4u, 4u);
        job.fill[1] = slot.gate;
        job.fill[2] = slot.up;
        job.fill_down = slot.down;
        ++fills;
    }

#ifdef RAPIDTT_FORESEE
    // All records before `there` are in their homes.
    void look(uint32_t there, Dirty& dirty) {
        for (uint32_t i = 0; i < capacity; ++i) {
            auto& guess = guesses[i];
            if (!guess.owner || guess.record == Guess::THERE || static_cast<int32_t>(there-(guess.record+2)) < 0) continue;
            guess.record = Guess::THERE;
            dirty.mark(offsetof(PanelCache, guesses) + i * sizeof(Guess), sizeof(Guess));
        }
    }

    bool has(uint32_t eid) const {
        const uint32_t pos = (history[eid] & 127)-1;
        return pos < capacity && (slots[pos].owner == eid || guesses[pos].owner == eid+1);
    }

    // An expert that nobody has asked for yet gets a home. record: the first of the three that bring it. It has not been used, so the next one who needs
    // a home takes this one, if it was wrong.
    void expect(uint32_t target, uint32_t eid, uint32_t record, Dirty& dirty) {
        leave(target, dirty);
        slots[target].owner = experts;
        guesses[target] = {eid+1, record+1};
        history[eid] = (history[eid] & ~127u) | (target+1);
        dirty.mark(offsetof(PanelCache, slots) + target * sizeof(Slot), sizeof(Slot));
        dirty.mark(offsetof(PanelCache, guesses) + target * sizeof(Guess), sizeof(Guess));
        dirty.mark(offsetof(PanelCache, history) + eid * 4u, 4u);
        ++guessed;
    }

    // The job of an expert that was guessed: that of one that comes just now, but for the numbers of its records. False if it was not guessed.
    template <class Job>
    bool expected(uint32_t eid, Job& job, uint32_t there, Dirty& dirty) {
        const uint32_t pos = (history[eid] & 127)-1;
        if (pos >= capacity || guesses[pos].owner != eid+1 || !valid(pos)) return false;
        auto& slot = slots[pos];
        const uint32_t record = guesses[pos].record == Guess::THERE ? there-3 : guesses[pos].record-1;
        slot.owner = eid;
        guesses[pos] = {};
        history[eid] = used(eid) | (pos+1);
        dirty.mark(offsetof(PanelCache, slots) + pos * sizeof(Slot), sizeof(Slot));
        dirty.mark(offsetof(PanelCache, guesses) + pos * sizeof(Guess), sizeof(Guess));
        dirty.mark(offsetof(PanelCache, history) + eid * 4u, 4u);
        job.gate = job.fill[1] = slot.gate;
        job.up = job.fill[2] = slot.up;
        job.down = job.fill_down = slot.down;
        job.fill[0] = aside::BROUGHT;
        job.coeff[aside::GATE_RECORD-5] = record;
        job.coeff[aside::DOWN_RECORD-5] = record+2;
        ++right;
        return true;
    }
#endif

    // Only the lines of 64 bytes that have changed go back.
    void write(uint64_t to, const Dirty& dirty) const {
        const auto from = reinterpret_cast<uintptr_t>(this);
        if (dirty.all) {
            noc_async_write(from, to, sizeof(PanelCache));
            return;
        }
        constexpr uint32_t lines = sizeof(PanelCache)/64;
        uint64_t m = dirty.mask;
        while (m) {
            const uint32_t lo = static_cast<uint32_t>(__builtin_ctzll(m));
            uint32_t hi = lo + 1u;
            while (hi < lines && (m & (1ull << hi))) ++hi;
            m &= ~(((hi - lo) >= 64u ? ~0ull : ((1ull << (hi - lo)) - 1ull)) << lo);
            const uint32_t off = lo << 6;
            noc_async_write(from + off, to + off, (hi - lo) << 6);
        }
    }
};
#ifdef RAPIDTT_FORESEE
static_assert(sizeof(PanelCache) == (672+128)*4 && offsetof(PanelCache, guesses) == 672*4);
#else
static_assert(sizeof(PanelCache) == 42u * 64u);
#endif
#endif

#ifdef RAPIDTT_ASIDE
// The queue of the borrowed cores (v41_expert_fetch.hpp), and what this program puts into it. All records come in the order of the queue, and a chunk of the prefill
// asks for a lot of experts at once. If a step runs between two of its layers, its own experts do not go behind them: the programs read them themselves.
struct Queue {
    static constexpr uint32_t SOON = 3;         // so many records may come before
    aside::Record records[3*64];
    uint32_t line[32];                          // aside::Box from `posted` on: the number behind the last record, and 16 words later `done`

    static uint64_t at(uint32_t core, uint32_t offset) {
        const uint32_t place = graph_arg(homes_arg+1+3*64+1+core);
        return get_noc_addr(place & 0xffffu, place >> 16, graph_arg(homes_arg+1+3*64)+offset);
    }
    void begin() {
        static_assert(offsetof(aside::Box, done)-offsetof(aside::Box, posted) == 64);
        noc_async_read(at(0, offsetof(aside::Box, posted)), reinterpret_cast<uintptr_t>(line), sizeof(line));
    }
    // All records before this one are in their homes, on every core.
    uint32_t there() const {
        uint32_t least = line[16];
        for (uint32_t k = 1; k < RAPIDTT_ASIDE; ++k)
            if (static_cast<int32_t>(line[16+k]-least) < 0) least = line[16+k];
        return least;
    }
    bool soon() const { return line[0]-there() <= SOON; }
    // What this processor has written up to this word is in L1 before the NoC is told to read it: a store to L1 and one to the NoC can overtake each other.
    static void settle(const volatile uint32_t& last) {
#ifdef __riscv
        const uint32_t there = last;
        asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
#endif
    }
    // The first n records go behind the last one that is there. They have arrived when the writes of this program have.
    void send(uint32_t n) {
        const uint32_t first = line[0], start = first % aside::RECORDS, room = aside::RECORDS-start, head = n < room ? n : room;
        const auto from = reinterpret_cast<uintptr_t>(records);
        if (n) settle(records[n-1].blocks);
        for (uint32_t core = 0; core < RAPIDTT_ASIDE; ++core) {
            noc_async_write(from, at(core, start*sizeof(aside::Record)), head*sizeof(aside::Record));
            if (head < n) noc_async_write(from+head*sizeof(aside::Record), at(core, 0), (n-head)*sizeof(aside::Record));
        }
        noc_async_write_barrier();              // they are there before the number of them is
        line[0] = first+n;
        settle(line[0]);
        for (uint32_t core = 0; core < RAPIDTT_ASIDE; ++core)
            noc_async_write(reinterpret_cast<uintptr_t>(line), at(core, offsetof(aside::Box, posted)), 16);
    }
};
static_assert(offsetof(Queue, line) % 64 == 0);
#endif
}  // namespace
