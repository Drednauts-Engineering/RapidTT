#pragma once
// The ring that the memory fills with weights (nn/ahead.py), for a processor on NoC 0: at one of the two senders of a bank, NoC 1 leads to the GDDR and
// not to the core. Both sides count in units of 16 bytes on the page of hostdev/remote_dfb_config_layout.h.
#include "nn_io.hpp"

namespace nn::ring {
// The memory may fill so many units more of the ring of this core.
inline void tell(uint32_t config, uint32_t units) {
    const auto page = nn::words(config), other = nn::words(config+page[6]);
    if (units) noc_semaphore_inc(get_noc_addr(other[0], other[1], config+page[9]), units);
}

// The memory stands still while a program reads weights itself: it knows of no more room (nn/ahead.py). Each core that has a ring calls this as soon as
// it has its own weights, for the memory has nothing else to do then before the next product. rings: so many. args: the first common argument of
// Ahead.give(), three for each ring: on how many cores it is, its page, and the units that the memory may fill.
inline void resume(uint32_t self, uint32_t rings, uint32_t args) {
    for (; rings; --rings, args += 3)
        if (self < get_common_arg_val<uint32_t>(args)) tell(get_common_arg_val<uint32_t>(args+1), get_common_arg_val<uint32_t>(args+2));
}

// The blocks of a matrix, of so many bytes each, that a program takes out of its ring of `all` bytes, one after the other. A block stands at a multiple of
// its size, and none across the end. The memory counts what it leaves out as if it was there.
//
// As soon as the memory knows of room it pushes with all it has, and a program that reads its weights itself at that time takes twice as long. So `hold`
// units at most are not told by the end of this program, but by a later one, and `owed` were not before it.
template <uint32_t all, uint32_t bytes, uint32_t delay = 0> class Blocks {
    static constexpr uint32_t units = bytes/16, whole = all/bytes*bytes, gap = (all-whole)/16;
    struct Place {
        uint32_t at, count;                             // of the next block: where in the ring, and the units in front of it since the program has begun
        void next() {
            at += bytes, count += units;
            if (at == whole) at = 0, count += gap;
        }
    };
    nn::word *page, *sent, *taken;
    uint64_t memory;
    Place in, out;                                      // of the next one that comes, and of the next one that nobody needs any more
    uint32_t start, owed, most, told = 0;               // what was taken before; units that the memory may know of, and does

    uint32_t due = 0;

    void tell(uint32_t now) {
        const uint32_t known = now < most ? now : most;
        if (known != told) noc_semaphore_inc(memory, known-told);
        told = known;
    }

public:
    // number: of the blocks that this program takes. args: the first of five common arguments, Turn.args in nn/ahead.py: the page, where the last program
    // has ended, where this matrix begins, owed and hold
    void begin(uint32_t number, uint32_t args) {
        const uint32_t config = get_common_arg_val<uint32_t>(args), before = get_common_arg_val<uint32_t>(args+1), first = get_common_arg_val<uint32_t>(args+2);
        page = nn::words(config), sent = nn::words(config+page[7]), taken = nn::words(config+page[8]);
        const auto other = nn::words(config+page[6]);
        memory = get_noc_addr(other[0], other[1], config+page[9]);
        start = *taken;
        while (page[4] != before) {}                    // a step did not end: what is in the ring belongs to another matrix
        in = out = {first-page[2], (first < before ? all-(before-first) : first-before)/16};
        owed = get_common_arg_val<uint32_t>(args+3);
        most = owed+in.count+number*units+(in.at+number*bytes)/whole*gap-get_common_arg_val<uint32_t>(args+4);
        tell(owed);
    }
    // A credit can beat the last bytes of its last block to L1. For a reader that can reach them soon, hold back
    // just that block until another credit arrives or the time is up. in.count includes the gap at the end of the ring.
    bool next() {
        invalidate_l1_cache();
        const uint32_t received = *sent-start;
        if (delay && due) {
            if (received == in.count && int32_t(nn::clock()-due) < 0) return false;
            due = 0;
            return true;
        }
        if (received < in.count+units) return false;
        in.next();
        if (delay && received == in.count) {
            due = (nn::clock()+delay) | 1;             // zero means no pending block, also across wrap
            return false;
        }
        return true;
    }
    // Nobody needs the next n any more: the memory can have their place.
    void give_back(uint32_t n) {
        while (n--) out.next();
        *taken = start+out.count;
        page[4] = page[2]+out.at;
        tell(owed+out.count);
    }
};
}  // namespace nn::ring
