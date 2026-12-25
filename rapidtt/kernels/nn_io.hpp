#pragma once
// What the data movement kernels of nn/ share. nn/launch.py starts them and sets NN_WIDE, the cores in a row.
//
// Cores have numbers, i = NN_WIDE*y + x. An address in L1 that several cores use is the same on all of them: that of a semaphore, of a
// circular buffer that all of them have, of a table (nn/rows.py).
//
// A kernel with a multicast includes mcast.hpp itself, with the name of its pattern, and tests/test_multicast.py has to know who sends where.
#include "api/dataflow/dataflow_api.h"
#include "internal/firmware_common.h"
#include "mcast.hpp"
#include "nn_mark.hpp"

namespace nn {
using word = volatile tt_l1_ptr uint32_t;
inline word* words(uint32_t address) { return reinterpret_cast<word*>(address); }
inline uint32_t bits(float x) { return __builtin_bit_cast(uint32_t, x); }

// What this processor has written there is in L1 before it goes on. A write to L1 and an order to the NoC to send it can pass each other.
inline void settle(const word* there) {
    const uint32_t x = *there;
    asm volatile("and x0, x0, %0" : : "r"(x) : "memory");
}

// ---- cores -------------------------------------------------------------------------------------------------------------------------
inline uint32_t me() { return NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(); }

inline coord_t place(uint32_t i) { return get_virtual_coord_from_worker_logical_coord(i%NN_WIDE, i/NN_WIDE); }

// An address in the L1 of core i, for the NoC of this kernel.
inline uint64_t at(uint32_t i, uint32_t address) {
    const auto c = place(i);
    return get_noc_addr(c.x, c.y, address);
}

#ifdef NN_ASIDE_X
// An address in the L1 of the k-th borrowed core (rapidtt/aside.py): they stand below each other.
inline uint64_t aside(uint32_t k, uint32_t address) { return get_noc_addr(NN_ASIDE_X, NN_ASIDE_Y+k, address); }
#endif

// The same address in all cores of a rectangle, for a multicast of mcast.hpp. first: its upper left corner, last: the lower right one.
inline uint64_t over(uint32_t first, uint32_t last, uint32_t address) {
    const auto a = place(first), b = place(last);
    return noc_index == 0 ? get_noc_multicast_addr(a.x, a.y, b.x, b.y, address) : get_noc_multicast_addr(b.x, b.y, a.x, a.y, address);
}
constexpr uint32_t count(uint32_t first, uint32_t last) { return (last/NN_WIDE-first/NN_WIDE+1)*(last%NN_WIDE-first%NN_WIDE+1); }

// What this processor has written up to this word is in L1 before the NoC is told to read it: a store to L1 and one to the NoC can overtake each
// other. last: where it has written last.
inline void settle(uint32_t last) {
    const uint32_t there = *words(last);
    asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
}

// ---- flags -------------------------------------------------------------------------------------------------------------------------
// A flag is a word that others count up or set. Here both sides count: the waiting one remembers how far it is.
//
// A flag can be there before the data that were written ahead of it, on the same way too: L1 takes them in four streams, and nothing orders
// one against the other (docs/engine.md, 5). So whoever tells others that data are there waits first until the NoC has said so.
inline void raise(uint32_t i, uint32_t address, uint32_t by = 1) { noc_semaphore_inc(at(i, address), by); }

inline void until(word* flag, uint32_t value) {             // counts can pass 2^32
    do invalidate_l1_cache();                               // also if the flag is up already: what it speaks of must not be read from the cache
    while (static_cast<int32_t>(*flag-value) < 0);
}

// "What I have written is there": counts up the flag of core i. With a multicast it is nn_tell.hpp.
inline void tell(uint32_t i, uint32_t flag, uint32_t by = 1) {
    noc_async_write_barrier();
    raise(i, flag, by);
}

// ---- GDDR --------------------------------------------------------------------------------------------------------------------------
// Byte `offset` of a page of an interleaved buffer whose pages have `size` bytes, a multiple of 64. For the NoC of this kernel: each NoC has
// doors of its own to a bank, and must not use those of the other (docs/engine.md, 5).
constexpr uint32_t banks = NUM_DRAM_BANKS;
inline uint64_t bank(uint32_t b, uint32_t address) { return get_noc_addr_from_bank_id<true>(b, address); }
inline uint64_t page(uint32_t buffer, uint32_t size, uint32_t i, uint32_t offset = 0) { return bank(i%banks, buffer+i/banks*size+offset); }

// ---- time --------------------------------------------------------------------------------------------------------------------------
// Clocks, 1,350 of them are 1 us. The clocks of the cores of a card do not start together.
inline uint32_t clock() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
}  // namespace nn
