#pragma once

// What this processor has written up to this word is in L1 before it tells somebody to read it: the NoC, with the order to send it, or the core beside it, with a push. A store
// to L1 and one to a register can overtake each other, and then the reader gets what stood there before. It is rare: with the L1 under load 7 of 20 thousand million sends had an old
// word, and none with this.
inline void settle(uint32_t last) {
#ifdef __riscv
    asm volatile("" : : : "memory");
    const uint32_t there = *reinterpret_cast<const volatile uint32_t*>(last);
    asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
#endif
}
