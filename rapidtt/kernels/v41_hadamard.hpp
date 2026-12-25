#pragma once
// The tile of H32 (expert_store.hadamard_tile()), made on the core that needs it. When all cores begin at once and read it from its page, they wait for one bank of the GDDR: 2 to 5 us.
#include <stdint.h>

inline void hadamard(volatile uint32_t* tile) {
    // Sylvester: sign = parity(row & column). The first three faces are H16, the fourth is -H16.
    constexpr uint32_t signs = 0x80008000u;
    for (uint32_t r = 0; r < 16; ++r) {
        const uint32_t pair = 0x3e353e35u ^ (r << 31);  // BF16(1/sqrt(32)), flip odd columns on odd rows
        const uint32_t a = r & 2 ? signs : 0, b = r & 4 ? signs : 0, c = r & 8 ? signs : 0;
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t v = pair ^ (j & 1 ? a : 0) ^ (j & 2 ? b : 0) ^ (j & 4 ? c : 0);
            const uint32_t i = 8*r+j;
            tile[i] = v;
            tile[i+128] = v;
            tile[i+256] = v;
            tile[i+384] = v ^ signs;
        }
    }
    // The push that follows writes a register, which can overtake the words on their way to the L1. Once the last can be read, all are there.
    [[maybe_unused]] const uint32_t last = tile[511];
#ifdef __riscv
    asm volatile("and x0, x0, %0" : : "r"(last) : "memory");
#endif
}
