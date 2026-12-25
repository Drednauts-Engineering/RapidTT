#pragma once
// A card lowers its clock while it has taken more than 300 W on the average. If that goes on at the lowest clock, or if it takes more than 600 W ten times
// in a row, its firmware asks the kernels to do a third of the products: with an odd number in L1, which matmul_block() of TT-Metal looks at. Whoever has
// products of his own calls this after some of them. It waits until they are done and then twice as long again: whoever counts from when he has asked the FPU for
// them waits while it works, and does half of them. NOPs behind each product are no way either: the RISC-V needs three clocks for one in a loop.
#include "api/compute/matmul.h"
#ifdef TRISC_MATH
// Apart from the kernel, so that this is as it would be without it but for a load and a branch
inline __attribute__((noinline, cold)) void wait_for_twice(uint32_t clocks) {
    ckernel::tensix_sync();
    ckernel::wait(2*clocks);
}
inline __attribute__((always_inline)) void obey_throttle(uint32_t clocks) {             // that the FPU needs for these products
    if (*ckernel::throttle_ptr & 1) wait_for_twice(clocks);
}
#endif
