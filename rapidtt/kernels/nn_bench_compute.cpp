// For tests/test_nn_bench.py: an empty program, one that keeps the L1 of its core busy while the mover receives (nn_bench.cpp, 7), or products (8).
#include "api/compute/common.h"
#if NN_KIND == 7
#include "api/compute/eltwise_binary.h"

namespace {
enum : uint32_t { BANK = 126, ORDER };                      // words of the table
constexpr uint32_t stop = 1u << 31;
inline volatile tt_l1_ptr uint32_t* words(uint32_t address) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); }
inline volatile tt_l1_ptr uint32_t* table() { return words(get_common_arg_val<uint32_t>(0)); }

// What the mover of the core has said, for all three processors at the same point of their programs.
inline uint32_t order() {
#ifdef TRISC_UNPACK
    uint32_t now;
    do ckernel::invalidate_data_cache();
    while (!(now = table()[ORDER]));
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, now);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, now);
    return now;
#else
    return ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
#endif
}
}

void kernel_main() {
    compute_kernel_hw_startup(3, 4, 5);
    add_init(3, 4);
    for (uint32_t now; (now = order()) != stop;) {
        if (now & 1) {                                      // both unpackers and the packer
            for (uint32_t k = 0; k < 16; ++k) {
                tile_regs_acquire();
                for (uint32_t i = 0; i < 4; ++i) add_tiles(3, 4, i, i, i);
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < 4; ++i) pack_tile<true>(i, 5, i);
                tile_regs_release();
            }
        }
        if (now & 2) {                                      // stores of all three to the same bank of L1, for a while. Each takes it for five clocks
            const auto bank = words(table()[BANK])+4*(*words(RISCV_DEBUG_REG_WALL_CLOCK_L)/1024%16);
            for (uint32_t i = 0; i < 64; ++i) bank[64*i+COMPILE_FOR_TRISC] = i;
        }
    }
}
#elif NN_KIND == 8
// Products of tiles that are in L1: sums over 8 times the NN_DEEP inputs of X, for a row of 6 outputs, which go to Y. That is the fastest way: all
// products of an input are one MOP. From one call of matmul_block_k to the next it takes at least `period` clocks.
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t columns = 6;
    const auto word = [](uint32_t address) { return reinterpret_cast<volatile uint32_t*>(address); };
    const auto table = word(get_common_arg_val<uint32_t>(0)), clock = word(RISCV_DEBUG_REG_WALL_CLOCK_L);
    const auto held = word(MEM_L1_ARC_FW_SCRATCH);          // odd: matmul_block has to be slow (matmul.h of TT-Metal)
    const uint32_t sums = get_common_arg_val<uint32_t>(1), period = get_common_arg_val<uint32_t>(2), begin = *clock;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    matmul_block_init<true>(0, 1, 0, columns, 1, NN_DEEP);
    MATH((table[0] = 0));
    for (uint32_t i = 0, due = 0; i < sums; ++i) {
        tile_regs_acquire();
        MATH(({
            ckernel::invalidate_data_cache();
            if (*held & 1) table[0] = i+1;                  // the last sum of this program that was
        }));
        for (uint32_t k = 0; k < 8; ++k) {
            matmul_block_k<true>(0, 1, 0, 0, 0, 0, columns, 1, NN_DEEP, NN_DEEP, columns);
            MATH(({ for (due += period; *clock-begin < due;) {} }));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < columns; ++t) pack_tile<true>(t, 2, t);
        tile_regs_release();
    }
}
#else
void kernel_main() {}
#endif
