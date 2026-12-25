#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/topk_xl.h"

#ifdef TRISC_MATH
namespace {
inline void pad_tail(int count) {
    _llk_math_eltwise_sfpu_start_(0);
    for (int i = 2*(count/64); i < 64; ++i) {
        sfpi::vInt bits = sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>();
        v_if (sfpi::vConstTileId >= count - ((i/2)*64 + i%2)) { bits = 0xff800000u; }
        v_endif;
        sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>() = bits;
    }
    _llk_math_eltwise_sfpu_done_();
}
} // namespace
#endif

void kernel_main() {
    compute_kernel_hw_startup(0, 16);
    if (!get_arg_val<uint32_t>(0)) return;
    cb_wait_front(9, 1);
    const uint32_t count = read_tile_value(9, 0, 0);
    cb_pop_front(9, 1);
    if (!count) return;
    cb_wait_front(0, 2);
    copy_init(0);
    tile_regs_acquire();
    copy_tile(0, 0, 0);
    copy_tile(0, 1, 1);
    cb_pop_front(0, 2);
    topk_xl_init<2048>();
    if (count < 2048) MATH((pad_tail(count)));
    topk_xl_local_sort<2048>(0, false);
    tile_regs_commit();
    cb_reserve_back(16, 2);
    tile_regs_wait();
    pack_tile(0, 16);
    pack_tile(1, 16);
    tile_regs_release();
    cb_push_back(16, 2);
}
