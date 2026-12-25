#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"

// Of a receiver: adds up a tile of every card in FP32, in their order, one sum after the other. Those of the other cards stand where they have come
// to in L1 (nn_wire.hpp), and nn_wire_land.cpp says when they are there.
namespace {
constexpr uint32_t cards = NN_CARDS, others = cards-1, together = NN_TOGETHER, whole = together*NN_BYTES+64;       // bytes of a packet, with its stamp
constexpr uint32_t receivers = NN_ALL-NN_WIDE, tiles = NN_TILES, packets = (tiles+together-1)/together;            // from each card
constexpr uint32_t cb_room = 0, cb_own = 1, cb_there = 2, cb_sum = 16;

#ifdef TRISC_MATH
inline void add() {                                         // tiles 0..cards-1 of DST, into tile 0
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 32; ++i) {
        sfpi::vFloat x = sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
#pragma GCC unroll 4
        for (uint32_t c = 1; c < cards; ++c) x += sfpi::vFloat(sfpi::dst_reg[32*c+i].mode<sfpi::DataLayout::F32>());
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(cb_own, cb_sum);
    copy_init(cb_own);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    const uint32_t me = *reinterpret_cast<const volatile uint32_t*>(get_common_arg_val<uint32_t>(0));
    [[maybe_unused]] uint32_t room = 0, turn = 0;
    UNPACK((room = get_local_cb_interface(cb_room).fifo_rd_ptr << cb_addr_shift));
    for (uint32_t n = NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x()-NN_WIDE; n < packets; n += receivers, ++turn) {
        const uint32_t left = tiles-n*together, many = left < together ? left : together;
        cb_wait_front(cb_there, 1);
        cb_wait_front(cb_own, together);
        cb_reserve_back(cb_sum, together);
        for (uint32_t t = 0; t < many; ++t) {
            tile_regs_acquire();
            for (uint32_t c = 0; c < cards; ++c) {
                if (c == me) {
                    copy_tile(cb_own, t, c);
                    continue;
                }
                UNPACK((get_local_cb_interface(cb_room).fifo_rd_ptr =
                            (room+(turn*others+c-(c > me))*whole+(together-many+t)*NN_BYTES) >> cb_addr_shift));
                copy_tile(cb_room, 0, c);
            }
            MATH((add()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sum);
            tile_regs_release();
        }
        cb_push_back(cb_sum, together);
        cb_pop_front(cb_own, together);
        cb_pop_front(cb_there, 1);
    }
}
