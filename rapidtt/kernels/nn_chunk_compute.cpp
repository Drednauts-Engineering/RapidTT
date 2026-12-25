#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "nn_chunk.hpp"
#include "nn_fpu.hpp"
#include "nn_act.hpp"
#ifdef NN_STRIPS
#include "api/compute/tile_move_copy.h"
#endif

using namespace chunk;

// matmul_block() has the RISC-V tell the unpackers for every tile of x where it and its weights are, and five instructions move the address of
// the weights on for each tile: longer than the FPU needs for the one phase of a product. Here one instruction adds to an address. One run takes
// `block` tiles of a row of x, which stand one behind the other, and behind each of them the weights of its row.
#ifdef TRISC_UNPACK
namespace flow {
constexpr uint32_t w_base = THCON_SEC0_REG3_Base_address_ADDR32, x_base = THCON_SEC1_REG3_Base_address_ADDR32;
uint32_t next_x = 0, last_w = 0, step_x, step_w;        // where x goes on, where the last weights began, and the units of 16 bytes of a tile

inline void init() {
    step_x = get_local_cb_interface(cb_x).fifo_page_size, step_w = get_local_cb_interface(cb_w).fifo_page_size;
    volatile uint32_t* cfg = get_cfg_pointer();
    cfg[SCRATCH_SEC0_val_ADDR32] = beside*step_w, cfg[SCRATCH_SEC1_val_ADDR32] = step_x;
    // Column after column: from behind the last one to the next row in the first one. The last tile of a run does without the step to the one beside it,
    // and so this ends where the run began. Row after row: from the end of a run to its begin.
    cfg[SCRATCH_SEC2_val_ADDR32] = (upright-weights)*step_w;
    load_replay_buf(0, 7, [] {
        TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 1, x_base);
        TTI_UNPACR(SrcA, 0, 0, 0, 0, 1 /*Set OvrdThreadId*/, 1 /*Set Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 0, w_base);
        TTI_NOP;                                        // it takes two clocks
        TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 2, w_base);
        TTI_NOP;
    });
    ckernel_template run(block, columns, TT_OP_REPLAY(2, 3, 0, 0));
    run.set_start_op(TT_OP_REPLAY(0, 2, 0, 0));
    if constexpr (upright) run.set_end_op(TT_OP_REPLAY(5, 2, 0, 0)), run.set_last_outer_loop_instr(TT_OP_REPLAY(2, 1, 0, 0));
    run.program();
}

// x, w: tiles from the front of the buffers on.
inline void row(uint32_t x, uint32_t w) {
    const auto& all = get_local_cb_interface(cb_w);
    const uint32_t from = get_local_cb_interface(cb_x).fifo_rd_ptr-1+x*step_x, begin = all.fifo_rd_ptr+w*step_w;
    const uint32_t weights_from = begin-1-(begin < all.fifo_limit ? 0 : all.fifo_size);         // those of a pass can go around the end of the buffer
    if (from == next_x && weights_from == last_w) {
        if constexpr (!upright) {
            TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 2, w_base);
            TTI_NOP;
        }
    } else if (from == next_x && weights_from == last_w+weights*step_w) {
        for (uint32_t c = 0; upright && c < columns; ++c) {
            TTI_CFGSHIFTMASK(1, 3, 32-1, 0, 0, w_base);
            TTI_NOP;
        }
    } else {
        volatile uint32_t* cfg = get_cfg_pointer();
        while (semaphore_read(semaphore::UNPACK_SYNC)) {}               // all runs so far have taken their addresses
        cfg[w_base] = weights_from, cfg[x_base] = from;
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    }
    while (semaphore_read(semaphore::UNPACK_SYNC) > 3) {}
    semaphore_post(semaphore::UNPACK_SYNC);
    ckernel_template::run();
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    next_x = from+block*step_x, last_w = weights_from;
}
}  // namespace flow
#endif

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w, cb_y);
    fpu::init<true>(cb_x, cb_w, columns, block);
    UNPACK((flow::init()));
    act::init();
    if constexpr (strips > 1) pack_reconfig_data_format(cb_y, cb_sums);
    for (uint32_t pass = 0; pass < passes*strips; ++pass)
        for (uint32_t turn = 0; turn < turns; ++turn) {
            const bool last = turn+1 == turns;          // of these weights: then there is room for the next ones
            tile_regs_acquire();
#ifdef NN_STRIPS
            const uint32_t strip = passes == 1 ? pass : pass%strips;
            if (passes > 1 && pass && !strip && !turn) pack_reconfig_data_format(cb_y, cb_sums);
            if (strip) {
                // The old sums go straight into DST. Continue with the very next input, in the same order as with all weights in L1.
                cb_wait_front(cb_sums, rows*columns);
                // row() queues several blocks on unpack context 0. Its address must not change while any of them is using it.
                UNPACK((ckernel::unpacker::wait_for_idle()));
                reconfig_data_format_srca(cb_w, cb_sums);
                copy_init(cb_sums);
                copy_block(cb_sums, 0, 0, rows*columns);
                cb_pop_front(cb_sums, rows*columns);
                reconfig_data_format_srca(cb_sums, cb_w);
                fpu::init<true>(cb_x, cb_w, columns, block);
                UNPACK((flow::next_x = 0, flow::init()));
            }
#endif
            for (uint32_t b = 0; b < blocks/strips; ++b) {
                const uint32_t at = last ? 0 : b*weights;
                cb_wait_front(cb_x, piece);
                cb_wait_front(cb_w, at+weights);
                for (uint32_t r = 0; r < rows; ++r) {
                    UNPACK((flow::row(r*block, at)));
                    fpu::products<true>(r*columns, columns, block);
                }
                cb_pop_front(cb_x, piece);
                if (last) cb_pop_front(cb_w, weights);
            }
#ifdef NN_STRIPS
            if (strip+1 < strips) {
                tile_regs_commit();
                cb_reserve_back(cb_sums, rows*columns);
                tile_regs_wait();
                for (uint32_t t = 0; t < rows*columns; ++t) pack_tile(t, cb_sums);
                tile_regs_release();
                cb_push_back(cb_sums, rows*columns);
                continue;
            }
            if (!turn) pack_reconfig_data_format(cb_sums, cb_y);
#endif
            const auto activate = [] { for (uint32_t t = 0; t < rows*columns; t += operands) act::tile<true>(t, t+1); };
            if constexpr (!NN_SPLIT) activate();
            tile_regs_commit();
            cb_reserve_back(cb_y, rows*outputs);
            tile_regs_wait();
            if constexpr (NN_SPLIT) activate();
            if constexpr (NN_SPLIT && NN_ACT) PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t t = 0; t < rows*outputs; ++t) pack_tile(t*operands, cb_y);
            tile_regs_release();
            cb_push_back(cb_y, rows*outputs);
        }
}
