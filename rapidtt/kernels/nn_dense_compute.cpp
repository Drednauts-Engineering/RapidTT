#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "nn_dense.hpp"
#include "nn_fpu.hpp"
#include "nn_act.hpp"
#include "nn_mark.hpp"
#if NN_K
#include "nn_pick.hpp"
#endif

// The sums over all inputs stay in DST, with 32 bits, until the columns of a group are done.
using namespace dense;

namespace {
inline void wait_for(uint32_t rows) {                   // of the input
    for (uint32_t noc = 0; noc < 2; ++noc)
        if (const uint32_t n = arrived(noc, rows)) cb_wait_front(cb_x+noc, n);
}

// Tiles 0, step, 2*step... of DST are the next ones of the line.
inline void write(uint32_t count, uint32_t step) {
    tile_regs_commit();
    cb_reserve_back(cb_y, count);
    tile_regs_wait();
    for (uint32_t t = 0; t < count; ++t) pack_tile(t*step, cb_y);
    tile_regs_release();
    cb_push_back(cb_y, count);
}

// The same when a pair is on two cores.
inline void write_halves() {
    const bool left = (NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x())%2 == 0;
    for (uint32_t c = !left; c+1 < columns; c += 2) act::tile<NN_TALL>(c, c+1);
    if (left) {
        cb_wait_front(cb_other, 1);
        reconfig_data_format_srca(cb_other);
        reconfig_tile_shape_srca(cb_other);             // faces of 8 rows, too, and not of 16 like those of the weights
        copy_init(cb_other);
        copy_tile(cb_other, 0, columns);
        act::init();
        act::tile<NN_TALL>(columns-1, columns);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t c = !left; c < columns; c += 2) pack_tile(c, cb_y);
    if (!left) {                                        // last, for there is no way back: pack_reconfig_data_format() takes a tile of 8 rows
        pack_reconfig_data_format(cb_gift);             // in BFP8 for one of 16, with twice as many exponents
        pack_tile(0, cb_gift);
        cb_push_back(cb_gift, 1);
    }
    tile_regs_release();
    cb_push_back(cb_y, outputs(left));
}

// The sums of a part of the inputs, for the core that has the first part, and there those of all others
inline void give() {
    tile_regs_commit();
    cb_reserve_back(cb_gift, columns);
    tile_regs_wait();
    for (uint32_t c = 0; c < columns; ++c) pack_tile(c, cb_gift);
    tile_regs_release();
    cb_push_back(cb_gift, columns);
}
inline void take() {
    static_assert(folds == 1 || (folds*columns <= 8 && operands == 1));
    cb_wait_front(cb_other, (folds-1)*columns);
    reconfig_data_format_srca(cb_other);
    reconfig_tile_shape_srca(cb_other);                 // faces of 8 rows, too, and not of 16 like those of the weights
    copy_init(cb_other);
    for (uint32_t t = 0; t < (folds-1)*columns; ++t) copy_tile(cb_other, t, columns+t);
    add_binary_tile_init();
    for (uint32_t t = 0; t < (folds-1)*columns; ++t) add_binary_tile(t%columns, columns+t, t%columns);
    act::init();
}
}  // namespace

void kernel_main() {
    nn::mark(0);
#if NN_COMPUTES
    // Where the inputs of this core begin
    const uint32_t part = folds > 1 ? (NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x()-NN_FIRST)/first_ones*used(0) : 0;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_w(0, 0), part ? cb_gift : cb_y);
    fpu::init<NN_TALL>(cb_x, cb_w(0, 0), width, 1);
#if NN_TWO & 1
    UNPACK((fpu::two_bits(cb_w(0, 0))));
#endif
#if NN_RING
    UNPACK(({                                           // the buffer of the weights is the ring, from the first block of this matrix on
        constexpr uint32_t bytes = NN_RING/(tiles*NN_SIZE0)*(tiles*NN_SIZE0);
        auto& cb = get_local_cb_interface(cb_w(0, 0));
        cb.fifo_size = bytes >> cb_addr_shift;
        cb.fifo_limit = (get_common_arg_val<uint32_t>(0)+bytes) >> cb_addr_shift;
        cb.fifo_rd_ptr = get_common_arg_val<uint32_t>(1) >> cb_addr_shift;
    }));
#endif
    act::init();
#if NN_K
    pick::init();
#endif
    nn::Span weights;
    uint32_t turn = 0;                                  // blocks of weights that have been used
    for (uint32_t at = 0, last = width; at < columns; at += width) {
        const uint32_t wide = columns-at < width ? columns-at : width;
        tile_regs_acquire();
        for (uint32_t input = 0, base = part; input < inputs; base += rows[input], ++input) {
            if (inputs == 2) reconfig_data_format_srca(cb_w(1-input, 0), cb_w(input, 0));
            if (inputs == 2 || wide != last) {
#if NN_TWO                                              // both say that they have four bits
                if (inputs == 2 && !(NN_TWO >> input & 1)) UNPACK((llk_unpack_reconfig_data_format_srca<DST_ACCUM_MODE, p_dim_stride_target::IGNORE>(cb_w(input, 0))));
#endif
                fpu::init<NN_TALL>(cb_x, cb_w(input, 0), wide, 1);
#if NN_TWO
                if (NN_TWO >> input & 1) UNPACK((fpu::two_bits(cb_w(input, 0))));
#endif
                act::init();
                last = wide;
            }
            for (uint32_t row = 0; row < used(input); row += block, ++turn) {
                const uint32_t w = cb_w(input, turn%2), high = used(input)-row < block ? used(input)-row : block;
                weights.begin();
                cb_wait_front(w, tiles);
                weights.end();
                for (uint32_t k = 0, steps; k < high; k += steps) {     // as many inputs at once as are in the same piece
                    const uint32_t from = when(base+row+k), left = portion-from%portion, rest = of_part-(base+row+k)%of_part;
                    steps = left < high-k ? left : high-k;
                    if (steps > rest) steps = rest;
                    wait_for(from+steps);
                    if (turn == 0 && k == 0) nn::mark(1);
                    UNPACK(({
                        const uint32_t cb = cb_x+from/portion%2;
                        get_local_cb_interface(cb).fifo_rd_ptr += stamps(from) >> cb_addr_shift;
                        for (uint32_t s = 0; s < steps; ++s) llk_unpack_AB_matmul(cb, w, inside(from)+s, (k+s)*wide, wide, 1, 1);
                        get_local_cb_interface(cb).fifo_rd_ptr -= stamps(from) >> cb_addr_shift;
                    }));
                    fpu::products<NN_TALL>(0, wide, steps);
                }
                cb_pop_front(w, tiles);
            }
        }
        if constexpr (halves) {
            write_halves();
            continue;
        }
        if constexpr (folds > 1) {
            if (part) {
                give();
                continue;
            }
            take();
        }
        for (uint32_t c = 0; c < wide; c += operands) act::tile<NN_TALL>(c, c+1);
#if NN_K
        pick::group(at);
#else
        write(wide/operands, operands);
#endif
    }
    nn::mark(3, weights);
#if NN_RING
    for (; turn < NN_STORED0/block; ++turn) {           // zeros behind the rows
        cb_wait_front(cb_w(0, 0), tiles);
        cb_pop_front(cb_w(0, 0), tiles);
    }
#endif
#else
    // Zeros where the line has no matrix.
    compute_kernel_hw_startup(cb_x, cb_x, cb_y);
    for (uint32_t at = 0; at < each; at += 8) {
        tile_regs_acquire();
        write(each-at < 8 ? each-at : 8, 1);
    }
#endif
    nn::mark(2);
}
