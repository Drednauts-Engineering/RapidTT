// What comes before the layers (nn/patches.py):
//     x = pixels @ embed + places @ table         and with some releases      x = norm(x)*scale+shift
// The first line is one matrix. Its inputs are the pixels of a patch, how much a patch takes of each row of the table, and the ones of a bias. The
// second one is a small matrix for every two columns of x: the scale on its diagonal, and below it the shift.
#include "nn_patch.hpp"

namespace {
using namespace patch;
constexpr uint32_t cb_in = 0, cb_raw = 4, cb_out = 16;
constexpr uint32_t inputs = NN_INPUTS;              // tiles
constexpr bool normed = NN_NORMED;

// Two columns of x are done.
inline void give(uint32_t rows) {
    cb_reserve_back(cb_out, 2*rows);
    tile_regs_wait();
    PACK((round_tiles<8>(2*rows)));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t i = 0; i < 2*rows; ++i) pack_tile(i, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, 2*rows);
}
}  // namespace

void kernel_main() {
    const uint32_t group = group_of(me()), passes = common(PASSES), tiles = record(group, TILES);
    const uint32_t first = record(group, X), last = record(group, X+1);
    const float eps = __builtin_bit_cast(float, common(EPSILON));
    constexpr uint32_t cb_sum = normed ? cb_raw : cb_out;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in, cb_weights, cb_sum);
    sfpu_for_packer();
    Stream weights{cb_weights};
    for (uint32_t pass = 0; pass < passes; ++pass) {
        cb_wait_front(cb_rows, 1);
        const uint32_t rows = read_tile_value(cb_rows, 0, 0);
        cb_pop_front(cb_rows, 1);
        if (rows == none) return;
        if (!rows) {
            weights.skip(tiles);
            continue;
        }
        cb_wait_front(cb_in, together*inputs);
        multiply_init(cb_in);
        if constexpr (normed) {
            pack_reconfig_data_format(cb_raw);
            cb_reserve_back(cb_raw, together*width);
        }
        for (uint32_t c = first; c < last; c += 2) {
            tile_regs_acquire();
            multiply(cb_in, inputs, rows, weights, inputs);
            tile_regs_commit();
            if constexpr (normed) {
                tile_regs_wait();
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t i = 0; i < 2; ++i) pack_tile<true>(2*r+i, cb_raw, r*width+c+i);
                tile_regs_release();
            } else {
                give(rows);
            }
        }
        cb_pop_front(cb_in, together*inputs);
        if constexpr (normed) {
            cb_push_back(cb_raw, together*width);
            cb_wait_front(cb_raw, together*width);
            normalize<8>(cb_raw, group, rows, first, last, eps, cb_weights);
            cb_pop_front(cb_raw, together*width);
            reconfig_data_format(cb_raw, cb_weights, cb_in, cb_h);
            pack_reconfig_data_format(cb_out);
            multiply_init(cb_h);
            for (uint32_t c = first; c < last; c += 2) {
                tile_regs_acquire();
                multiply(cb_h, width+bias, rows, weights, 2, c);
                multiply(cb_h, width+bias, rows, weights, bias, width);
                tile_regs_commit();
                give(rows);
            }
            cb_pop_front(cb_h, together*(width+bias));
            reconfig_data_format_srcb(cb_h, cb_in);
        }
        weights.end();
    }
}
