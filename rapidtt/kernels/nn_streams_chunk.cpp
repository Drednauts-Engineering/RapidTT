#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "nn_mark.hpp"
#include "nn_streams_chunk.hpp"
#include "nn_streams_math.hpp"

// The residual streams of a chunk (nn/streams.py), in BF16 in GDDR. For its columns of a row of 32 x 32 tiles a core writes all streams, mixes them,
// and adds up the squares of the mix, a column after the other. With the sums of all columns it goes over the mix again and divides.
using namespace streams;

namespace {
constexpr uint32_t cb_sum = split > 1 ? cb_all : cb_squares;
constexpr uint32_t cb_half = kept ? cb_out : cb_mixes;                  // one in BF16 that is there
}

void kernel_main() {
    const Share mine(NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x());
    compute_kernel_hw_startup(cb_in, cb_half);
    rsqrt_tile_init();
    copy_init(cb_in);
    if (reads) cb_wait_front(cb_scales, reads*most);
    for (uint32_t t = 0; t < mine.tall; ++t) {
        cb_reserve_back(cb_mixes, reads*most);          // a CB takes only equal parts
        cb_reserve_back(cb_squares, 1);
        for (uint32_t c = 0; c < mine.wide; ++c) {
            cb_wait_front(cb_in, given);
            tile_regs_acquire();
#if !NN_START
            for (uint32_t s = 0; s < count; ++s) copy_tile(cb_in, s, s);
#endif
            copy_tile(cb_in, given-1, 3);
            for (uint32_t s = 0; s < count; ++s) MATH((write(s, argument(s), argument(count+s))));
            for (uint32_t r = 0; r < reads; ++r)
                MATH((read<true>(r, argument(shares+3*r), argument(shares+3*r+1), argument(shares+3*r+2))));
            tile_regs_commit();
            cb_pop_front(cb_in, given);
            if constexpr (kept) cb_reserve_back(cb_out, count);
            tile_regs_wait();
            if constexpr (kept) for (uint32_t s = 0; s < count; ++s) pack_tile(s, cb_out);
            for (uint32_t r = 0; r < reads; ++r) pack_tile<true>(4+r, cb_mixes, r*most+c);
            if constexpr (reads) {
                pack_reconfig_data_format(cb_half, cb_squares);
                if (c) pack_reconfig_l1_acc(1);
                pack_tile<true>(6, cb_squares, 0);
                if (c) pack_reconfig_l1_acc(0);
                pack_reconfig_data_format(cb_squares, cb_half);
            }
            tile_regs_release();
            if constexpr (kept) cb_push_back(cb_out, count);
        }
        if (!t) PACK((nn::mark(1)));
        if constexpr (!reads) continue;
        cb_push_back(cb_mixes, reads*most);
        cb_push_back(cb_squares, 1);

        cb_wait_front(cb_sum, split);
        cb_reserve_back(cb_rms, 1);
        reconfig_data_format_srca(cb_in, cb_sum);
        copy_init(cb_sum);
        pack_reconfig_data_format(cb_half, cb_rms);
        tile_regs_acquire();
        for (uint32_t i = 0; i < split; ++i) copy_tile(cb_sum, i, i);
        MATH((invert<split>(reads, argument(ends), argument(ends+1))));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rms);
        tile_regs_release();
        cb_push_back(cb_rms, 1);
        cb_pop_front(cb_sum, split);

        cb_wait_front(cb_rms, 1);
        cb_wait_front(cb_mixes, reads*most);
        for (uint32_t r = 0; r < reads; ++r) {
            pack_reconfig_data_format(r ? cb_lines : cb_rms, cb_lines+r);
            for (uint32_t first = 0; first < mine.wide; first += together) {
                const uint32_t n = mine.wide-first < together ? mine.wide-first : together;
                cb_reserve_back(cb_lines+r, together);
                tile_regs_acquire();
                copy_tile(cb_rms, 0, 0);
                reconfig_data_format_srca(cb_rms, cb_mixes);
                copy_init(cb_mixes);
                for (uint32_t i = 0; i < n; ++i) copy_tile(cb_mixes, r*most+first+i, 1+i);
                copy_init(cb_scales);
                for (uint32_t i = 0; i < n; ++i) copy_tile(cb_scales, r*most+first+i, 4+i);
                reconfig_data_format_srca(cb_scales, cb_rms);
                copy_init(cb_rms);
                for (uint32_t i = 0; i < n; ++i) MATH((norm(r, i)));
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < n; ++i) pack_tile(1+i, cb_lines+r);
                tile_regs_release();
                cb_push_back(cb_lines+r, together);
            }
        }
        pack_reconfig_data_format(cb_lines+reads-1, cb_half);
        cb_pop_front(cb_rms, 1);
        cb_pop_front(cb_mixes, reads*most);
        reconfig_data_format_srca(cb_rms, cb_in);
        copy_init(cb_in);
        if (!t) PACK((nn::mark(2)));
    }
    PACK((nn::mark(3)));
}
