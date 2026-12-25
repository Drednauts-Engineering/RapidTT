#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "internal/tt-1xx/cache.h"
#include "nn_mark.hpp"
#include "nn_route_chunk.hpp"
#include "nn_route_chunk_choose.hpp"
#include "nn_route_math.hpp"

// The logits of all experts for the rows of a core, from them the scores to choose by, a part of the choices, and then the weights of what all
// have chosen.
using namespace route;

namespace {
void begin() { tile_regs_acquire(); }
void end(uint32_t cb, uint32_t tiles, uint32_t to = 0) {
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t i = 0; i < tiles; ++i) pack_tile<true>(i, cb, to+i);
    tile_regs_release();
}

// The columns first..first+many-1 of the matrix
void multiply(uint32_t first, uint32_t many) {
    matmul_block_init(cb_x, cb_matrix, 0, many);
    cb_reserve_back(cb_logits, many*laps);
    begin();
    for_blocks(first, [](uint32_t many, uint32_t k, uint32_t deep) __attribute__((always_inline)) {
        cb_wait_front(cb_matrix, block);
        cb_wait_front(cb_x, (k+deep)*laps);
        for (uint32_t j = 0; j < deep; j += page)
            for (uint32_t lap = 0; lap < laps; ++lap)
                matmul_block_k(cb_x, cb_matrix, (k+j)*laps+lap*page, j*many, lap*many, 0, many, 1, 1, page, many);
        cb_pop_front(cb_matrix, block);
    });
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t lap = 0; lap < laps; ++lap)
        for (uint32_t c = 0; c < many; ++c) pack_tile<true>(lap*many+c, cb_logits, c*laps+lap);
    tile_regs_release();
    cb_push_back(cb_logits, many*laps);
}

// Where the logits of a column begin. Those of a router with a bias are not needed any more behind its scores.
constexpr uint32_t logits_of(uint32_t first) { return NN_BIAS ? 0 : first*laps; }

// What the experts of the columns first..first+many-1 are chosen by
void score_of(uint32_t first, uint32_t many) {
    cb_reserve_back(cb_scores, step*many*laps);
    if constexpr (NN_BIAS) {
        cb_wait_front(cb_bias, columns);
        for (uint32_t i = 0; i < many*laps; ++i) {
            begin();
            copy_init(cb_logits);
            copy_tile(cb_logits, logits_of(first)+i, 0);
            copy_init(cb_bias);
            copy_tile(cb_bias, first+i/laps, 1);
            MATH((score<true>()));
            MATH((name(0, first+i/laps)));
            end(cb_scores, step, step*i);
        }
        copy_init(cb_logits);
    } else {
        begin();
        for (uint32_t i = 0; i < many*laps; ++i) {
            copy_tile(cb_logits, logits_of(first)+i, i);
            MATH((name(i, first+i/laps)));
        }
        end(cb_scores, many*laps);
    }
    cb_push_back(cb_scores, step*many*laps);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_matrix, cb_logits);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
    for (uint32_t c = 0; c < all; c += wide) {
        const uint32_t many = least(all-c, wide), some = c < columns ? least(columns-c, wide) : 0;     // of the experts
        multiply(c, many);
        PACK((nn::mark(1+(c+wide >= all))));
        cb_wait_front(cb_logits, logits_of(c)+many*laps);
        reconfig_full_operand_srca(cb_matrix, cb_logits);               // all that follows goes to DST with its 32 bits
        copy_init(cb_logits);
        if (some) score_of(c, some);
        if (some < many) {
            cb_reserve_back(cb_gate, laps);
            begin();
            for (uint32_t lap = 0; lap < laps; ++lap) {
                copy_tile(cb_logits, logits_of(c)+some*laps+lap, lap);
                MATH((score<false>(lap)));
            }
            end(cb_gate, laps);
            cb_push_back(cb_gate, laps);
        }
        if (NN_BIAS) cb_pop_front(cb_logits, many*laps);
        if (c+wide < all) reconfig_full_operand_srca(cb_logits, cb_matrix);
    }

    // The unpacker says where things are, and when the scores are there.
    cb_wait_front(cb_scores, step*columns*laps);
    const Places at = {get_tile_address(cb_scores, 0), get_tile_address(cb_logits, 0), get_tile_address(cb_values, 0),
                       get_tile_address(cb_out, 0), get_tile_address(cb_done, 0)};
    invalidate_l1_cache();
    UNPACK((choose_mine(at, 2)));
    MATH((choose_mine(at, 3)));
    PACK((choose_mine(at, 4)));
    PACK((nn::mark(3)));

    cb_wait_front(cb_values, laps);
    cb_reserve_back(cb_shares, laps);
    begin();
    for (uint32_t lap = 0; lap < laps; ++lap) {
        copy_tile(cb_values, lap, lap);
        MATH((weigh<32>(get_common_arg_val<uint32_t>(0), lap)));
    }
    end(cb_shares, laps);
    cb_push_back(cb_shares, laps);
    PACK((nn::mark(4)));
}
