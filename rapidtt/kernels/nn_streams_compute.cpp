#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "nn_mark.hpp"
#include "nn_streams_math.hpp"
#if NN_PREFIX
#include "nn_sum.hpp"
#endif

using namespace streams;

#ifdef TRISC_MATH
namespace {
inline void write_all() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 3
    for (uint32_t s = 0; s < count; ++s) update(s, argument(s), argument(count+s));
    _llk_math_eltwise_sfpu_done_();
}

// Take column 0 after across(), as the mover used to do. Put the eight answers of each read in the first row of this face,
// for a single write from the packer. Each pair of lanes takes four answers: a and b take the first two, c and d the other two.
inline void message() {
    _llk_math_eltwise_sfpu_start_(0);
    vFloat a = load(192);
    v_if ((sfpi::vConstTileId & 4) != 0) { a = load(194); }
    v_endif;
    if constexpr (reads == 2) {
        v_if ((sfpi::vConstTileId & 12) == 8) { a = load(193); }
        v_endif;
        v_if ((sfpi::vConstTileId & 12) == 12) { a = load(195); }
        v_endif;
    }
    vFloat b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    v_if ((sfpi::vConstTileId & 2) != 0) { a = c; b = d; }
    v_endif;
    store(192, a);
    store(193, b);
    _llk_math_eltwise_sfpu_done_();
}

// The root: add all pairs in a single visit to DST. Keep the same sums within a face and then between faces.
sfpi_inline vFloat of_face(uint32_t i) {
    return ((load(i)+load(i+2))+load(i+4))+load(i+6);
}

inline void gather() {
    static_assert(pairs <= 8);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 2
    for (uint32_t odd = 0; odd < 2; ++odd) {
        vFloat sum = of_face(odd);
#pragma GCC unroll 16
        for (uint32_t f = 1; f < faces; ++f) sum = of_face(32*(f/2)+8*(f%2)+odd)+sum;
        store(32+odd, sum);
    }
    _llk_math_eltwise_sfpu_done_();
}

inline void invert(float width, float eps) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 2
    for (uint32_t odd = 0; odd < 2; ++odd)
        store(32+odd, ckernel::sfpu::_calculate_sqrt_body_<false, true>(down(load(32+odd))*width+eps));
    // Of each four answers the first two move one lane right, the other two stay: they now stand in one column.
    vFloat x = load(32);
    v_if ((sfpi::vConstTileId & 16) != 0) { x = load(33); }
    v_endif;
    const vFloat shifted = sfpi::subvec_shflror1(x);
    v_if ((sfpi::vConstTileId & 32) == 0) { x = shifted; }
    v_endif;
    store(32, sfpi::as<vFloat>(sfpi::as<sfpi::vInt>(x) | 1));       // same low bit as in the word that used to signal its arrival
    store(34, 1.f);                                                // the four streams of a packet each get a mark
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

namespace {
inline void at_root() {
    compute_kernel_hw_startup(cb_parts, cb_inverses);
    copy_init(cb_parts);
    rsqrt_tile_init();
    for (uint32_t b = 0; b < blocks; ++b) {
        tile_regs_acquire();
        cb_wait_front(cb_parts, pairs);
        for (uint32_t t = 0; t < pairs; ++t) copy_tile(cb_parts, t, t);
        cb_pop_front(cb_parts, pairs);
        MATH((gather()));
        MATH((invert(argument(ends), argument(ends+1))));
        tile_regs_commit();
        cb_reserve_back(cb_inverses, 1);
        tile_regs_wait();
        pack_tile(1, cb_inverses);
        tile_regs_release();
        cb_push_back(cb_inverses, 1);
        PACK((nn::mark(3)));
    }
}
}  // namespace

void kernel_main() {
    const uint32_t index = NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x();
    if (index >= root) {
#if NN_PREFIX
        UNPACK((nn::sum::next(2)));                         // only the line has a part in the sum, but all unpackers count it
#if NN_LETTER
        if (index == NN_LETTER) UNPACK((nn::sum::next(0))); // NoC 0 of this core writes a letter instead of counting this sum
#endif
#endif
        if (index == root) at_root();
        return;
    }
#if NN_PREFIX
    compute_kernel_hw_startup(nn::sum::cb_part, nn::sum::cb_line);
    copy_init(nn::sum::cb_part);
    nn::sum::add();
    cb_reserve_back(cb_update, each);
    cb_push_back(cb_update, each);
    pack_reconfig_data_format(nn::sum::cb_line, cb_kept);
    pack_init(cb_kept);
    if constexpr (!big) reconfig_full_operand_srca(NN_START ? cb_update : cb_state);  // two half faces become one
#else
    compute_kernel_hw_startup(cb_update, cb_kept);
    copy_init(cb_update);
#endif
    constexpr bool early = NN_PREFIX && !big && !NN_START;
    if constexpr (!early) cb_wait_front(cb_update, each);
#if !NN_START
    cb_wait_front(cb_state, count*each);
#endif
    cb_reserve_back(cb_kept, count*each);
    cb_reserve_back(cb_mix, reads*each);
    for (uint32_t e = 0; e < each; ++e) {
        tile_regs_acquire();
        if constexpr (!early) {
            reconfig_data_format_srca(cb_update);
            copy_init(cb_update);
            copy_tile(cb_update, e, 3);
        }
#if !NN_START
        reconfig_data_format_srca(cb_state);
        copy_init(cb_state);
        for (uint32_t s = 0; s < count; ++s) copy_tile(cb_state, s*each+e, s);
        if constexpr (early) {
            // Get all three streams into DST while the packer is still putting the sum in L1.
            reconfig_data_format_srca(cb_state, cb_update);
            copy_init(cb_update);
            if (!e) cb_wait_front(cb_update, each);
            copy_tile(cb_update, e, 3);
        }
#endif
        if constexpr (!big) MATH((write_all()));
        else for (uint32_t s = 0; s < count; ++s) MATH((write(s, argument(s), argument(count+s))));
#if NN_ROWS == 8
#pragma GCC unroll 2
#endif
        for (uint32_t r = 0; r < reads; ++r)
            MATH((read(r, argument(shares+3*r), argument(shares+3*r+1), argument(shares+3*r+2))));
        if constexpr (!big) MATH((message()));
        tile_regs_commit();
        cb_reserve_back(cb_sums, halves);
        tile_regs_wait();
        for (uint32_t h = 0; h < halves; ++h) pack_tile<true>(6+h, cb_sums, h);
        cb_push_back(cb_sums, halves);
        for (uint32_t s = 0; s < count; ++s) pack_tile<true>(s, cb_kept, s*each+e);
        for (uint32_t r = 0; r < reads; ++r) pack_tile<true>(4+r, cb_mix, r*each+e);
        tile_regs_release();
    }
    cb_push_back(cb_kept, count*each);
    cb_push_back(cb_mix, reads*each);
    PACK((nn::mark(1)));

    reconfig_data_format_srca(cb_mix);
    pack_reconfig_data_format(cb_kept, cb_line);
    cb_wait_front(cb_mix, reads*each);
    cb_wait_front(cb_scale, reads*each);
    // For a single face per read, get both mixtures and their scales into DST before the root sends the inverses.
    constexpr bool pair = !big && each == 1 && reads == 2;
    for (uint32_t r = 0; r < reads; r += pair ? 2 : 1) {
        cb_reserve_back(cb_line+r, each);
        if constexpr (pair) cb_reserve_back(cb_line+1, 1);
        for (uint32_t e = 0; e < each; ++e) {
            tile_regs_acquire();
            copy_init(cb_mix);
            copy_tile(cb_mix, r*each+e, 0);
            if constexpr (big) copy_init(cb_scale);
            copy_tile(cb_scale, r*each+e, 1);
            if constexpr (pair) {
                copy_tile(cb_mix, 1, 3);
                copy_tile(cb_scale, 1, 4);
            }
            if (!r && !e) cb_wait_front(cb_inverses, blocks);
            for (uint32_t h = 0; h < halves; ++h) copy_tile(cb_inverses, big ? r*halves+h : 0, 2+h);
            MATH((normalize(r, 0)));
            if constexpr (pair) MATH((normalize(1, 3)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_line+r, e);
            if constexpr (pair) pack_tile<true>(3, cb_line+1, 0);
            tile_regs_release();
        }
        cb_push_back(cb_line+r, each);
        if constexpr (pair) cb_push_back(cb_line+1, 1);
    }
    PACK((nn::mark(2)));
}
