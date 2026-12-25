#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#ifdef RAPIDTT_STATE_ACTIVATION
#include "api/compute/reconfig_data_format.h"
#endif
#include "v41_hyper_streams.hpp"
#ifdef EP_FOLD
#include <limits>
#endif

#ifdef TRISC_MATH
namespace hyper_streams {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

sfpi_inline void store(uint32_t i, vFloat x) {
    sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x;
}

// Fold each row of eight lanes, returning its sum in every lane.
sfpi_inline vFloat sum_lanes(vFloat x) {
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vFloat other = x;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) other = sfpi::subvec_shflror1(other);
        x += other;
    }
    return x;
}

// Transposing four copies broadcasts each of the four rows into a register.
sfpi_inline void expand_rows(vFloat& a, vFloat& b, vFloat& c, vFloat& d) {
    b = a;
    c = a;
    d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
}

sfpi_inline vFloat sum_rows(vFloat a) {
    vFloat b, c, d;
    expand_rows(a, b, c, d);
    return (a+b)+(c+d);
}

template<int group>
sfpi_inline void broadcast(vFloat& a, vFloat& b, vFloat& c, vFloat& d) {
    a = load(2*gates);
    const sfpi::vInt col = sfpi::vConstTileId & 14;
    v_if (col != 2*group) { a = 0.f; }
    v_endif;
    a = sum_lanes(a);
    expand_rows(a, b, c, d);
}

template<bool accumulate>
sfpi_inline void product(uint32_t dst, vFloat x, vFloat gate) {
    if constexpr (accumulate) store(dst, x*gate + load(dst));
    else store(dst, x*gate);
}

// One source contributes to all four targets. After the last source H is
// dead, so its bands can hold the separately rounded post[t]*Y products.
// Keep no lane mask live between sources: SFPTRANSP needs all eight LREGs.
template<uint32_t src>
__attribute__((noinline)) void distribute() {
    constexpr bool add = src != 0 && src != branch;
    constexpr uint32_t dst = src == branch ? 0 : 2*updated;
    vFloat a, b, c, d;
    broadcast<src == branch ? post : comb+src>(a, b, c, d);
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        const vFloat x = load(lanes*src+i);
        product<add>(dst+i,   x, a);
        product<add>(dst+i+lanes, x, b);
        product<add>(dst+i+2*lanes, x, c);
        product<add>(dst+i+3*lanes, x, d);
    }
}

sfpi_inline void project() {
    vFloat a, b, c, d;
    broadcast<pre>(a, b, c, d);
    if constexpr (head) {
        // Head einsum rounds every product before the first addition. ResidualHead reads the updated
        // streams and rounds the same products into the dead H bands 0..3 (Head: in place, src 0).
        constexpr uint32_t src = update ? 2*updated : 0;
        static_assert(!head || (lanes == 2 && (!update || src >= 8)));   // also checked when discarded
#pragma GCC unroll 10
        for (uint32_t i = 0; i < lanes; ++i) {
            store(i,   load(src+i)*a);
            store(i+2, load(src+i+2)*b);
            store(i+4, load(src+i+4)*c);
            store(i+6, load(src+i+6)*d);
        }
#pragma GCC unroll 10
        for (uint32_t i = 0; i < lanes; ++i)
            store(2*collapsed+i, ((load(i)+load(i+2))+load(i+4))+load(i+6));
    } else {
        constexpr uint32_t src = update ? 2*updated : 0;
#pragma GCC unroll 10
        for (uint32_t i = 0; i < lanes; ++i) {
            vFloat x = load(src+i)*a;
            x = load(src+i+lanes)*b+x;
            x = load(src+i+2*lanes)*c+x;
            store(2*collapsed+i, load(src+i+3*lanes)*d+x);
        }
    }
    // The first 16 packed words contain one partial for each column.
#pragma GCC unroll 10
    for (uint32_t i = 0; i < lanes; ++i) {
        const vFloat x = load(2*collapsed+i);
        store(2*squares+i, sum_rows(x*x));
    }
}

sfpi_inline void normalize() {
    constexpr uint32_t cols = norm_cols/32, start = 2*cols;
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 20
    for (uint32_t i = 0; i < partials/32; i += 2) {
        even += load(start+i);
        odd += load(start+i+1);
    }
    const vFloat sq = sum_lanes(sum_rows(even+odd));
    const vFloat inv = ckernel::sfpu::_calculate_sqrt_body_<false, true>(sq*(1.f/width)+1.e-20f);
#pragma GCC unroll 10
    for (uint32_t i = 0; i < cols; ++i) store(i, (load(i)*inv)*load(cols+i));
#ifdef TURBO_TILE_ROUTER
    // Same high-plane RNE, BF16 PACK of the residual and row poison as
    // v41_fpu_products_compute::prepare. All arithmetic stays on the SFPU. Keep
    // columns 0..319 intact for the EP activation and local Shared.
    static_assert(cols==10);
    vFloat bad = 0.f;
#pragma GCC unroll 10
    for (uint32_t i=0;i<cols;++i) {
        const vFloat x = load(i);
        v_if (!sfpi::is_finite(x)) { bad=1.f; }
        v_endif;
        const sfpi::vUInt u = sfpi::as<sfpi::vUInt>(x);
        const vFloat hi = sfpi::as<vFloat>((u+0x7fffu+((u>>16)&1u))&0xffff0000u);
        store(i+10,hi);
        store(i+20,x-hi);
    }
    // PACK interleaves even/odd BF16 lanes. The consumer tests one
    // uint32_t: publish both halves or the old RMS partial in vector
    // 31 falsely poisons every row, including entirely finite rows.
    const vFloat poison = sum_rows(sum_lanes(bad));
    store(30,poison);
    store(31,poison);
#endif
}

#ifdef EP_FOLD
inline void fold(uint32_t count, [[maybe_unused]] uint32_t first) {
    constexpr float error = std::numeric_limits<float>::quiet_NaN();
    _llk_math_eltwise_sfpu_start_(0);
    if (count > 6) {
#pragma GCC unroll 10
        for (uint32_t i=0;i<lanes;++i) store(branch*lanes+i,error);
    } else {
#pragma GCC unroll 10
        for (uint32_t i=0;i<lanes;++i) {
            vFloat sum = 0.f;
#ifdef EP_BOTH
            // Behind the first shard's terms the sum of the others, as the other rank would send it (v41_expert_fold_compute.cpp).
            for (uint32_t k=0;k<first;++k) sum += load((branch+k)*lanes+i);
            if (first<count) {
                vFloat tail = 0.f;
                for (uint32_t k=first+1;k<count;++k) tail += load((branch+k)*lanes+i);
                const vFloat head = load((branch+first)*lanes+i);
                sum += count==first+1 ? head : head+tail;
            }
#else
            for (uint32_t k=0;k<count;++k) sum += load((branch+k)*lanes+i);
#endif
#ifdef DUAL_SHARED
            sum += load((branch+7)*lanes+i);
#endif
            sum += load((branch+6)*lanes+i);
            v_if (!sfpi::is_finite(sum)) { sum=error; }
            v_endif;
            store(branch*lanes+i,sum);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
inline void run() {
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (update) {
        distribute<0>();
        distribute<1>();
        distribute<2>();
        distribute<3>();
        distribute<branch>();
#pragma GCC unroll 40
        for (uint32_t i = 0; i < lanes*streams; ++i) store(2*updated+i, load(2*updated+i)+load(i));
    }
    if constexpr (collapse) project();
    if constexpr (mode == Mode::Normalize) normalize();
    _llk_math_eltwise_sfpu_done_();
}
} // namespace hyper_streams
#endif

void kernel_main() {
    constexpr uint32_t inputs = hyper_streams::inputs, outputs = hyper_streams::outputs;
    const uint32_t tasks = get_arg_val<uint32_t>(0);
#if defined(TURBO_TILE_ROUTER) && defined(RAPIDTT_STATE_ACTIVATION)
    compute_kernel_hw_startup(0, 17);
#else
    compute_kernel_hw_startup(0, 16);
#endif
    copy_init(0);
    if constexpr (hyper_streams::mode == hyper_streams::Mode::Normalize) rsqrt_tile_init();
    else mul_binary_tile_init();
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(0, inputs);
#ifdef RAPIDTT_DUAL_NOC
        cb_wait_front(1, inputs);
#endif
#ifdef EP_FOLD
        [[maybe_unused]] const uint32_t count = read_tile_value(0,inputs-1,hyper_streams::meta_at%1024);
#ifdef EP_BOTH
        [[maybe_unused]] const uint32_t first = read_tile_value(0,inputs-1,hyper_streams::meta_at%1024+1);
#else
        [[maybe_unused]] constexpr uint32_t first = 0;
#endif
#endif
        tile_regs_acquire();
        for (uint32_t i = 0; i < inputs; ++i) copy_tile(0, i, i);
        cb_pop_front(0, inputs);
#ifdef RAPIDTT_DUAL_NOC
        cb_pop_front(1, inputs);
#endif
#ifdef EP_FOLD
        MATH((hyper_streams::fold(count, first)));
#endif
        MATH((hyper_streams::run()));
        tile_regs_commit();
#if defined(TURBO_TILE_ROUTER) && defined(RAPIDTT_STATE_ACTIVATION)
        cb_reserve_back(17, 1);
#ifdef RAPIDTT_DUAL_DRAIN
        cb_reserve_back(19, 1);
#endif
        tile_regs_wait();
        pack_tile(0, 17);
        tile_regs_release();
        cb_push_back(17, 1);
#ifdef RAPIDTT_DUAL_DRAIN
        cb_push_back(19, 1);
#endif
#else
        cb_reserve_back(16, outputs);
#ifdef RAPIDTT_DUAL_DRAIN
        cb_reserve_back(18, outputs);
#endif
        tile_regs_wait();
        for (uint32_t i = 0; i < outputs; ++i) pack_tile(hyper_streams::pack_first+i, 16);
#ifdef RAPIDTT_STATE_ACTIVATION
        // Pack the same FP32 DST again before release, without a row round-trip.
        cb_reserve_back(17, 1);
#ifdef RAPIDTT_DUAL_DRAIN
        cb_reserve_back(19, 1);
#endif
        pack_reconfig_data_format(16, 17);
        pack_tile(0, 17);
        if (task + 1 < tasks) pack_reconfig_data_format(17, 16);
#endif
        tile_regs_release();
        cb_push_back(16, outputs);
#ifdef RAPIDTT_DUAL_DRAIN
        cb_push_back(18, outputs);
#endif
#ifdef RAPIDTT_STATE_ACTIVATION
        cb_push_back(17, 1);
#ifdef RAPIDTT_DUAL_DRAIN
        cb_push_back(19, 1);
#endif
#endif
#endif
    }
}
