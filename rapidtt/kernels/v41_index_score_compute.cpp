#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/relu.h"
#if defined(ARCH_BLACKHOLE) && !RAPIDTT_SCORE_FP32 && RAPIDTT_SCORE_PACKED
#include "api/compute/experimental/reg_api.h"
#endif
#if defined(ARCH_BLACKHOLE) && !RAPIDTT_SCORE_FP32 && RAPIDTT_SCORE_PACKED
#include "hifi2.hpp"
#endif

#if defined(TRISC_MATH) || (defined(TRISC_PACK) && defined(RAPIDTT_SCORE_MCAST))
namespace index_score {
using sfpi::vFloat;

sfpi_inline vFloat load(uint32_t i) {
    return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>();
}

#ifdef TRISC_MATH
template<uint32_t tile, uint32_t gate, bool fuse_relu = false>
inline void reduce_heads() {
    _llk_math_eltwise_sfpu_start_(0);
    // DST[0:2] hold A[key, head], DST[2:4] hold signed gates. Each face
    // strip is two 4x8 vectors, with the next face eight vectors away.
    constexpr uint32_t w = 32*gate;
    const vFloat w0 = load(w), w1 = load(w+1), w2 = load(w+8), w3 = load(w+9);
#pragma GCC unroll 8
    for (uint32_t r = 0; r < 32; r += 4) {
        const uint32_t i = tile*32 + (r/16)*16 + (r%16)/2;
        vFloat a0 = load(i), a1 = load(i+1), a2 = load(i+8), a3 = load(i+9);
        if constexpr (fuse_relu) {
#ifdef ARCH_BLACKHOLE
            a0 = sfpi::max(a0, 0.f);
            a1 = sfpi::max(a1, 0.f);
            a2 = sfpi::max(a2, 0.f);
            a3 = sfpi::max(a3, 0.f);
#endif
        }
        const vFloat left = a0*w0 + a1*w1;
        const vFloat right = a2*w2 + a3*w3;
        vFloat sum = left + right;
        // Rotate within each key's eight lanes, never across keys.
#pragma GCC unroll 3
        for (int offset = 4; offset; offset /= 2) {
            vFloat other = sum;
#pragma GCC unroll 4
            for (int j = 0; j < offset; ++j) other = sfpi::subvec_shflror1(other);
            sum += other;
        }
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = sum*(1.f/64.f);
    }
    _llk_math_eltwise_sfpu_done_();
}

#elif defined(ARCH_BLACKHOLE) && defined(RAPIDTT_SCORE_MCAST)
// Like tile_regs_wait(), but SFPU and the change of its DST base must wait too.
inline void take_products() {
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC | p_stall::STALL_CFG | p_stall::STALL_SFPU,
                ckernel::semaphore::t6_sem(ckernel::semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset());
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

template<uint32_t src_tile, uint32_t dst_off>
inline void reduce_heads_mcast(uint32_t q) {
    // DST[3] holds all rows' signed gates: face pair (q/4), strip (q%4).
    // Packs up to 3 rows into DST[0] using disjoint vector slots (dst_off = 0, 8, 1).
    vFloat w0 = 0.f, w1 = 0.f, w2 = 0.f, w3 = 0.f;
    switch (q) {
        case 0: w0 = load(96);  w1 = load(97);  w2 = load(104); w3 = load(105); break;
        case 1: w0 = load(98);  w1 = load(99);  w2 = load(106); w3 = load(107); break;
        case 2: w0 = load(100); w1 = load(101); w2 = load(108); w3 = load(109); break;
        case 3: w0 = load(102); w1 = load(103); w2 = load(110); w3 = load(111); break;
        case 4: w0 = load(112); w1 = load(113); w2 = load(120); w3 = load(121); break;
        default: w0 = load(114); w1 = load(115); w2 = load(122); w3 = load(123); break;
    }
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 32; r += 8) {
        const uint32_t d0 = (r/16)*16 + (r%16)/2;
        const uint32_t d1 = d0 + 2;
        const uint32_t s0 = src_tile*32 + d0;
        const uint32_t s1 = src_tile*32 + d1;
        vFloat sum0;
        {
            const vFloat left = sfpi::max(load(s0), 0.f)*w0 + sfpi::max(load(s0+1), 0.f)*w1;
            const vFloat right = sfpi::max(load(s0+8), 0.f)*w2 + sfpi::max(load(s0+9), 0.f)*w3;
            sum0 = left + right;
        }
        vFloat sum1;
        {
            const vFloat left = sfpi::max(load(s1), 0.f)*w0 + sfpi::max(load(s1+1), 0.f)*w1;
            const vFloat right = sfpi::max(load(s1+8), 0.f)*w2 + sfpi::max(load(s1+9), 0.f)*w3;
            sum1 = left + right;
        }
#pragma GCC unroll 3
        for (int offset = 4; offset; offset /= 2) {
            vFloat o0 = sum0, o1 = sum1;
#pragma GCC unroll 4
            for (int j = 0; j < offset; ++j) {
                o0 = sfpi::subvec_shflror1(o0);
                o1 = sfpi::subvec_shflror1(o1);
            }
            sum0 += o0;
            sum1 += o1;
        }
        sfpi::dst_reg[dst_off + d0].mode<sfpi::DataLayout::F32>() = sum0*(1.f/64.f);
        sfpi::dst_reg[dst_off + d1].mode<sfpi::DataLayout::F32>() = sum1*(1.f/64.f);
    }
}
#endif

#ifdef TRISC_MATH
#if defined(ARCH_BLACKHOLE) && !RAPIDTT_SCORE_FP32 && RAPIDTT_SCORE_PACKED
inline void drain_pack() {
    tensix_sync();
    while (semaphore_read(semaphore::MATH_PACK) > 0) {}
}

inline void clear_tile(uint32_t dst_index) {
#ifndef RAPIDTT_SCORE_MCAST
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
#endif
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
    const uint32_t local_tile = dst_index & 3;
#pragma GCC unroll 4
    for (uint32_t face = 0; face < 4; ++face) {
        TT_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, get_dest_index_in_faces(local_tile, face));
    }
}
#endif

#if RAPIDTT_SCORE_FP32
// Each 4 KiB page holds eight full 128-channel rows. Accumulate all
// products on the SFPU before applying ReLU and the signed head weights.
sfpi_inline vFloat dot128(uint32_t key, uint32_t query) {
    vFloat a = load(key)*load(query) + load(key+1)*load(query+1);
    a += load(key+2)*load(query+2) + load(key+3)*load(query+3);
    vFloat b = a, c = a, d = a;
    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    a = (a+b)+(c+d);
#pragma GCC unroll 3
    for (int offset = 4; offset; offset /= 2) {
        vFloat other = a;
#pragma GCC unroll 4
        for (int i = 0; i < offset; ++i) other = sfpi::subvec_shflror1(other);
        a += other;
    }
    return a;
}

inline void dots(uint32_t key_page, uint32_t query_page) {
    _llk_math_eltwise_sfpu_start_(0);
    // DST[0,1] are K and Q. Fill DST[2] in the same face order as matmul:
    // one 4-key group per vector, even and odd head columns in separate vectors.
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t row = key_page*8+i;
#pragma GCC unroll 1
        for (uint32_t j = 0; j < 8; ++j) {
            const vFloat dot = dot128(4*i, 32+4*j);
            const uint32_t head = query_page*8+j;
            const uint32_t vector = 64 + (row/16)*16 + (row%16)/4*2 + (head/16)*8 + head%2;
            const int lane = (row%4)*16 + (head&14);
            vFloat out = load(vector);
            v_if (sfpi::vConstTileId == lane) { out = dot; }
            v_endif;
            sfpi::dst_reg[vector].mode<sfpi::DataLayout::F32>() = out;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#else
inline void split_pair() {
    _llk_math_eltwise_sfpu_start_(0);
    // Two linear pages per acquire. Preserve the FP32 residual before
    // tilize rounds either plane. DST[0:2] are hi and DST[2:4] are lo.
#pragma GCC unroll 64
    for (uint32_t i = 0; i < 64; ++i) {
        const vFloat x = load(i);
        const sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(x) & 0xffff0000u;
        const vFloat hi = sfpi::as<vFloat>(bits);
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = hi;
        sfpi::dst_reg[i+64].mode<sfpi::DataLayout::F32>() = x-hi;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif
#endif
} // namespace index_score
#endif

#if RAPIDTT_SCORE_FP32
inline void score_panel(uint32_t panel, uint32_t q) {
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; ++k) {
        copy_tile(0, 4*panel+k, 0);
        for (uint32_t h = 0; h < 4; ++h) {
            copy_tile(24, 4*q+h, 1);
            MATH((index_score::dots(k, h)));
        }
    }
    relu_tile(2);
    copy_tile(1, q, 3);
    MATH((index_score::reduce_heads<2, 3>()));
    tile_regs_commit();
    cb_reserve_back(16, 1);
    tile_regs_wait();
    pack_tile(2, 16);
    tile_regs_release();
    cb_push_back(16, 1);
}
#else
template<uint32_t cb, uint32_t capacity>
inline void tilize_panels(uint32_t count) {
    constexpr uint32_t hi = 27, lo = 28;
    // Fixed-size reservations keep both rings aligned even on an odd tail.
    constexpr uint32_t group_tiles = 4*RAPIDTT_SCORE_ROWS*RAPIDTT_SCORE_PANELS;
    cb_wait_front(0, group_tiles);
#ifdef RAPIDTT_EXACT_Q
    // MXFP4 query values have no residual. Reuse the baseline tilizer
    // (default unpack mode on CB27) without computing/tiling a zero plane.
    reconfig_data_format_srca(0);
    copy_init(0);
    for (uint32_t i = 0; i < 4*count; ++i) {
        cb_reserve_back(hi, 1);
        tile_regs_acquire();
        copy_tile(0, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, hi);
        tile_regs_release();
        cb_push_back(hi, 1);
    }
    cb_pop_front(0, group_tiles);
    cb_reserve_back(cb, 8*capacity);
    reconfig_data_format_srca(hi);
    tilize_init(hi, 4, cb);
    for (uint32_t p = 0; p < count; ++p) {
        cb_wait_front(hi, 4);
        tilize_block(hi, 4, cb, 0, 8*p);
        cb_pop_front(hi, 4);
    }
#else
    reconfig_data_format_srca(0);
    copy_init(0);
    for (uint32_t p = 0; p < count; ++p) {
        cb_reserve_back(hi, 4);
        cb_reserve_back(lo, 4);
        for (uint32_t i = 0; i < 4; i += 2) {
            tile_regs_acquire();
            copy_tile(0, 4*p+i, 0);
            copy_tile(0, 4*p+i+1, 1);
            MATH((index_score::split_pair()));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, hi);
            pack_tile(1, hi);
            pack_tile(2, lo);
            pack_tile(3, lo);
            tile_regs_release();
        }
        cb_push_back(hi, 4);
        cb_push_back(lo, 4);
    }
    cb_pop_front(0, group_tiles);

    cb_reserve_back(cb, 8*capacity);
    reconfig_data_format_srca(hi);
    tilize_init(hi, 4, cb);
    for (uint32_t p = 0; p < count; ++p) {
        cb_wait_front(hi, 4);
        cb_wait_front(lo, 4);
        tilize_block(hi, 4, cb, 0, 8*p);
        tilize_block(lo, 4, cb, 0, 8*p+4);
        cb_pop_front(hi, 4);
        cb_pop_front(lo, 4);
    }
#endif
    tilize_uninit(hi, cb);
    cb_push_back(cb, 8*capacity);
    cb_wait_front(cb, 8*capacity);
}

#ifdef RAPIDTT_KVFMT
// kv_formats: official MXFP4 keys (BFP8_b, exact) and queries (BF16-exact, so the
// Q residual tiles are zero): one product per depth tile.
constexpr uint32_t packed_tiles = 4;
inline void product(uint32_t keys, uint32_t query, uint32_t dst) {
    for (uint32_t k = 0; k < 4; ++k) matmul_tiles(25, 24, keys+k, query+k, dst);
}
#else
constexpr uint32_t packed_tiles = 8;
inline void product(uint32_t keys, uint32_t query, uint32_t dst) {
    // Preserve the depth order and all three terms of the FP32-corrected dot.
    for (uint32_t k = 0; k < 4; ++k) {
        matmul_tiles(25, 24, keys+k, query+k, dst);
        matmul_tiles(25, 24, keys+k, query+k+4, dst);
        matmul_tiles(25, 24, keys+k+4, query+k, dst);
    }
}
#endif

#endif

void kernel_main() {
    constexpr uint32_t rows = RAPIDTT_SCORE_ROWS, panels = RAPIDTT_SCORE_PANELS;
    const uint32_t tasks = get_arg_val<uint32_t>(0);
#if RAPIDTT_SCORE_FP32
    constexpr uint32_t group_tiles = 4*rows*panels;
    compute_kernel_hw_startup(0, 16);
    copy_init(0);
#else
    compute_kernel_hw_startup<SrcOrder::Reverse>(25, 24, 16);
#endif
    relu_tile_init();
#if defined(ARCH_BLACKHOLE) && defined(RAPIDTT_SCORE_MCAST)
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        uint32_t live[rows];
        uint32_t blocks = 0;
        for (uint32_t r = 0; r < rows; ++r) {
            live[r] = read_tile_value(9, 0, r);
            if (live[r] > blocks) blocks = live[r];
        }
        const uint32_t do_tilize = read_tile_value(9, 0, 6);
        const uint32_t my_w = read_tile_value(9, 0, 7);
        cb_pop_front(9, 1);

        if (do_tilize) {
            cb_wait_front(0, 4);
            reconfig_data_format_srca(0);
            copy_init(0);
            cb_reserve_back(27, 4);
            for (uint32_t i = 0; i < 4; i += 2) {
                tile_regs_acquire();
                copy_tile(0, i, 0);
                copy_tile(0, i + 1, 1);
#ifndef RAPIDTT_EXACT_Q
                MATH((index_score::split_pair()));
#endif
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, 27);
                pack_tile(1, 27);
                tile_regs_release();
            }
            cb_push_back(27, 4);
            cb_pop_front(0, 4);

            cb_reserve_back(24, 4*rows);
            reconfig_data_format_srca(27);
            tilize_init(27, 4, 24);
            cb_wait_front(27, 4);
            tilize_block(27, 4, 24, 0, 4*my_w);
            cb_pop_front(27, 4);
            tilize_uninit(27, 24);
            PACK((tensix_sync()));
            cb_reserve_back(10, 1);
            cb_push_back(10, 1);
            MATH((index_score::drain_pack()));
        }
        if (!blocks) continue;

        if (!do_tilize) cb_reserve_back(24, 4*rows);
        cb_wait_front(1, 1);
        cb_push_back(24, 4*rows);
        cb_wait_front(24, 4*rows);

        MATH((index_score::drain_pack()));
        reconfig_data_format_srca(1);
        copy_init(1);
        for (uint32_t h = 0; h < 2; ++h) {
            tile_regs_acquire_math_clear();
            copy_tile(1, 0, 3);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release_math_clear();
        }
        reconfig_data_format_srca(24);
        matmul_init(25, 24, 1);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
        // K (CB25 -> SrcB) is BFP8_b with 7 bits, Q (CB24 -> SrcA) official MXFP4 without low bits (A_lo == 0). So the phases 0 and 2, B_hi*A_hi and B_lo*A_hi,
        // are the whole product.
        bfp_second_phase();
#endif

        for (uint32_t i = 0; i < blocks; ++i) {
            cb_wait_front(25, 4);
            cb_wait_front(26, 4);
            uint32_t act[rows];
            uint32_t na = 0;
            for (uint32_t r = 0; r < rows; ++r) {
                if (i < live[r]) act[na++] = r;
            }
            for (uint32_t p = 0; p < na; p += 3) {
                const uint32_t cnt = (na - p >= 3u) ? 3u : (na - p);
                tile_regs_acquire();
                MATH((index_score::clear_tile(0)));
                if (cnt >= 2u) MATH((index_score::clear_tile(1)));
                if (cnt == 3u) MATH((index_score::clear_tile(2)));
                product(0, act[p]*4u, 0);
                if (cnt >= 2u) product(0, act[p + 1u]*4u, 1);
                if (cnt == 3u) product(0, act[p + 2u]*4u, 2);
                tile_regs_commit();
                // The pack thread reduces three rows while math starts the next three
                // in the other half of DST. The gate tile stays in each half.
                cb_reserve_back(16, 1);
                PACK((index_score::take_products()));
                PACK((index_score::reduce_heads_mcast<0, 0>(act[p])));
                if (cnt >= 2u) PACK((index_score::reduce_heads_mcast<1, 8>(act[p + 1u])));
                if (cnt == 3u) PACK((index_score::reduce_heads_mcast<2, 1>(act[p + 2u])));
                PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
                pack_tile(0, 16);
                cb_push_back(16, 1);
                tile_regs_release_math_clear();
            }
            cb_pop_front(25, 4);
            cb_pop_front(26, 4);
        }

        MATH((index_score::drain_pack()));
        for (uint32_t h = 0; h < 2; ++h) {
            tile_regs_acquire_math_clear();
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release_math_clear();
        }
        MATH((index_score::drain_pack()));
        cb_pop_front(24, 4*rows);
        cb_pop_front(1, 1);
    }
    return;
#endif
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        const uint32_t a = read_tile_value(9, 0, 0);
        const uint32_t b = rows == 2 ? read_tile_value(9, 0, 1) : 0;
        cb_pop_front(9, 1);
        const uint32_t blocks = a > b ? a : b;
        if (!blocks) continue;
        cb_wait_front(1, rows);
#if RAPIDTT_SCORE_FP32
        cb_wait_front(24, group_tiles);
#else
        tilize_panels<24, rows>(a && b ? 2 : 1);
#if defined(ARCH_BLACKHOLE) && RAPIDTT_SCORE_PACKED
        // Drain tilize_block's PACK ZEROACC before switching to math-clear sections.
        MATH((index_score::drain_pack()));
        // Hoist gate copy_tile(1, ...) into both SyncHalf DST banks (DST[2], DST[3]) once per task,
        // and hoist matmul_init(25, 24, 1) out of the panel loop. Per-panel loop clears only DST[0..1]
        // via CLR_16 and fuses ReLU directly into reduce_heads.
        reconfig_data_format_srca(1);
        copy_init(1);
        for (uint32_t h = 0; h < 2; ++h) {
            tile_regs_acquire_math_clear();
            copy_tile(1, 0, 2);
            if (a && b) copy_tile(1, 1, 3);
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release_math_clear();
        }
        reconfig_data_format_srca(24);
        matmul_init(25, 24, 1);
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE == 2
        // K (CB25 -> SrcB) is BFP8_b with 7 bits, Q (CB24 -> SrcA) official MXFP4 without low bits (A_lo == 0). So the phases 0 and 2, B_hi*A_hi and B_lo*A_hi,
        // are the whole product.
        bfp_second_phase();
#endif
#endif
#endif
        for (uint32_t i = 0; i < blocks; i += panels) {
            const bool two_keys = panels == 2 && i+1 < blocks;
            const bool two_queries = i < a && i < b;
            const bool pair = two_keys || two_queries;
            // Active queries are packed in row order. Only an exhausted,
            // formerly active first query leaves the survivor in slot one.
            const uint32_t q = a && i >= a ? 1 : 0;
#if RAPIDTT_SCORE_FP32
            cb_wait_front(0, group_tiles);
            score_panel(0, q);
            if (pair) score_panel(panels-1, rows-1);
            cb_pop_front(0, group_tiles);
#elif defined(ARCH_BLACKHOLE) && RAPIDTT_SCORE_PACKED
            cb_wait_front(25, packed_tiles*panels);
#ifdef RAPIDTT_DUAL_NOC
            cb_wait_front(26, packed_tiles*panels);
#endif
            tile_regs_acquire();
            MATH((index_score::clear_tile(0)));
            if (pair) MATH((index_score::clear_tile(1)));
            product(0, q*8, 0);
            if (pair) product((panels-1)*packed_tiles, (rows-1)*8, 1);
            cb_pop_front(25, packed_tiles*panels);
#ifdef RAPIDTT_DUAL_NOC
            cb_pop_front(26, packed_tiles*panels);
#endif
            if (q == 0) {
                MATH((index_score::reduce_heads<0, 2, true>()));
            } else {
                MATH((index_score::reduce_heads<0, 3, true>()));
            }
            if (pair) {
                MATH((index_score::reduce_heads<1, rows+1, true>()));
            }
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            cb_push_back(16, 1);
            if (pair) {
                cb_reserve_back(16, 1);
                pack_tile(1, 16);
                cb_push_back(16, 1);
            }
            tile_regs_release_math_clear();
#else
#if RAPIDTT_SCORE_PACKED
            cb_wait_front(25, packed_tiles*panels);
#else
            tilize_panels<25, panels>(two_keys ? 2 : 1);
#endif
            matmul_init(25, 24, 1);
            tile_regs_acquire();
            product(0, q*8, 0);
            if (pair) product((panels-1)*packed_tiles, (rows-1)*8, 1);
            cb_pop_front(25, packed_tiles*panels);
            relu_tile(0);
            if (pair) relu_tile(1);
            reconfig_data_format_srca(24, 1);
            copy_init(1);
            copy_tile(1, q, 2);
            if (two_queries) copy_tile(1, 1, 3);
            MATH((index_score::reduce_heads<0, 2>()));
            if (pair) {
                MATH((index_score::reduce_heads<1, rows+1>()));
            }
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            cb_push_back(16, 1);
            if (pair) {
                cb_reserve_back(16, 1);
                pack_tile(1, 16);
                cb_push_back(16, 1);
            }
            tile_regs_release();
            reconfig_data_format_srca(1, 24);
#endif
        }
#if defined(ARCH_BLACKHOLE) && !RAPIDTT_SCORE_FP32 && RAPIDTT_SCORE_PACKED
        // Drain PACK and clean both DST halves on MATH before the next task's tilize_panels.
        MATH((index_score::drain_pack()));
        for (uint32_t h = 0; h < 2; ++h) {
            tile_regs_acquire_math_clear();
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_release_math_clear();
        }
        MATH((index_score::drain_pack()));
#endif
#if RAPIDTT_SCORE_FP32
        cb_pop_front(24, group_tiles);
#else
        cb_pop_front(24, 8*rows);
#endif
        cb_pop_front(1, rows);
    }
}
