// The matrices of the experts (movers in v41_expert_products_io.cpp).
// For each stripe: the products in the order of K, GLU, the scale of the rows, the H32 epilogue if Down is BFP2, pack. The
// weights of a burst are in CB1+CB4 / CB6+CB14 (hot halves) or CB12 / CB13 (cold). X is the EP tile (all source lanes).
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif
#include "v41_unpack_run.hpp"
#include "v41_phase_sums.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/clamped_silu_glu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "v41_stripes.hpp"
#if EXPERT_COLD || EXPERT_WARM
#include "v41_packet_sfpu.hpp"
#endif

namespace expert_store {
inline void fence_l1() {
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
}
// TT-NN has no BFP2_B dtype: CB6/CB13 are declared BFP4_B with 320-byte (BFP2_B tile) pages. After the
// regular reconfig to CB6 (tile size, face geometry, dst format), reprogram only srcA's input format to
// Bfp2_b (15). MATH keeps the same register format. (v41_weight_stream_compute.cpp expert_store::use_weights, unchanged.)
inline void use_weights(uint32_t fmt) {
    const uint32_t cb = fmt == 2 ? 6 : 1;
    matmul_init(0, cb, 1);
    // Phases 0 and 2 of HiFi4 are all: BFP2 and BFP4 weights have none of the lower bits that 1 and 3 take.
    MATH((sums::begin<RAPIDTT_ROWS, 2, 2>()));
    reconfig_data_format_srca(cb);
    if (fmt == 2) {
        UNPACK(({
            const uint32_t id = get_operand_id(cb);
            _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
                15u, unpack_dst_format[id], get_local_cb_interface(id).fifo_page_size,
                get_operand_face_r_dim(id), get_operand_num_faces(id));
        }));
    }
    run::begin<RAPIDTT_ROWS>(0, cb);
}
// The inputs from `at` on and the first `tiles` of the weights, to the sums in this tile of DST
inline void products(uint32_t weights, uint32_t at, uint32_t tiles, uint32_t to) {
    for (uint32_t k = 0; k < tiles; k += run::MOST) {
        const uint32_t some = tiles-k < run::MOST ? tiles-k : run::MOST;
        run::tiles(0, weights, at+k, k, some);
        MATH((sums::add<RAPIDTT_ROWS, 2>(to, some)));
    }
}
}  // namespace expert_store

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
inline void scale_gate_rows(const volatile uint32_t* coeff, uint32_t dst_idx = 0u) {
    // v41_weight_stream_compute.cpp scale_gate_rows (non-paired): FP32 DST, one coefficient per physical X lane.
    _llk_math_eltwise_sfpu_start_(dst_idx);
    constexpr int lanes = RAPIDTT_ROWS < 4 ? RAPIDTT_ROWS : 4;
    for (uint32_t r = 0; r < RAPIDTT_ROWS; r += 4) {
        sfpi::vFloat scale = ckernel::sfpu::Converter::as_float(coeff[r]);
#pragma GCC unroll 4
        for (int j = 1; j < lanes; ++j) {
            const sfpi::vFloat next = ckernel::sfpu::Converter::as_float(coeff[r+j]);
            v_if ((sfpi::vConstTileId >> 4) == j) { scale = next; }
            v_endif;
        }
        const uint32_t left = (r/16)*16 + (r%16)/2;
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t v = left + (i/2)*8 + i%2;
            const sfpi::vFloat x = sfpi::dst_reg[v].mode<sfpi::DataLayout::F32>();
            sfpi::dst_reg[v].mode<sfpi::DataLayout::F32>() = x * scale;
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

void kernel_main() {
    constexpr uint32_t blocks = get_compile_time_arg_val(0);
    constexpr bool gate = get_compile_time_arg_val(1);
#if defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
    constexpr uint32_t tiles_per_page = 8, xt = blocks*tiles_per_page;
#else
    constexpr uint32_t stop = RAPIDTT_STRIPES, tiles_per_page = 8, xt = blocks*tiles_per_page;
#endif
    constexpr uint32_t projections = gate ? 2 : 1, take = RAPIDTT_BURST;
    static_assert(blocks % take == 0 && RAPIDTT_ROWS <= 8);
    const uint32_t worker = get_arg_val<uint32_t>(0);
#if !(defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1)
    StripeCursor cursor{worker};
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    cb_wait_front(9, 1);
    // UNPACK broadcasts the value to MATH and PACK through the mailbox.
    expert_store::fence_l1();
    const uint32_t header = read_tile_value(9, 0, 13);
    const uint32_t count = header & 0xffff, hot = header >> 16;
    cb_pop_front(9, 1);
    if (!count) return;
#if defined(EXPERT_XCAST) && defined(EXPERT_XROT)
    static_assert(gate && RAPIDTT_ROWS == 8);
    if (worker < 80) {
        // Expert-input rotation of this sender's XCAST slice: two M=8 tiles x' = x . H32 (HiFi4, FP32 DST),
        // the same matmul and BF16 pack as kernels/v41_expert_rotate_compute.cpp.
        cb_wait_front(24, 1);
        reconfig_data_format_srca(1, 24);
        matmul_init(25, 24, 0);
        cb_wait_front(25, 2);
        for (uint32_t i = 0; i < 2; ++i) {
            tile_regs_acquire();
            matmul_tiles(25, 24, i, 0, 0);
            tile_regs_commit();
            cb_reserve_back(27, 1);
            tile_regs_wait();
            pack_tile(0, 27);
            tile_regs_release();
            cb_push_back(27, 1);
        }
        cb_pop_front(25, 2);
    }
#endif
#if defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
    cb_wait_front(10, RAPIDTT_JOB_SLOTS);
    const auto* table = reinterpret_cast<const volatile uint32_t*>(get_tile_address(10, 0));
    expert_store::fence_l1();
    if (!(table[26] & 1u)) {
        cb_pop_front(10, RAPIDTT_JOB_SLOTS);
        return;
    }
    matmul_init(0, 1, 1);
    if constexpr (gate) clamped_silu_glu_tile_init();
#if (EXPERT_COLD || EXPERT_WARM) && defined(EP_FAST) && (EP_FAST & 262144)
    short_pack_setup();
#endif
    uint32_t fmt_now = 4;
    bool ready = false;   // the first processed job always selects its format
    [[maybe_unused]] bool rot_h = true;
    [[maybe_unused]] uint32_t cur_window = 0xffffffffu;
#if RAPIDTT_JOB_SLOTS > 48
    [[maybe_unused]] bool x_phase = false;
#endif
#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
    [[maybe_unused]] uint32_t dest_id = 0u;
#endif
    if constexpr (gate) cb_wait_front(24, 1);  // H32 tile, loaded once per program by DM0
    // Gate: one immutable K row of all source lanes for the entire queue.
#if defined(EP_W4) && (EP_W4 & 4)
    [[maybe_unused]] bool x_ready = false;
#else
    if constexpr (gate) cb_wait_front(0, xt);
#endif
    for (uint32_t job = 0; job < count; ++job) {
        const uint32_t rng = table[80u * job + 25u];
        const uint32_t s_lo = rng & 0xffffu, s_hi = rng >> 16;
        if (s_lo >= s_hi) continue;
        const uint32_t task = table[80u * job + 16u];
        [[maybe_unused]] const bool pair_next = (RAPIDTT_JOB_SLOTS > 48) && ((task & (1u << 13)) != 0u);
        [[maybe_unused]] const volatile uint32_t* coeff = table + 80u * (task & 255u) + 5u;
        [[maybe_unused]] const volatile uint32_t* coeff1 = pair_next ? (table + 80u * (table[80u * (job + 1u) + 16u] & 255u) + 5u) : coeff;
        if constexpr (gate) rot_h = task & (1u << 12);
        const uint32_t wire = (task >> 8) & 15u;
        const bool ti = (EXPERT_COLD || EXPERT_WARM) && wire == 1u;
        const uint32_t fmt = ti || wire == 2u ? 2u : 4u;
        if (!ti && (!ready || fmt != fmt_now)) {
            expert_store::use_weights(fmt);
            if constexpr (gate) clamped_silu_glu_tile_init();
            fmt_now = fmt;
            ready = true;
        }
        const bool cold = job >= hot, pair = !cold && !ti;
        const uint32_t wcb = ti ? 19u : cold ? (fmt == 2u ? 13u : 12u) : (fmt == 2u ? 6u : 1u);
        const uint32_t wcb_b = fmt == 2u ? 14u : 4u;
#if RAPIDTT_JOB_SLOTS > 48
        if (pair_next) {
            if constexpr (gate) {
#if defined(EP_W4) && (EP_W4 & 4)
                if (x_ready) { cb_pop_front(0, xt); x_ready = false; }
#else
                if (cur_window != 0xffffffffu) { cb_pop_front(0, xt); cur_window = 0xffffffffu; }
#endif
            } else {
                if (cur_window != 0xffffffffu) { cb_pop_front(0, xt); cur_window = 0xffffffffu; }
            }
            if (x_phase) { cb_wait_front(0, xt); cb_pop_front(0, xt); x_phase = false; }
            cb_wait_front(0, 2u * xt);
        } else {
            if constexpr (gate) {
#if defined(EP_W4) && (EP_W4 & 4)
                if (x_ready) cb_pop_front(0, xt);
                cb_wait_front(0, xt);
                x_ready = true;
#else
                if (cur_window != 0xffffffffu) cb_pop_front(0, xt);
                cb_wait_front(0, xt);
                cur_window = job;
#endif
                x_phase = !x_phase;
            } else {
                const uint32_t window = task >> 16;
                if (window != cur_window) {
                    if (cur_window != 0xffffffffu) cb_pop_front(0, xt);
                    cb_wait_front(0, xt);
                    cur_window = window;
                    x_phase = !x_phase;
                }
            }
        }
#else
#if defined(EP_W4) && (EP_W4 & 4)
        if constexpr (gate && RAPIDTT_JOB_SLOTS > 48) {
            if (x_ready) cb_pop_front(0, xt);
            cb_wait_front(0, xt);
            x_ready = true;
        }
#else
        if constexpr (gate && RAPIDTT_JOB_SLOTS > 48) {
            if (cur_window != 0xffffffffu) cb_pop_front(0, xt);
            cb_wait_front(0, xt);
            cur_window = job;
        }
#endif
        if constexpr (!gate) {
            const uint32_t window = task >> 16;
            if (window != cur_window) {
                if (cur_window != 0xffffffffu) cb_pop_front(0, xt);
                cb_wait_front(0, xt);
                cur_window = window;
            }
        }
#endif
        for (uint32_t stripe = s_lo; stripe < s_hi; ++stripe) {
#if EXPERT_COLD || EXPERT_WARM
            if (ti) {
#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
                decode_stripe<blocks, projections>(cold, dest_id);
#else
                decode_stripe<blocks, projections>(cold);
#endif
                expert_store::use_weights(2);
                if constexpr (gate) clamped_silu_glu_tile_init();
                fmt_now = 2;
                ready = true;
            }
#endif
#if defined(EP_W4) && (EP_W4 & 4)
            if constexpr (gate && RAPIDTT_JOB_SLOTS <= 48) {
                if (!x_ready) {
                    cb_wait_front(0, xt);
                    x_ready = true;
                }
            }
#endif
            tile_regs_acquire();
            for (uint32_t op = 0; op < projections; ++op) {
                for (uint32_t offset=0; offset<xt; offset+=take*8) {
                    if (ti) {
                        cb_wait_front(17,take*8);
#ifdef EXPERT_SPLIT_HEADERS
                        cb_wait_front(18,take*8);
#else
                        if (!cold) cb_wait_front(18,take*8);
#endif
                    }
                    cb_wait_front(wcb,take*8);
                    if (pair) cb_wait_front(wcb_b,take*8);
                    expert_store::products(wcb, offset, take*8, op);
#if RAPIDTT_JOB_SLOTS > 48
                    if (pair_next) expert_store::products(wcb, xt+offset, take*8, op+projections);
#endif
                    if (ti) {
                        cb_pop_front(17,take*8);
#ifdef EXPERT_SPLIT_HEADERS
                        cb_pop_front(18,take*8);
#else
                        if (!cold) cb_pop_front(18,take*8);
#endif
                    }
                    cb_pop_front(wcb,take*8);
                    if (pair) cb_pop_front(wcb_b,take*8);
                }
            }
            for (uint32_t op = 0; op < projections; ++op) {
                MATH((sums::end<RAPIDTT_ROWS, 2>(op)));
#if RAPIDTT_JOB_SLOTS > 48
                if (pair_next) MATH((sums::end<RAPIDTT_ROWS, 2>(op+projections)));
#endif
            }
            if constexpr (gate) {
                clamped_silu_glu_tile(0, 1, 0, VectorMode::R);
                MATH((scale_gate_rows(coeff, 0u)));
#if RAPIDTT_JOB_SLOTS > 48
                if (pair_next) {
                    clamped_silu_glu_tile(2, 3, 2, VectorMode::R);
                    MATH((scale_gate_rows(coeff1, 2u)));
                }
#endif
                if (rot_h) {
#if RAPIDTT_JOB_SLOTS > 48
                    if (pair_next) {
                        // CB26 and CB16 have two entries, and an odd number of single tiles may have gone before: one at a time,
                        // so that the second one never lands behind the end of the buffer.
                        tile_regs_commit();
                        cb_reserve_back(26, 1);
                        tile_regs_wait();
                        pack_tile(0, 26);
                        cb_push_back(26, 1);
                        cb_reserve_back(26, 1);
                        pack_tile(2, 26);
                        tile_regs_release();
                        cb_push_back(26, 1);
                        reconfig_data_format_srca(wcb, 24);
                        matmul_init(26, 24, 0);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < 2; ++i) {
                            cb_wait_front(26, 1);
                            matmul_tiles(26, 24, 0, 0, i);
                            cb_pop_front(26, 1);
                        }
                    } else
#endif
                    {
                        tile_regs_commit();
                        cb_reserve_back(26, 1);
                        tile_regs_wait();
                        pack_tile(0, 26);
                        tile_regs_release();
                        cb_push_back(26, 1);
                        reconfig_data_format_srca(wcb, 24);
                        matmul_init(26, 24, 0);
                        cb_wait_front(26, 1);
                        tile_regs_acquire();
                        matmul_tiles(26, 24, 0, 0, 0);
                        cb_pop_front(26, 1);
                    }
#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
                    UNPACK((dest_id ^= 1u));
#endif
                    if (!ti && stripe + 1u < s_hi) {
                        expert_store::use_weights(fmt_now);
#if !(defined(EP_W4) && (EP_W4 & 4))
                        clamped_silu_glu_tile_init();
#endif
                    } else {
                        ready = false;
                    }
                }
            }
            tile_regs_commit();
#if RAPIDTT_JOB_SLOTS > 48
            if (pair_next) {
                cb_reserve_back(16, 1);
                tile_regs_wait();
                pack_tile(0, 16);
                cb_push_back(16, 1);
                cb_reserve_back(16, 1);
                pack_tile(gate ? (rot_h ? 1u : 2u) : 1u, 16);
                tile_regs_release();
                cb_push_back(16, 1);
            } else
#endif
            {
                cb_reserve_back(16, 1);
                tile_regs_wait();
                pack_tile(0, 16);
                tile_regs_release();
                cb_push_back(16, 1);
            }
#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
            UNPACK((dest_id ^= 1u));
#endif
        }
#if RAPIDTT_JOB_SLOTS > 48
        if (pair_next) cb_pop_front(0, 2u * xt);
#endif
    }
    if constexpr (!gate) {
        if (cur_window != 0xffffffffu) cb_pop_front(0, xt);
    }
#if defined(EP_W4) && (EP_W4 & 4)
    if constexpr (gate) {
        if (x_ready) cb_pop_front(0, xt);
        else if constexpr (RAPIDTT_JOB_SLOTS <= 48) {
            cb_wait_front(0, xt);
            cb_pop_front(0, xt);
        }
    }
#else
    if constexpr (gate) {
        if constexpr (RAPIDTT_JOB_SLOTS > 48) {
            if (cur_window != 0xffffffffu) cb_pop_front(0, xt);
        } else {
            cb_pop_front(0, xt);
        }
    }
#endif
    cb_pop_front(10, RAPIDTT_JOB_SLOTS);
#else
    // The flat round-robin assignment starts at this worker's index.
    if (cursor.pos >= count*stop) return;
    matmul_init(0, 1, 1);
    if constexpr (gate) clamped_silu_glu_tile_init();
#if (EXPERT_COLD || EXPERT_WARM) && defined(EP_FAST) && (EP_FAST & 262144)
    short_pack_setup();
#endif
    uint32_t fmt_now = 4;
    bool ready = false;   // the first processed job always selects its format
    [[maybe_unused]] bool rot_h = true;
    if constexpr (gate) cb_wait_front(24, 1);  // H32 tile, loaded once per program by DM0
    cb_wait_front(10, RAPIDTT_JOB_SLOTS);
    const auto* table = reinterpret_cast<const volatile uint32_t*>(get_tile_address(10, 0));
#if defined(EP_FAST) && (EP_FAST & 32768)
    // CB10 is complete before get_tile_address(10,0) returns on all 3 TRISCs and immutable until exit.
    expert_store::fence_l1();
#endif
    // Gate: one immutable K row of all source lanes for the entire queue.
    if constexpr (gate) cb_wait_front(0, xt);
    for (uint32_t job = 0; job < count; ++job) {
        const uint32_t first = cursor.next();
        if (first >= stop) continue;
#if defined(EP_FAST) && (EP_FAST & 32768)
        const uint32_t task = table[80*job + 16];
#else
        expert_store::fence_l1();
        const uint32_t task = read_tile_value(10,job,16);
#endif
        [[maybe_unused]] const volatile uint32_t* coeff = table + 80*(task&255u) + 5;
        if constexpr (gate) rot_h = task & (1u<<12);
        const uint32_t wire = (task>>8)&15;
        const bool ti = (EXPERT_COLD || EXPERT_WARM) && wire==1;
        const uint32_t fmt = ti || wire == 2 ? 2u : 4u;
        if (!ti && (!ready || fmt != fmt_now)) {
            expert_store::use_weights(fmt);
            if constexpr (gate) clamped_silu_glu_tile_init();
            fmt_now = fmt;
            ready = true;
        }
        const bool cold = job >= hot, pair = !cold && !ti;
        const uint32_t wcb = ti ? 19 : cold ? (fmt == 2 ? 13 : 12) : (fmt == 2 ? 6 : 1);
        const uint32_t wcb_b = fmt == 2 ? 14 : 4;
        if constexpr (!gate) cb_wait_front(0, xt);
        for (uint32_t stripe = first; stripe < stop; stripe += RAPIDTT_WORKERS) {
#if EXPERT_COLD || EXPERT_WARM
            if (ti) {
                decode_stripe<blocks, projections>(cold);
                expert_store::use_weights(2);
                if constexpr (gate) clamped_silu_glu_tile_init();
                fmt_now = 2;
                ready = true;
            }
#endif
            tile_regs_acquire();
            for (uint32_t op = 0; op < projections; ++op) {
                for (uint32_t offset=0; offset<xt; offset+=take*8) {
                    if (ti) {
                        cb_wait_front(17,take*8);
                        if (!cold) cb_wait_front(18,take*8);
                    }
                    cb_wait_front(wcb,take*8);
                    if (pair) cb_wait_front(wcb_b,take*8);
                    expert_store::products(wcb, offset, take*8, op);
                    if (ti) {
                        cb_pop_front(17,take*8);
                        if (!cold) cb_pop_front(18,take*8);
                    }
                    cb_pop_front(wcb,take*8);
                    if (pair) cb_pop_front(wcb_b,take*8);
                }
            }
            for (uint32_t op = 0; op < projections; ++op) MATH((sums::end<RAPIDTT_ROWS, 2>(op)));
            if constexpr (gate) {
                // The short M tiles have only the upper two DST faces.
                clamped_silu_glu_tile(0, 1, 0, VectorMode::R);
#if !(defined(EP_FAST) && (EP_FAST & 32768))
                MATH((expert_store::fence_l1()));
#endif
                MATH((scale_gate_rows(coeff)));
                if (rot_h) {
                    // Down-input rotation h' = h . blockdiag(H32): this stripe is one H32 block.
                    tile_regs_commit();
                    cb_reserve_back(26, 1);
                    tile_regs_wait();
                    pack_tile(0, 26);
                    tile_regs_release();
                    cb_push_back(26, 1);
                    reconfig_data_format_srca(wcb, 24);
                    matmul_init(26, 24, 0);
                    cb_wait_front(26, 1);
                    tile_regs_acquire();
                    matmul_tiles(26, 24, 0, 0, 0);
                    cb_pop_front(26, 1);
                    expert_store::use_weights(fmt_now);
                    clamped_silu_glu_tile_init();
                }
            }
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
            tile_regs_release();
            cb_push_back(16, 1);
        }
        if constexpr (!gate) cb_pop_front(0, xt);
    }
    if constexpr (gate) cb_pop_front(0, xt);
    cb_pop_front(10, RAPIDTT_JOB_SLOTS);
#endif
}
