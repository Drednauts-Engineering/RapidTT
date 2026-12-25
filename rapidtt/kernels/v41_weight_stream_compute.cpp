#include "api/compute/matmul.h"
#include "v41_unpack_run.hpp"
#include "v41_phase_sums.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/clamped_silu_glu.h"
#if RAPIDTT_BF16_CB == 17
#include "api/compute/reconfig_data_format.h"
#endif
#ifndef RAPIDTT_WEIGHT_PAGE
#define RAPIDTT_WEIGHT_PAGE 16384
#endif
#ifndef RAPIDTT_ROWS
#define RAPIDTT_ROWS 32
#endif
#ifndef RAPIDTT_BF16_CB
#define RAPIDTT_BF16_CB 0
#endif
#ifndef RAPIDTT_WORKERS
#define RAPIDTT_WORKERS 0
#endif
#ifndef RAPIDTT_BFP_PHASE
#define RAPIDTT_BFP_PHASE 0
#endif
#if RAPIDTT_WORKERS
#include "v41_stripes.hpp"
#endif

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"

inline void scale_gate_rows(const volatile uint32_t* coeff) {
    // In FP32 DST each four-row band spans even/odd vectors in both
    // faces. One coefficient for each row.
    _llk_math_eltwise_sfpu_start_(0);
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
#if RAPIDTT_WORKERS
    StripeCursor cursor{get_arg_val<uint32_t>(1)};
    constexpr uint32_t stop = RAPIDTT_STRIPES;
    constexpr uint32_t step = RAPIDTT_WORKERS;
#else
    constexpr uint32_t fixed_stripes = get_compile_time_arg_val(1);
#if RAPIDTT_BF16_CB == 17
    const uint32_t first = get_arg_val<uint32_t>(2);
#else
    constexpr uint32_t first = 0;
#endif
    const uint32_t stop = first + (fixed_stripes ? fixed_stripes : get_arg_val<uint32_t>(1));
    constexpr uint32_t step = 1;
#endif
    constexpr bool gate = get_compile_time_arg_val(2);
    constexpr uint32_t projections = gate ? 2 : 1;
    constexpr uint32_t phases = RAPIDTT_BFP_PHASE ? 2 : 4, each = sums::tiles<RAPIDTT_ROWS, phases>;    // of the fidelity (HiFi2 or HiFi4), and tiles of DST for a projection
    static_assert(projections*each <= 4);
    // SrcA takes CB1's native format and tile stride. Transpose [N,K]
    // on unpack. Only the page bytes vary, never the number of K tiles.
    constexpr uint32_t tiles_per_page = 8;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    const uint32_t count = get_arg_val<uint32_t>(0);
#if RAPIDTT_WORKERS
    // The flat round-robin assignment starts at this worker's index.
    // Empty buckets and idle workers need no matmul or GLU setup.
    if (cursor.pos >= count*stop) return;
#endif
    matmul_init(0, 1, 1);
    run::begin<RAPIDTT_ROWS>(0, 1);
#if RAPIDTT_BFP_PHASE == 2
    // BFP4 weights have none of the lower bits that phase 1 of HiFi2 takes. Phase 2 takes those of the input instead.
    static_assert(RAPIDTT_WEIGHT_PAGE == 4608 && (RAPIDTT_ROWS == 8 || RAPIDTT_ROWS == 1));
    MATH((sums::begin<RAPIDTT_ROWS, phases, 2>()));
#else
    MATH((sums::begin<RAPIDTT_ROWS, phases, 1>()));
#endif
    if constexpr (gate) clamped_silu_glu_tile_init();
    for (uint32_t job = 0; job < count; ++job) {
#if RAPIDTT_WORKERS
        const uint32_t first = cursor.next();
        if (first >= stop) continue;
#endif
        [[maybe_unused]] const volatile uint32_t* coeff = nullptr;
        if constexpr (gate) {
            cb_wait_front(10, 1);
            coeff = reinterpret_cast<const volatile uint32_t*>(get_tile_address(10, 0)) + 5;
        }
        for (uint32_t stripe = first; stripe < stop; stripe += step) {
            tile_regs_acquire();
            for (uint32_t op = 0; op < projections; ++op) {
#if RAPIDTT_WEIGHT_PAGE != 16384
                constexpr uint32_t take = RAPIDTT_BURST;
#else
                constexpr uint32_t take = 1;
#endif
                static_assert(blocks % take == 0);
                constexpr uint32_t tiles = take*tiles_per_page;
                for (uint32_t b = 0; b < blocks; b += take) {
                    cb_wait_front(1, tiles);
                    cb_wait_front(4, tiles);
                    for (uint32_t k = 0; k < tiles; k += run::MOST) {
                        const uint32_t at = b*tiles_per_page+k, some = tiles-k < run::MOST ? tiles-k : run::MOST;
                        cb_wait_front(0, at+some);                  // what lies behind may still be on its way: the input comes in the order of K
                        run::tiles(0, 1, at, k, some);
                        MATH((sums::add<RAPIDTT_ROWS, phases>(op*each, some)));
                    }
                    cb_pop_front(1, tiles);
                    cb_pop_front(4, tiles);
                }
            }
            for (uint32_t op = 0; op < projections; ++op) MATH((sums::end<RAPIDTT_ROWS, phases>(op*each)));
            if constexpr (gate) {
                // The short M tiles have only the upper two DST faces.
                // Keep the same sigmoid, clamp and rounding on live rows.
                clamped_silu_glu_tile(0, each, 0, RAPIDTT_ROWS <= 16 ? VectorMode::R : VectorMode::RC);
                MATH((scale_gate_rows(coeff)));
            }
            tile_regs_commit();
            cb_reserve_back(16, 1);
            tile_regs_wait();
            pack_tile(0, 16);
#if RAPIDTT_BF16_CB == 17
            // Reuse the same FP32 DST before release. Only Q_a (not KV)
            // has a second consumer, with identical tile geometry in BF16.
            if (stripe < 40) {
                cb_reserve_back(17, 1);
                pack_reconfig_data_format(16, 17);
                pack_tile(0, 17);
                pack_reconfig_data_format(17, 16);
                cb_push_back(17, 1);
            }
#endif
            tile_regs_release();
            cb_push_back(16, 1);
        }
        cb_wait_front(0, blocks*tiles_per_page);                    // also on a core without a stripe
        cb_pop_front(0, blocks*tiles_per_page);
        if constexpr (gate) cb_pop_front(10, 1);
    }
}
