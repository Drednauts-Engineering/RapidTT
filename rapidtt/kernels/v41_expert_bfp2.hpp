#pragma once
namespace expert_store {
// TT-NN has no BFP2_B dtype: CB6/CB13 are declared BFP4_B with 320-byte (BFP2_B tile) pages. After the
// regular reconfig to CB6 (tile size, face geometry, dst format), reprogram only srcA's input format to
// Bfp2_b (15). MATH keeps the same register format. (v41_weight_stream_compute.cpp expert_store::use_weights, unchanged.)
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE
// As in api/compute/matmul.h, a tile at a time, but MATH has another fidelity. UNPACK, PACK and the products by H32 take the usual calls.
constexpr auto bfp_fidelity = static_cast<decltype(MATH_FIDELITY)>(ckernel::MathFidelity::HiFi2);
#endif
template<bool gate=true>
inline void use_weights(uint32_t fmt) {
    const uint32_t cb = fmt == 2 ? 6 : 1;
#if defined(TRISC_MATH) && RAPIDTT_BFP_PHASE
    if constexpr (!gate) {
        matmul_init(0, cb, 1);
    } else {
        state_configure(cb, 0, __builtin_LINE());
        llk_math_matmul_init<bfp_fidelity, MM_THROTTLE>(0, cb, 1);
#if RAPIDTT_BFP_PHASE == 2
        bfp_second_phase();
#endif
    }
#else
    matmul_init(0, cb, 1);
#endif
    reconfig_data_format_srca(cb);
    if (fmt == 2) {
        UNPACK(({
            const uint32_t id = get_operand_id(cb);
            _llk_unpack_reconfig_data_format_srca_impl_<DST_ACCUM_MODE, p_dim_stride_target::IGNORE, false>(
                15u, unpack_dst_format[id], get_local_cb_interface(id).fifo_page_size,
                get_operand_face_r_dim(id), get_operand_num_faces(id));
        }));
    }
}
}  // namespace expert_store

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
inline void scale_gate_rows(const volatile uint32_t* coeff) {
    // v41_weight_stream_compute.cpp scale_gate_rows (non-paired): FP32 DST, one coefficient per physical X lane.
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

