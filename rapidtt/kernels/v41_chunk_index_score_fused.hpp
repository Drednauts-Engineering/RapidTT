#include "v41_chunk_compute_fence.hpp"
// The scores of the learned index, product and sum of the heads in one loop:
// 1. 41 cycles for a pair of keys: SFPLOADMACRO runs the ReLU (on even cycles, 2 behind the load) and the product by the weight (on odd ones, 5 behind it)
//    beside the sums. Two units never write in the same cycle. The replay buffer has the 16 instructions of the sum.
// 2. Up to four queries come out in one tile: t=0 in column 0 of the faces 0 and 2, t=1 in column 1, t=2 and t=3 in the faces 1 and 3. So there is one pack for
//    all.
// 3. CB 1 has eight queries, LREG11..14 the weights of the heads.
#define kernel_main unused_score_2
#include "v41_index_score_compute.cpp"
#undef kernel_main

namespace chunk_index_score {
constexpr uint32_t G = ROWS_SCORE_GROUP, rows = ROWS_SCORE_QUERIES, K_SLOTS = ROWS_SCORE_KSLOTS;
static_assert(G == 4);

constexpr bool mm_row_mop = (MM_THROTTLE == 0);

#ifdef TRISC_UNPACK
inline void unpack_ab_block_k4(uint32_t cb_k, uint32_t keys, uint32_t query) {
    const uint32_t op_k = get_operand_id(cb_k);
    const uint32_t op_q = get_operand_id(24);
    const uint32_t sz_k = get_local_cb_interface(op_k).fifo_page_size;
    const uint32_t sz_q = get_local_cb_interface(op_q).fifo_page_size;
    uint32_t addr_k = get_local_cb_interface(op_k).fifo_rd_ptr - 1u + keys * sz_k;
    uint32_t addr_q = get_local_cb_interface(op_q).fifo_rd_ptr - 1u + query * sz_q;
    const uint32_t stride_k = 4u * sz_k;
    volatile std::uint32_t* cfg = get_cfg_pointer();
    for (uint32_t k = 0u; k < 4u; ++k) {
        wait_for_next_context(2);
        if (unp_cfg_context == 0) {
            cfg[THCON_SEC0_REG3_Base_address_ADDR32] = addr_q;
            cfg[THCON_SEC1_REG3_Base_address_ADDR32] = addr_k;
        } else {
            cfg[THCON_SEC0_REG3_Base_cntx1_address_ADDR32] = addr_q;
            cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = addr_k;
        }
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        TTI_UNPACR(SrcA, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);

        uint32_t ak = addr_k;
        for (uint32_t t = 1u; t < G; ++t) {
            ak += stride_k;
            wait_for_next_context(2);
            if (unp_cfg_context == 0) {
                cfg[THCON_SEC1_REG3_Base_address_ADDR32] = ak;
            } else {
                cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = ak;
            }
            semaphore_post(semaphore::UNPACK_SYNC);
            TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
            TTI_UNPACR(SrcB, 0, 0, 0, 0, 1 /*OvrdThreadId*/, 1 /*Dvalid*/, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
            t6_semaphore_get(semaphore::UNPACK_SYNC);
            switch_config_context(unp_cfg_context);
        }
        addr_k += sz_k;
        addr_q += sz_q;
    }
}
#endif

ALWI void mm_init(uint32_t cb_k) {
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE>(cb_k, 24, 1)));
    UNPACK((llk_unpack_AB_matmul_init(cb_k, 24, 1)));
}
ALWI void mm_tile(uint32_t cb_k, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(cb_k, 24, i0, i1)));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE>(dst)));
}
ALWI void mm_init_block(uint32_t cb_k) {
    MATH((llk_math_matmul_init<MathFidelity::LoFi, MM_THROTTLE, mm_row_mop>(cb_k, 24, 1, 1, G)));
    UNPACK((llk_unpack_AB_matmul_init(cb_k, 24, 1, 1, G, 4)));
}
ALWI void product4_block(uint32_t cb_k, uint32_t keys, uint32_t query) {
    UNPACK((unpack_ab_block_k4(cb_k, keys, query)));
    MATH((llk_math_matmul<MathFidelity::LoFi, MM_THROTTLE, mm_row_mop>(0, 1, G, 4)));
}

inline void product4(uint32_t cb_k, uint32_t keys, uint32_t query, uint32_t dst) {
    for (uint32_t k = 0; k < 4; ++k) mm_tile(cb_k, keys + k, query + k, dst);
}

ALWI void pack_release_no_clear() {
    PACK((_llk_pack_dest_section_done_<DST_SYNC_MODE, true, false>()));
}

#ifdef TRISC_MATH
constexpr uint32_t load_f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
constexpr uint32_t store_f32 = sfpi::SFPSTORE_MOD0_FMT_FP32;

#define ROWS_SFPLM(seq, lreg, addr) \
    TTI_SFPLOADMACRO(((seq) << 2) | ((lreg) & 3u), load_f32, ADDR_MOD_7, (addr) | (((lreg) >> 2) & 1u))

inline void init_relu_macros() {
    _llk_math_eltwise_sfpu_start_(0);
    // InstructionTemplate[0..2] (mux 4, 5, 6):
    //   mux 4: Simple SFPSWAP(VC=LCONST_0, VD=12, ALL_ROWS_MAX=1) -> with LaneConfig=0x100, VD = max(0, VD) = ReLU(VD)
    //   mux 5: MAD SFPMUL(12, 0, LCONST_0, 13, 0) -> L[d] = L12 * L[d] = w1 * ReLU
    //   mux 6: MAD SFPMUL(14, 0, LCONST_0, 14, 0) -> L[d] = L14 * L[d] = w3 * ReLU
    TTI_SFPSWAP(0, p_sfpu::LCONST_0, 12, 1);
    TTI_SFPMUL(12, 0, p_sfpu::LCONST_0, 13, 0);
    TTI_SFPMUL(14, 0, p_sfpu::LCONST_0, 14, 0);
    TTI_SFPNOP;
    // SequenceReg[0] (dest=4): Simple ReLU delay=1 (+2 cy, ready @+4) + MAD NOP @+2: 0x00000A8C
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0x0A8Cu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000u);
    TTI_SFPCONFIG(0, 4, 0);
    // SequenceReg[1] (dest=5): Simple ReLU @+2 (even) + MAD w1* delay=4 (@+5 odd, ready @+7): 0x0000A58C
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xA58Cu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000u);
    TTI_SFPCONFIG(0, 5, 0);
    // SequenceReg[2] (dest=6): Simple ReLU @+2 (even) + MAD w3* delay=4 (@+5 odd, ready @+7): 0x0000A68C
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xA68Cu);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x0000u);
    TTI_SFPCONFIG(0, 6, 0);
    // Misc (dest=8): WaitForElapsedInstructions on all 4 sequences (0x0F00).
    TTI_SFPCONFIG(0x0F00u, 8, 1);
    // LaneConfig (dest=0xF): bit 8 = reverse SFPSWAP max/min (index tracking bit 2 = 0).
    TTI_SFPCONFIG(0x0100u, 0xF, 1);
    TTI_SFPNOP;
    TTI_SFPNOP;
    // Record constant 16-instruction reduction core (+19..+34) into SFPU-reserved REPLAY[0..15]
    // (FPU matmul uses REPLAY[16..23] per ckernel::math::replay_buf_offset = 16).
    constexpr uint32_t rot = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    TTI_REPLAY(0, 16, 0, 1);
    TTI_SFPSHFT2(0, 0, 0, rot);                           // +19: L0=ROR3(s0) [rdy@+21]
    TTI_SFPMAD(7, 13, 6, 6, 0);                           // +20: L6=r1 [rdy@+22]
    TTI_SFPSHFT2(0, 0, 0, rot);                           // +21: L0=ROR4(s0) [rdy@+23]
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 6, 5, 0);             // +22: L5=s1 [rdy@+24]
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 0, 1, 0);             // +23: L1=s0' [rdy@+25]
    TTI_SFPSHFT2(0, 5, 4, rot);                           // +24: L4=ROR1(s1) [rdy@+26]
    TTI_SFPSHFT2(0, 1, 0, rot);                           // +25: L0=ROR1(s0') [rdy@+27]
    TTI_SFPSHFT2(0, 4, 4, rot);                           // +26: L4=ROR2(s1) [rdy@+28]
    TTI_SFPSHFT2(0, 0, 0, rot);                           // +27: L0=ROR2(s0') [rdy@+29]
    TTI_SFPSHFT2(0, 4, 4, rot);                           // +28: L4=ROR3(s1) [rdy@+30]
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 0, 1, 0);             // +29: L1=s0'' [rdy@+31]
    TTI_SFPSHFT2(0, 4, 4, rot);                           // +30: L4=ROR4(s1) [rdy@+32]
    TTI_SFPSHFT2(0, 1, 0, rot);                           // +31: L0=ROR1(s0'') [rdy@+33]
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 4, 5, 0);             // +32: L5=s1' [rdy@+34]
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 0, 1, 0);             // +33: L1=s0''' [rdy@+35]
    TTI_SFPSHFT2(0, 5, 4, rot);                           // +34: L4=ROR1(s1') [rdy@+36]
    _llk_math_eltwise_sfpu_done_();
}

inline void restore_relu_state() {
    _llk_math_eltwise_sfpu_start_(0);
    TTI_SFPCONFIG(0x0000u, 0xF, 1);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0xBF80u);
    TTI_SFPCONFIG(0, p_sfpu::LREG11, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

template<uint32_t BASE_ROW>
inline void load_gate_lregs(uint32_t slot) {
    const uint32_t r = BASE_ROW + ((slot & 4u) ? 32u : 0u) + (slot & 3u) * 4u;
    _llk_math_eltwise_sfpu_start_(0);
    TT_SFPLOAD(0, load_f32, ADDR_MOD_7, r + 0u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 11, 0);
    TT_SFPLOAD(0, load_f32, ADDR_MOD_7, r + 2u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 12, 0);
    TT_SFPLOAD(0, load_f32, ADDR_MOD_7, r + 16u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 13, 0);
    TT_SFPLOAD(0, load_f32, ADDR_MOD_7, r + 18u);
    TTI_SFPNOP;
    TTI_SFPCONFIG(0, 14, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();
}

inline void clear_dst_tiles(uint32_t n) {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::get_dest_buffer_base());
    TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 0);
    TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 1);
    TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 2);
    TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 3);
    if (n > 1u) {
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 4);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 5);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 6);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 7);
    }
    if (n > 2u) {
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 8);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 9);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 10);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 11);
    }
    if (n > 3u) {
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 12);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 13);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 14);
        TTI_ZEROACC(p_zeroacc::CLR_16, 1, 0, ADDR_MOD_7, 15);
    }
}

// The loop of 41 cycles: ReLU on even cycles, the product by w1 or w3 on odd ones, and the sum with FMAs between them.
template<uint32_t R0, uint32_t R1, uint32_t DST0, bool FIRST, uint32_t PREV_DST>
inline __attribute__((always_inline)) void relu_reduce_pair_lm() {
    constexpr uint32_t rot = sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1;
    if constexpr (FIRST) {
        ROWS_SFPLM(1u, 0, R0 + 2u);                        // +0:  L0=R0+2   | S@+2, M(w1*)@+5 -> L0@+7
        TTI_SFPNOP;                                       // +1
        ROWS_SFPLM(0u, 1, R0);                             // +2:  L1=R0     | S@+4 -> L1@+6
        TTI_SFPNOP;                                       // +3
        ROWS_SFPLM(2u, 2, R0 + 18u);                       // +4:  L2=R0+18  | S@+6, M(w3*)@+9 -> L2@+11
        TTI_SFPNOP;                                       // +5:  [M(w1*L0)@+5]
        ROWS_SFPLM(0u, 3, R0 + 16u);                       // +6:  L3=R0+16  | S@+8 -> L3@+10
    } else {
        ROWS_SFPLM(1u, 0, R0 + 2u);                        // +0:  L0=R0+2   | S@+2, M(w1*)@+5 -> L0@+7
        TTI_SFPADD(p_sfpu::LCONST_1, 5, 4, 5, 0);         // +1:  prev L5=s1''' [rdy@+3]
        ROWS_SFPLM(0u, 1, R0);                             // +2:  L1=R0     | S@+4 -> L1@+6
        TTI_SFPMULI(0x3C80u, 5, 0);                       // +3:  prev L5*=1/64 [rdy@+5]
        ROWS_SFPLM(2u, 2, R0 + 18u);                       // +4:  L2=R0+18  | S@+6, M(w3*)@+9 -> L2@+11
        TTI_SFPSTORE(5, store_f32, ADDR_MOD_7, PREV_DST); // +5:  store prev L5 -> PREV_DST [M(w1*L0)@+5]
        ROWS_SFPLM(0u, 3, R0 + 16u);                       // +6:  L3=R0+16  | S@+8 -> L3@+10
    }
    TTI_SFPMAD(1, 11, 0, 1, 0);                           // +7:  L1=l0 [rdy@+9]  (L1@+6, L0@+7 ready)
    ROWS_SFPLM(0u, 5, R1);                                 // +8:  L5=R1     | S@+10 -> L5@+12
    TTI_SFPNOP;                                           // +9:  [M(w3*L2)@+9 -> L2@+11]
    ROWS_SFPLM(1u, 4, R1 + 2u);                            // +10: L4=R1+2   | S@+12, M(w1*)@+15 -> L4@+17
    TTI_SFPMAD(3, 13, 2, 2, 0);                           // +11: L2=r0 [rdy@+13] (L3@+10, L2@+11 ready)
    ROWS_SFPLM(2u, 6, R1 + 18u);                           // +12: L6=R1+18  | S@+14, M(w3*)@+17 -> L6@+19
    TTI_SFPADD(p_sfpu::LCONST_1, 1, 2, 1, 0);             // +13: L1=s0 [rdy@+15] (l0@+9, r0@+13 ready)
    ROWS_SFPLM(0u, 7, R1 + 16u);                           // +14: L7=R1+16  | S@+16 -> L7@+18
    TTI_SFPSHFT2(0, 1, 0, rot);                           // +15: L0=ROR1(s0) [rdy@+17] [M(w1*L4)@+15 -> L4@+17]
    TTI_SFPNOP;                                           // +16: [S@+16 -> L7@+18]
    TTI_SFPSHFT2(0, 0, 0, rot);                           // +17: L0=ROR2(s0) [rdy@+19] [M(w3*L6)@+17 -> L6@+19]
    TTI_SFPMAD(5, 11, 4, 5, 0);                           // +18: L5=l1 [rdy@+20] (L5@+12, L4@+17 ready)
    TTI_REPLAY(0, 16, 0, 0);                              // +19..+34: recorded 16-insn reduction core
    TTI_SFPMULI(0x3C80u, 1, 0);                           // +35: L1*=1/64 [rdy@+37]
    TTI_SFPSHFT2(0, 4, 4, rot);                           // +36: L4=ROR2(s1') [rdy@+38]
    TTI_SFPSTORE(1, store_f32, ADDR_MOD_7, DST0);         // +37: store L1 -> DST0
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 4, 5, 0);             // +38: L5=s1'' [rdy@+40]
    TTI_SFPNOP;                                           // +39
    TTI_SFPSHFT2(0, 5, 4, rot);                           // +40: L4=ROR1(s1'') [rdy@next+1]
}

template<uint32_t LAST_DST>
inline __attribute__((always_inline)) void relu_reduce_epilogue() {
    TTI_SFPNOP;                                           // +0: wait L4@+1
    TTI_SFPADD(p_sfpu::LCONST_1, 5, 4, 5, 0);             // +1: L5=s1''' [rdy@+3]
    TTI_SFPNOP;                                           // +2
    TTI_SFPMULI(0x3C80u, 5, 0);                           // +3: L5*=1/64 [rdy@+5]
    TTI_SFPNOP;                                           // +4
    TTI_SFPSTORE(5, store_f32, ADDR_MOD_7, LAST_DST);     // +5: store L5 -> LAST_DST
}

__attribute__((noinline)) void relu_reduce_heads_n(uint32_t n) {
    _llk_math_eltwise_sfpu_start_(0);
    // Tile 0 (reads DST[0] 0..63 -> stores to DST[0] Face 0/2 col 0: 0,4,8,12,32,36,40,44):
    relu_reduce_pair_lm<0u,   4u,   0u,  true,  0u>();
    relu_reduce_pair_lm<8u,   12u,  8u,  false, 4u>();
    relu_reduce_pair_lm<32u,  36u,  32u, false, 12u>();
    relu_reduce_pair_lm<40u,  44u,  40u, false, 36u>();
    if (n == 1u) {
        relu_reduce_epilogue<44u>();
        _llk_math_eltwise_sfpu_done_();
        return;
    }
    // Tile 1 (reads DST[1] 64..127 -> stores to DST[0] Face 0/2 col 8: 2,6,10,14,34,38,42,46):
    relu_reduce_pair_lm<64u,  68u,  2u,  false, 44u>();
    relu_reduce_pair_lm<72u,  76u,  10u, false, 6u>();
    relu_reduce_pair_lm<96u,  100u, 34u, false, 14u>();
    relu_reduce_pair_lm<104u, 108u, 42u, false, 38u>();
    if (n == 2u) {
        relu_reduce_epilogue<46u>();
        _llk_math_eltwise_sfpu_done_();
        return;
    }
    // Tile 2 (reads DST[2] 128..191 -> stores to DST[0] Face 1/3 col 0: 16,20,24,28,48,52,56,60):
    relu_reduce_pair_lm<128u, 132u, 16u, false, 46u>();
    relu_reduce_pair_lm<136u, 140u, 24u, false, 20u>();
    relu_reduce_pair_lm<160u, 164u, 48u, false, 28u>();
    relu_reduce_pair_lm<168u, 172u, 56u, false, 52u>();
    if (n == 3u) {
        relu_reduce_epilogue<60u>();
        _llk_math_eltwise_sfpu_done_();
        return;
    }
    // Tile 3 (reads DST[3] 192..255 -> stores to DST[0] Face 1/3 col 8: 18,22,26,30,50,54,58,62):
    relu_reduce_pair_lm<192u, 196u, 18u, false, 60u>();
    relu_reduce_pair_lm<200u, 204u, 26u, false, 22u>();
    relu_reduce_pair_lm<224u, 228u, 50u, false, 30u>();
    relu_reduce_pair_lm<232u, 236u, 58u, false, 54u>();
    relu_reduce_epilogue<62u>();
    _llk_math_eltwise_sfpu_done_();
}
#endif

inline void tilize_one_query(uint32_t i) {
    const uint32_t src_cb = (i & 1) ? 2 : 0;
    cb_reserve_back(24, 4);
    reconfig_data_format_srca(src_cb);
    pack_reconfig_data_format(24);
    tilize_init(src_cb, 4, 24);
    cb_wait_front(src_cb, 4);
    tilize_block(src_cb, 4, 24, 0, 0);
    cb_pop_front(src_cb, 4);
    tilize_uninit(src_cb, 24);
    pack_reconfig_data_format(16);
    cb_push_back(24, 4);
    cb_wait_front(24, 4 * (i + 1));
}
}  // namespace chunk_index_score

void kernel_main() {
    using namespace chunk_index_score;
    compute_kernel_hw_startup<SrcOrder::Reverse>(25, 24, 16);
    const uint32_t tasks = get_arg_val<uint32_t>(0);

#if defined(INDEX_SUBSET) && !INDEX_SUBSET
    constexpr bool striped=true;
#else
    constexpr bool striped=false;
#endif
    constexpr uint32_t SC_GRPS = striped ? K_SLOTS : 2 * K_SLOTS;
    for (uint32_t task = 0; task < tasks; ++task) {
        cb_wait_front(9, 1);
        uint32_t live[rows], count = 0, blocks = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t n = read_tile_value(9, 0, i);
            if (n) live[count++] = n;
            if (n > blocks) blocks = n;
        }
        const uint32_t qg = read_tile_value(9, 0, rows);
        cb_pop_front(9, 1);
        if (!blocks) continue;

        MATH((init_relu_macros()));
        const uint32_t total_grps = (blocks + G - 1) / G;
        for (uint32_t grp_begin = 0; grp_begin < total_grps; grp_begin += SC_GRPS) {
            const uint32_t grp_end = grp_begin + SC_GRPS < total_grps ? grp_begin + SC_GRPS : total_grps;
            const uint32_t sc_grps = grp_end - grp_begin;
            const uint32_t n_even = (sc_grps + 1) / 2;
            const uint32_t n_odd = sc_grps / 2;
            uint32_t waited_even = 0, waited_odd = 0;
            const uint32_t bank = 25 + (grp_begin / K_SLOTS & 1);
            if constexpr(striped) cb_wait_front(bank,4*G*K_SLOTS);

            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t b_start = grp_begin * G;
                if (grp_begin == 0) {
                    tilize_one_query(i);
                    if (i == 0) cb_wait_front(1, 1);
                } else {
                    if (b_start >= live[i]) continue;
                    reconfig_data_format_srca(24, 1);
                }

                const uint32_t rem_blocks = live[i] - b_start;
                const uint32_t wt = i >> 3u;

                bool blk_mode = rem_blocks >= G;

                uint32_t done_i = 0;
                for (uint32_t g_idx = 0; g_idx < sc_grps; ++g_idx) {
                    const uint32_t slot = striped ? g_idx : g_idx >> 1;
                    const uint32_t grp = striped ? grp_begin+slot : (g_idx & 1) == 0
                        ? grp_begin + 2 * ((slot + qg) % n_even)
                        : grp_begin + 1 + 2 * ((slot + qg) % n_odd);
                    const uint32_t b0 = grp * G;
                    if (b0 >= live[i]) continue;
                    const uint32_t n = live[i] - b0 < G ? live[i] - b0 : G;
                    const uint32_t cb_k = striped ? bank : (g_idx & 1) ? 26 : 25;
                    if constexpr(!striped) {
                    if ((g_idx & 1) == 0) {
                        if (slot + 1 > waited_even) {
                            cb_wait_front(25, 4 * G * (slot + 1));
                            waited_even = slot + 1;
                        }
                    } else {
                        if (slot + 1 > waited_odd) {
                            cb_wait_front(26, 4 * G * (slot + 1));
                            waited_odd = slot + 1;
                        }
                    }
                    }
                    const uint32_t k_off = 4 * G * slot;
                    if (done_i == 0u) {
                        tile_regs_acquire();
                        copy_init(1);
                        copy_tile(1, wt, 0);
                        MATH((load_gate_lregs<0u>(i & 7u)));
                        reconfig_data_format_srca(1, 24);
                        blk_mode = (n == G);
                        if (blk_mode) mm_init_block(25);
                        else mm_init(25);
                        // copy_tile(1, wt, 0) only dirtied DST[0]; DST[1..3] are already HW-zeroed.
                        MATH((clear_dst_tiles(1u)));
                    } else {
                        if (n == G && !blk_mode) {
                            mm_init_block(25);
                            blk_mode = true;
                        } else if (n < G && blk_mode) {
                            mm_init(25);
                            blk_mode = false;
                        }
                        tile_regs_acquire();
                    }
                    if (n == G) product4_block(cb_k, k_off, 4 * i);
                    else for (uint32_t t = 0; t < n; ++t) product4(cb_k, k_off + 4 * t, 4 * i, t);
                    MATH((relu_reduce_heads_n(n)));
                    tile_regs_commit();
                    cb_reserve_back(16, 1);
                    tile_regs_wait();
                    pack_tile(0, 16);
                    tile_regs_release();
                    cb_push_back(16, 1);
                    ++done_i;
                }
            }

            if constexpr(striped) {
                cb_pop_front(bank,4*G*K_SLOTS);
                continue;
            }
            cb_wait_front(25, 4 * G * K_SLOTS);
            cb_pop_front(25, 4 * G * K_SLOTS);
            if (n_odd > 0) {
                cb_wait_front(26, 4 * G * K_SLOTS);
                cb_pop_front(26, 4 * G * K_SLOTS);
            }
        }
        MATH((restore_relu_state()));

        if (count < rows) {
            const uint32_t pad = 4 * (rows - count);
            cb_reserve_back(24, pad);
            cb_push_back(24, pad);
            cb_wait_front(24, 4 * rows);
        }
        cb_pop_front(24, 4 * rows);
        cb_pop_front(1, 1);
    }
}
