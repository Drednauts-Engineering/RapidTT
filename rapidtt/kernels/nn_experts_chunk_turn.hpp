#pragma once
// The rows of down to eight MXFP4 tiles at a time, without the exponents (nn_experts_chunk_tiles.hpp). Each tile has 32 outputs, each output
// two lines of 16 inner values. A line has two words, each of eight nibbles. Here a word comes with eight outputs for one inner value instead.
#ifdef TRISC_MATH
#include "llk_math_transpose_dest.h"
#endif
namespace experts::tiles {
constexpr uint32_t groups = columns*piece;             // of eight tiles, in a unit

#ifdef TRISC_UNPACK
// A slot s of the unit, one group g of 256 outputs (32 words). Rows stand bank by bank, with the marked ones first in each bank.
inline void unpack(uint32_t count) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    constexpr uint32_t words = static_cast<uint32_t>(DataFormat::Int32), line = 32;
    wait_for_idle();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(words);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(words);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(line*piece | line*piece << 16);
    cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>(line*4);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(16*(4+DEST_REGISTER_HALF_SIZE*unp_cfg_context));
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(16*(4+DEST_REGISTER_HALF_SIZE*(unp_cfg_context ^ 1)));
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0);
    TTI_SETADCXX(p_setadc::UNP_A, line-1, 0);
    const uint32_t base = mxfp4::base(cb_raw);
    const auto marks = reinterpret_cast<const volatile uint32_t*>((base << cb_addr_shift)+raw_bytes)+size+1;
    for (uint32_t u = 0; u < count; ++u) {
        cb_wait_front(cb_raw, 1);
        invalidate_l1_cache();
        uint32_t kept = 0;
        for (uint32_t c = 0; c < columns; ++c) {
            const uint32_t bits = NN_MARK_BYTES ? marks[c] : ~0u;
            uint8_t z[32];
            // A whole row's stride on the L1 side (z fits in 8 bits), but only the 32 words of one group on the DST side.
            for (uint32_t s = 0; s < 32; ++s) {
                const uint32_t i = (bits >> s) & 1 ? kept++ : NN_KEPT+32*c+s-kept;
                // DST row [s3 s0 s2 s1 s4 t2], column [t1 t0 o4 o3], nibbles [o2 o1 o0]. t: tile within the eight, o: output.
                z[(s&8)*2+(s&1)*8+(s&6)+s/16] = i%8*(4*columns)+i/8;
            }
            for (uint32_t g = 0; g < piece; ++g) {
                wait_for_next_context(2);
                get_cfg_pointer()[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] = base-1+g*8;
                semaphore_post(semaphore::UNPACK_SYNC);
                t6_semaphore_wait_on_zero<p_stall::STALL_SYNC | p_stall::STALL_UNPACK>(semaphore::PACK_DONE);
                t6_semaphore_get(semaphore::PACK_DONE);
                TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
                TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
                for (uint32_t j = 0; j < 32; ++j) {
                    TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_Z, z[j]);
                    TTI_UNPACR(SrcA, 0b00010000, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
                }
                t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(semaphore::UNPACK_TO_DEST);
                t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
                t6_semaphore_get(semaphore::UNPACK_SYNC);
                switch_config_context(unp_cfg_context);
                _llk_unpack_set_srcb_dummy_valid_();
            }
        }
        cb_pop_front(cb_raw, 1);
    }
}
#endif

#ifdef TRISC_MATH
constexpr uint32_t load = sfpi::SFPLOAD_MOD0_FMT_INT32, store = sfpi::SFPSTORE_MOD0_FMT_INT32;
// A stage of the 8 by 8 transpose. In 32 lanes at once, exchange the high part of a and low part of b.
// Of a and b, gap rows apart, t = ((a >> part) ^ b) & mask; a ^= t << part; b ^= t. Each pass skips the b's it has already done.
template <uint32_t part, uint32_t gap, uint32_t mask>
ALWI void swap() {
    using namespace ckernel;
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_UPPER, mask >> 16);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_LOWER, mask & 0xffff);
    load_replay_buf<Exec>(0, 10, [] {
        TTI_SFPLOAD(0, load, ADDR_MOD_7, 0);
        TTI_SFPLOAD(1, load, ADDR_MOD_7, gap);
        TTI_SFPSHFT(4096-part, 0, 2, 5);
        TTI_SFPXOR(0, 1, 2, 0);
        TTI_SFPAND(0, 7, 2, 0);
        TTI_SFPXOR(0, 2, 1, 0);
        TTI_SFPSHFT(part, 2, 2, 5);
        TTI_SFPXOR(0, 2, 0, 0);
        TTI_SFPSTORE(1, store, ADDR_MOD_7, gap);
        TTI_SFPSTORE(0, store, ADDR_MOD_4, 0);
    });
#pragma GCC unroll 15
    for (uint32_t i = 1; i < 16; ++i) {
        if (2*i % gap == 0) {
            if constexpr (gap == 16) { TTI_INCRWC(0, 8, 0, 0); TTI_INCRWC(0, 8, 0, 0); }
            else TTI_INCRWC(0, gap, 0, 0);
        }
        TTI_REPLAY(0, 10, 0, 0);
    }
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}
inline void transpose(uint32_t total) {
    using namespace ckernel;
    mxfp4::first_half();
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    _llk_math_transpose_dest_init_<false, true>();      // replay 16..31, apart from the SFPU
    addr_mod_t{.dest = {.incr = 2}}.set(ADDR_MOD_4);
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    for (uint32_t n = 0; n < total; ++n) {
        math::math_unpack_to_dest_tile_ready();
        for (uint32_t f = 0; f < 4; ++f) TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, f);
        begin_vectors();
        swap<4, 16, 0x0f0f0f0f>();
        swap<8, 4, 0x00ff00ff>();
        swap<16, 8, 0xffff>();
        // Now [s3 o0 o2 o1 s4 t2]. Exchange (o0,s3) with (s4,t2), leaving four 16x16 faces for the FPU.
#pragma GCC unroll 4
        for (uint32_t j = 0; j < 4; ++j) {
#pragma GCC unroll 8
            for (uint32_t k = 0; k < 8; ++k)
                TTI_SFPLOAD(k, load, ADDR_MOD_7, j*4+2*(k/4)+32*(k%2)+16*(k/2%2));
            TTI_SFPTRANSP(0, 0, 0, 0);
#pragma GCC unroll 8
            for (uint32_t k = 0; k < 8; ++k)
                TTI_SFPSTORE(k, store, ADDR_MOD_7, j*4+2*(k/4)+16*(k%4));
        }
        end_vectors();
        _llk_math_transpose_dest_<false, true>(0);
        mxfp4::hand_over();
    }
    _llk_math_transpose_dest_uninit_();
    math::_configure_default_zero_flag_state_();
}
#endif

#ifdef TRISC_PACK
inline void pack(uint32_t total) {
    using namespace ckernel;
    using namespace ckernel::packer;
    constexpr uint32_t words = static_cast<uint32_t>(DataFormat::Int32);
    _llk_pack_reconfig_data_format_<true>(words, words, 32);
    addr_mod_pack_t{.y_src = {.clr = 1}}.set(ADDR_MOD_0);
    set_dst_write_addr(0);
    // The transpose switches the ALU between 16 and 32 bits. Even the other half of DST must not be unpacked or packed then.
    mxfp4::begin(1, 1);
    for (uint32_t n = 0; n < total; ++n) {
        const uint32_t cb = cb_turned+n%2;
        cb_reserve_back(cb, 1);
        _llk_packer_wait_for_math_done_();
        const uint32_t to = mxfp4::base(cb)-1+4;
        // Row [s4 t2 t1 t0 o4 o3], column [o2 o1 o0 s3]. Two rows for every face, in order of o4 then s4.
        for (uint32_t t = 0; t < 8; ++t) {
            program_packer_destination(to+t*36);
#pragma GCC unroll 4
            for (uint32_t f = 0; f < 4; ++f) {
                TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Y, 32*(f%2)+4*t+2*(f/2));
                TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0,
                         p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::TWO_INTFS_ACTIVE, 0, 0, p_pacr::NO_CTXT_CTRL, 0, f==3);
            }
        }
        mxfp4::next(n, total+1, 1);
        cb_push_back(cb, 1);
    }
    mxfp4::end();
}
#endif

inline void turn(uint32_t count) {
    UNPACK((unpack(count)));
    MATH((transpose(count*groups)));
    PACK((pack(count*groups)));
}
}  // namespace experts::tiles
