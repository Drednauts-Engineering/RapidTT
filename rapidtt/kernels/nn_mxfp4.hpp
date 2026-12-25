#pragma once
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "nn_bfp.hpp"
#include "nn_throttle.hpp"
#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu.h"
#endif

// Products with the FP4 of the official releases as it is (mxfp4 in nn/weights.py).
//
// A tile W is a transposed BFP4 tile whose values are right except those with the bits 0 and 2 of the magnitude set: 5 is -.5, and 7 is 1.5.
// So W = 1.375 B - .375 A: A is the tile as it is, B is the BFP4 tile with 1 for 5 and 3 for 7. It is made in L1 from the words of A, eight
// values at a time, and is needed only until the products are done. (In one with a negative zero the unpacker would find minus infinity.)
//
// The FPU rounds a product to 10 bits of the largest of eight, and 5 and 7 are larger than what they stand for. So with the weights of Mistral 5
// Nano the sums are off by 1.1 to 1.3 times as much as with the same values in BFP8, 2 to 4e-4 of their size.
//
// At the end are two formats of weights for the experts, in the form of Bfp (nn_bfp.hpp). Mxfp4 takes the products with A and with B. Mxfp4Whole adds
// the two up before any product: W is exact in BFP8, and one product with it is as good as with any BFP8. That takes about 40 clocks more for a tile of
// weights, and 20 to 40 less for every tile that is multiplied with it: it is for more than two tiles of inputs. Both need FP32 in DST, and all of DST for
// themselves. prepare() destroys what is in DST, the SFPU registers 0, 1 and 7 and the replay buffer, and uses the Tensix semaphore PACK_DONE. The
// products need start() after it, and after any other operation.
namespace mxfp4 {
constexpr uint32_t tile_words = 36;                     // of a tile, as the unpacker and the packer count: 16 bytes
constexpr uint32_t page = 8, batch = 16;                // tiles: of a page, and of what is in one half of DST
constexpr uint32_t pitch = 12;                          // rows of DST for a tile: three free, one of exponents, eight of values. 16 words each

// Where a buffer begins that nobody else uses, so that its tiles are always there
inline uint32_t base(uint32_t b) { return get_local_cb_interface(b).fifo_limit-get_local_cb_interface(b).fifo_size; }

#ifdef TRISC_UNPACK
#define MXFP4_UNPACR(source, mode, valid) TTI_UNPACR(source, mode, 0, 0, 0, 1, valid, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1)
inline uint32_t apart, step;                            // from a tile A to its B, and from there to the next A

// Words of W to DST: into one half, then in turns, as soon as PACK is done with it.
template <void (*wait)(uint32_t cb, uint32_t n)>
inline void read_words(uint32_t w, uint32_t first, uint32_t tiles) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    constexpr uint32_t words = static_cast<uint32_t>(DataFormat::Int32), line = 9*16;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(words);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(words);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(line | line << 16);
    cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>(pitch*64);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(16*(4+3+DEST_REGISTER_HALF_SIZE*unp_cfg_context));
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(16*(4+3+DEST_REGISTER_HALF_SIZE*(unp_cfg_context ^ 1)));
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0);
    TTI_SETADCXX(p_setadc::UNP_A, line-1, 0);
    ckernel_template(page, 1, TT_OP_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1)).program();
    const uint32_t from = get_local_cb_interface(w).fifo_rd_ptr-1+first*tile_words;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    for (uint32_t t = 0; t < tiles; t += batch) {
        const uint32_t n = tiles-t < batch ? tiles-t : batch;
        wait(w, first+t+n);
        wait_for_next_context(2);
        cfg[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] = from+t*tile_words;
        semaphore_post(semaphore::UNPACK_SYNC);
        t6_semaphore_wait_on_zero<p_stall::STALL_SYNC | p_stall::STALL_UNPACK>(semaphore::PACK_DONE);
        t6_semaphore_get(semaphore::PACK_DONE);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
        for (uint32_t i = 0; i < n; i += page) ckernel_template::run();
        t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(semaphore::UNPACK_TO_DEST);
        t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
    }
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4*16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4*16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 4);
}

// In every step A goes to SrcA, and then B. The base addresses of a context step from A to B, and from B to the next A. rows: of X, which goes to SrcB,
// the next tile in every step. Without it (0) SrcB keeps what read<true>() brings: a face of 16 rows.
template <uint32_t rows>
inline void read_init(uint32_t x) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    wait_for_idle();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(rows != 0);            // transpose the faces of W
    TTI_SETADCXX(p_setadc::UNP_A, 1023, 0);
    if constexpr (rows == 8) TT_SETADCXX(p_setadc::UNP_B, 16*get_operand_face_r_dim(get_operand_id(x))-1, 0);     // the others of 8 rows do not count
    else TTI_SETADCXX(p_setadc::UNP_B, rows == 32 ? 1023 : 255, 0);
    get_cfg_pointer()[SCRATCH_SEC0_val_ADDR32] = apart;
    step = ~0u;
    load_replay_buf(0, 16, [] {
#define MXFP4_STEP(base) \
        MXFP4_UNPACR(SrcA, 0, 1); \
        if constexpr (rows == 32) { MXFP4_UNPACR(SrcB, 0, 1); } else if constexpr (rows) { MXFP4_UNPACR(SrcB, 0b00010001, 0); } else { TTI_NOP; } \
        TTI_CFGSHIFTMASK(1, 3, 31, 0, 0, base); \
        if constexpr (rows == 32) { TTI_INCADCZW(p_setadc::UNP_B, 0, 0, 1, 0); } else if constexpr (rows) { MXFP4_UNPACR(SrcB, 0b00000100, 1); } \
        else { TTI_NOP; } \
        TTI_SETADCZW(p_setadc::UNP_B, 0, 0, 0, 0, 0b0100); \
        MXFP4_UNPACR(SrcA, 0, 1); \
        TTI_CFGSHIFTMASK(1, 3, 31, 0, 1, base); \
        TTI_NOP
        MXFP4_STEP(THCON_SEC0_REG3_Base_address_ADDR32);
        MXFP4_STEP(THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
#undef MXFP4_STEP
    });
    ckernel_unpack_template(false, false, TT_OP_REPLAY(0, 8, 0, 0), 0, 0, 0, TT_OP_REPLAY(8, 8, 0, 0), 0, 0).program();
}

// a, b: addresses for SrcA and SrcB, in words of 16 bytes and one less, as the unpackers want them. next: from B to the next A
template <bool once = false>
inline void read(uint32_t a, uint32_t b, uint32_t next, uint32_t steps) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    if (next != step) {
        wait_for_idle();
        cfg[SCRATCH_SEC1_val_ADDR32] = step = next;
    }
    wait_for_next_context(2);
    _llk_unpack_configure_addresses_(a, b, cfg);
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1010);
    if constexpr (once) MXFP4_UNPACR(SrcB, 0, 1);
    const uint32_t mask = unp_cfg_context ? 0xffff : 0;
    TT_MOP_CFG(mask);
    for (uint32_t left = steps; left;) {
        const uint32_t n = left < 32 ? left : 32;
        TT_MOP(0, n-1, mask);
        left -= n;
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}

// A and B of many tiles to SrcA. SrcB gets the factors for them, 8 rows of each: they are written to `room`, a free face in L1.
inline void read_both(uint32_t w, uint32_t first, uint32_t room, uint32_t tiles) {
    volatile uint32_t* const to = reinterpret_cast<volatile uint32_t*>(room << cb_addr_shift);
    for (uint32_t i = 0; i < 128; ++i) to[i] = i < 64 ? 0xbec0bec0 : 0x3fb03fb0;                        // -.375 and 1.375 in BF16
    invalidate_l1_cache();
    while (to[127] != 0x3fb03fb0) {}                    // they have to be there before the unpacker looks
    read_init<0>(0);
    read<true>(get_local_cb_interface(w).fifo_rd_ptr-1+first*tile_words, room-1, tile_words-apart, tiles);
}
#undef MXFP4_UNPACR
#endif

#ifdef TRISC_MATH
// Where each pass begins, and where a kernel goes on that has DST in one piece
inline void first_half() {
    if (ckernel::dest_offset_id) ckernel::math::dest_section_flip();
}
// Gives a half of DST to the packer when that is done with the one before. A kernel that has DST in one piece allows no more than one to wait.
inline void hand_over() {
    using namespace ckernel;
    t6_semaphore_wait_on_max<p_stall::STALL_SYNC>(semaphore::MATH_PACK);
    _llk_math_dest_section_done_<DstSync::SyncHalf, true>();
}

// 32 words in place: takes bit 2 from the values that have bit 0, too
template <int at, int then>
sfpi_inline void correct_vector() {
    constexpr int right = 5;                            // SFPSHFT: by the immediate, from another register
    TTI_SFPLOAD(0, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, at);
    TTI_SFPSHFT(2, 0, 1, right);
    TTI_SFPAND(0, 0, 1, 0);
    TTI_SFPAND(0, 7, 1, 0);
    TTI_SFPXOR(0, 0, 1, 0);
    TTI_SFPSTORE(1, sfpi::SFPSTORE_MOD0_FMT_INT32, then, at);
}

inline void correct_words(uint32_t tiles) {
    using namespace ckernel;
    first_half();
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    _llk_math_eltwise_sfpu_start_(0);                   // the products have left the address of their last tile
    addr_mod_t{.dest = {.incr = pitch}}.set(ADDR_MOD_5);
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_UPPER, 0x4444);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_LOWER, 0x4444);
    load_replay_buf(0, 24, [] {
        correct_vector<4, ADDR_MOD_7>();
        correct_vector<6, ADDR_MOD_7>();
        correct_vector<8, ADDR_MOD_7>();
        correct_vector<10, ADDR_MOD_5>();
    });
    ckernel_template(page, 1, TT_OP_REPLAY(0, 24, 0, 0)).program();
    for (uint32_t t = 0; t < tiles; t += batch) {
        const uint32_t n = tiles-t < batch ? tiles-t : batch;
        math::math_unpack_to_dest_tile_ready();
        // The rows count as written: see _llk_math_eltwise_unary_datacopy_
        for (uint32_t i = 0; i < n*pitch/16; ++i) TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_7, i);
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
        for (uint32_t i = 0; i < n; i += page) ckernel_template::run();
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        hand_over();
    }
    first_half();
}

// DST[t] = 1.375 B - .375 A for all tiles, four in a half of DST
inline void add_both(uint32_t tiles) {
    using namespace ckernel;
    constexpr auto NONE = p_elwise::SRCB_NO_BCAST;
    addr_mod_t{.srca = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_0);
    addr_mod_t{.srca = {.clr = 1}, .srcb = {.incr = 8}, .dest = {.cr = 1}}.set(ADDR_MOD_2);
    addr_mod_t{.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 8, .c_to_cr = 1}}.set(ADDR_MOD_3);
    ckernel_template both(2, 8, TT_OP_ELWMUL(p_setrwc::CLR_NONE, 0, NONE, ADDR_MOD_0, 0));
    both.set_last_inner_loop_instr(TT_OP_ELWMUL(p_setrwc::CLR_A, 0, NONE, ADDR_MOD_2, 0));
    both.set_last_outer_loop_instr(TT_OP_ELWMUL(p_setrwc::CLR_A, 0, NONE, ADDR_MOD_3, 0));
    both.program();
    math::_configure_default_zero_flag_state_();
    for (uint32_t t = 0; t < tiles; t += 4) {
        math::reset_counters(p_setrwc::SET_ABD_F);
        t6_semaphore_wait_on_zero<p_stall::STALL_SYNC | p_stall::STALL_MATH>(semaphore::PACK_DONE);
        t6_semaphore_get(semaphore::PACK_DONE);
        for (uint32_t i = t; i < tiles && i < t+4; ++i) ckernel_template::run();
        hand_over();
    }
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    first_half();
}

// W has three significant bits, so the phases 0 and 2 are all: the upper and the lower bits of X (kernels/hifi2.hpp).
//
// The products of the two halves of the inputs, 0 to 15 and 16 to 31 of a tile, are added up apart from each other, those with A and those with B, too: four
// sums for an output. With 8 rows they are in one tile of DST: A in the upper faces, B in the lower ones, the first half in the rows 0 to 7 of a face, the
// second one in 8 to 15. The FPU waits when it adds to 8 rows that it has written less than six instructions before, and with one sum for both halves it
// would. With 32 rows it would not. But it rounds after every sum, and a row has to get the same bits beside 31 others as alone: so they are added up in
// the same order there, in four tiles, DST[c], [2+c], [4+c] and [6+c].
template <uint32_t rows>
inline void multiply_init() {
    using namespace ckernel;
    if constexpr (rows == 32) {
        _llk_math_matmul_init_<MathFidelity::HiFi2, 0, true>(32, 32, 32, 32, false, 1, 2, 1);
        // Behind the first half of the inputs two tiles further, and behind the second one back again, for the other phase. ADDR_MOD_6 goes on to B.
        addr_mod_t{.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.incr = 128, .cr = 1}}.set(ADDR_MOD_4);
        addr_mod_t{.srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.incr = -128, .cr = 1}, .fidelity = {.incr = 2}}.set(ADDR_MOD_5);
    } else {
        addr_mod_t{.srca = {.incr = 32}, .dest = {.incr = 16}}.set(ADDR_MOD_0);
        addr_mod_t{.srca = {.incr = 48}, .srcb = {.incr = 16}, .dest = {.incr = -8}}.set(ADDR_MOD_1);
        addr_mod_t{.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 2}}.set(ADDR_MOD_5);
        addr_mod_t{.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.incr = 32, .cr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);
        addr_mod_t{.srca = {.clr = 1}, .srcb = {.clr = 1}, .dest = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);
        load_replay_buf(math::replay_buf_offset, 3, [] {
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
            TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        });
        ckernel_template both(2, 2, TT_OP_REPLAY(math::replay_buf_offset, 3, 0, 0), TT_OP_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0));
        both.set_last_inner_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0));
        both.set_last_outer_loop_instr(TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0));
        both.program();
        math::reset_counters(p_setrwc::SET_ABD_F);
        math::_configure_default_zero_flag_state_();
    }
}

template <uint32_t rows>
inline void multiply(uint32_t c, uint32_t steps) {
    using namespace ckernel;
    if constexpr (rows == 32) matmul_row_mop_set_next_tile_addrmod(2, 3);                   // ADDR_MOD_6: two tiles further
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(c);
    for (uint32_t k = 0; k < steps; ++k) ckernel_template::run();
    if constexpr (rows == 32) addr_mod_t{.dest = {.incr = 2}}.set(ADDR_MOD_6);              // as others expect it
    obey_throttle(steps*(rows == 8 ? 16 : 64));
}

sfpi_inline sfpi::vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }

// DST[c] = 1.375 times the products with B - .375 times those with A. Two vectors at a time: what the SFPU has added up is there one cycle later.
template <uint32_t rows, uint32_t used>
sfpi_inline void join(uint32_t c) {
    using sfpi::vFloat;
    constexpr uint32_t half = rows == 32 ? 64 : 4, b = rows == 32 ? 128 : 16;       // vectors to the sums of the second half of the inputs, and to those with B
    _llk_math_eltwise_sfpu_start_(c);
    const vFloat of_b = 1.375f;
#pragma GCC unroll 16
    for (uint32_t i = 0; i < (rows == 32 ? 32 : 12); i += 2) {
        if (rows != 32 && i % 8 >= 2*((used+3)/4)) continue;
        vFloat x = load(i), y = load(i+1), z = load(i+half), w = load(i+half+1);
        x += z;
        y += w;
        z = load(i+b), w = load(i+b+1);
        vFloat u = load(i+b+half), v = load(i+b+half+1);
        z += u;
        w += v;
        x = x*-.375f;
        y = y*-.375f;
        z = z*of_b+x;
        w = w*of_b+y;
        sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = z;
        sfpi::dst_reg[i+1].mode<sfpi::DataLayout::F32>() = w;
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

#ifdef TRISC_PACK
// All of these passes have DST in halves, of `each` tiles, also in a kernel that has it in one piece. PACK_DONE counts the halves that are free.
inline void first_half() {
    if (!ckernel::dest_offset_id) return;
    ckernel::packer::flip_packer_dest_offset_id();
    ckernel::packer::select_packer_dest_registers<DstSync::SyncHalf>();
}
inline void begin(uint32_t tiles, uint32_t each) {
    using namespace ckernel;
    first_half();
    // Whatever was in DST before is packed.
    t6_semaphore_init<p_stall::PACK | p_stall::MATH>(semaphore::PACK_DONE, 0, 2);
    t6_semaphore_post(semaphore::PACK_DONE);
    if (tiles > each) t6_semaphore_post(semaphore::PACK_DONE);
}
inline void next(uint32_t t, uint32_t tiles, uint32_t each) {
    using namespace ckernel;
    _llk_pack_dest_section_done_<DstSync::SyncHalf, true>();
    if (t+2*each < tiles) t6_semaphore_post<p_stall::MATH>(semaphore::PACK_DONE);
}
inline void end() {
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 0, 0, 0b1011);
    first_half();
}

inline void write_words(uint32_t to, uint32_t tiles) {
    using namespace ckernel;
    using namespace ckernel::packer;
    constexpr uint32_t words = static_cast<uint32_t>(DataFormat::Int32);
    _llk_pack_reconfig_data_format_<true>(words, words, tile_words);
    addr_mod_pack_t{.y_src = {.incr = 4}}.set(ADDR_MOD_0);
    addr_mod_pack_t{.y_src = {.incr = 1}}.set(ADDR_MOD_1);
    addr_mod_pack_t{.y_src = {.incr = 7}}.set(ADDR_MOD_2);
    addr_mod_pack_t{.y_src = {.clr = 1}}.set(ADDR_MOD_3);
    // Row 3 of the 12, then four, and four
#define MXFP4_PACR(mod, lines, last) \
    TT_OP_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, mod, p_pacr::ADDR_CNT_CTXT_0, \
               p_pacr::P_ZERO_OUTPUT_DISABLED, lines, 0, 0, p_pacr::NO_CTXT_CTRL, 0, last)
    ckernel_template tile(page, 2, MXFP4_PACR(ADDR_MOD_0, p_pacr::ALL_INTF_ACTIVE, 0));
    tile.set_start_op(MXFP4_PACR(ADDR_MOD_1, p_pacr::SINGLE_INTF_ACTIVE, 0));
    tile.set_last_inner_loop_instr(MXFP4_PACR(ADDR_MOD_2, p_pacr::ALL_INTF_ACTIVE, 0));
    tile.set_last_outer_loop_instr(MXFP4_PACR(ADDR_MOD_3, p_pacr::ALL_INTF_ACTIVE, 1));
    tile.program();
#undef MXFP4_PACR
    set_dst_write_addr(0);
    begin(tiles, batch);
    for (uint32_t t = 0; t < tiles; t += batch) {
        const uint32_t n = tiles-t < batch ? tiles-t : batch;
        _llk_packer_wait_for_math_done_();
        for (uint32_t i = 0; i < n; i += page) {
            TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Y, i*pitch+3);
            program_packer_destination(to-1+(t+i)*tile_words);
            ckernel_template::run();
        }
        next(t, tiles, batch);
    }
    end();
}

inline void write_tiles(uint32_t w, uint32_t tiles) {
    begin(tiles, 4);
    for (uint32_t t = 0; t < tiles; t += 4) {
        _llk_packer_wait_for_math_done_();
        for (uint32_t i = t; i < tiles && i < t+4; ++i) llk_pack<DST_ACCUM_MODE, true>(i-t, w, i);
        next(t, tiles, 4);
    }
    end();
}
#endif
}  // namespace mxfp4

// rows: 8 or 32, as many as DST has for a tile of the inputs or outputs, and used: those that count. A tile in L1 can have fewer. b: a buffer for the tiles B in BFP4, as many as prepare() makes at a time. out: a buffer in the format of
// the products. wait(cb, n): waits until the first n tiles are there.
template <uint32_t rows, uint32_t used, uint32_t b, uint32_t out, void (*wait)(uint32_t cb, uint32_t n)>
struct Mxfp4 {
    static_assert(rows == 8 || rows == 32);
    static constexpr uint32_t per = rows == 32 ? 4 : 1;
    static constexpr bool upper = false;

    // Makes the tiles B for the products with the tiles [first, first+tiles) of a unit, whole pages of 8. PACK must not add to what is in L1.
    static ALWI void prepare(uint32_t cb, uint32_t first, uint32_t tiles) {
        static_assert(DST_ACCUM_MODE && DST_SYNC_MODE == DstSync::SyncFull);
        cb_reserve_back(b, tiles);
        UNPACK((mxfp4::read_words<wait>(cb, first, tiles)));
        MATH((mxfp4::correct_words(tiles)));
        PACK((mxfp4::write_words(mxfp4::base(b), tiles)));
        cb_push_back(b, tiles);
        reconfig_data_format_srca(cb);
        UNPACK((llk_unpack_reconfig_tile_shape_srca(cb)));
        pack_reconfig_data_format(out);
        pack_init(out);
        cb_wait_front(b, tiles);
        cb_pop_front(b, tiles);                         // the next ones are written after the last product with these: their words come after it
        UNPACK((mxfp4::apart = mxfp4::base(b)-get_local_cb_interface(cb).fifo_rd_ptr-first*mxfp4::tile_words));
    }

    static ALWI void start(uint32_t in, uint32_t cb, uint32_t outs) {
        UNPACK((mxfp4::read_init<rows>(in)));
        MATH((mxfp4::multiply_init<rows>()));
    }

    static ALWI void times(uint32_t in, uint32_t first, uint32_t cb, uint32_t tile, uint32_t outs, uint32_t steps, uint32_t stride, uint32_t to = 0) {
        for (uint32_t c = 0; c < outs; ++c) {
            UNPACK(({
                const auto& x = get_local_cb_interface(in);
                mxfp4::read(get_local_cb_interface(cb).fifo_rd_ptr-1+(tile+c)*mxfp4::tile_words, x.fifo_rd_ptr-1+first*x.fifo_page_size,
                            stride*mxfp4::tile_words-mxfp4::apart, steps);
            }));
            MATH((mxfp4::multiply<rows>(to+c, steps)));
        }
    }

    static ALWI void finish(uint32_t outs) {
        for (uint32_t c = 0; c < outs; ++c) MATH((mxfp4::join<rows, used>(c)));
    }
};

// w: a buffer in BFP8 for the tiles W, as many as prepare() makes at a time. After it nobody needs those in cb. The products leave out the lower part of
// the inputs, as WeightsTimesUpper does in nn_bfp.hpp.
template <uint32_t w, uint32_t out, void (*wait)(uint32_t cb, uint32_t n)>
struct Mxfp4Whole {
    static constexpr uint32_t per = 1;
    static constexpr bool upper = true;
    static constexpr uint32_t used(uint32_t cb) { return w; }

    static ALWI void prepare(uint32_t cb, uint32_t first, uint32_t tiles) {
        static_assert(DST_ACCUM_MODE);
        // B takes 576 bytes a tile, and W 1,088. At the end of the memory for W, B stays ahead of the W that take its place.
        const uint32_t behind = tiles*32;               // words of 16 bytes
        cb_reserve_back(w, tiles);
        UNPACK((mxfp4::read_words<wait>(cb, first, tiles)));
        MATH((mxfp4::correct_words(tiles)));
        PACK((mxfp4::write_words(mxfp4::base(w)+behind, tiles)));
        cb_push_back(w, tiles);
        reconfig_data_format_srca(cb);
        UNPACK((llk_unpack_reconfig_tile_shape_srca(cb)));
        pack_reconfig_data_format(w);
        pack_init(w);
        cb_wait_front(w, tiles);
        cb_pop_front(w, tiles);
        cb_reserve_back(w, tiles);
        UNPACK((mxfp4::apart = mxfp4::base(w)+behind-get_local_cb_interface(cb).fifo_rd_ptr-first*mxfp4::tile_words));
        UNPACK((mxfp4::read_both(cb, first, mxfp4::base(w), tiles)));
        MATH((mxfp4::add_both(tiles)));
        PACK((mxfp4::write_tiles(w, tiles)));
        cb_push_back(w, tiles);
        reconfig_data_format_srca(w);
        pack_reconfig_data_format(out);
        pack_init(out);
        cb_wait_front(w, tiles);
        cb_pop_front(w, tiles);                         // see Mxfp4
    }

    static ALWI void start(uint32_t in, uint32_t cb, uint32_t outs) { WeightsTimesUpper<false, 1>::start(in, w, outs); }
    static ALWI void times(uint32_t in, uint32_t first, uint32_t cb, uint32_t tile, uint32_t outs, uint32_t steps, uint32_t stride) {
        WeightsTimesUpper<false, 1>::times(in, first, w, tile, outs, steps, stride);
    }
    static ALWI void finish(uint32_t outs) {}
};
