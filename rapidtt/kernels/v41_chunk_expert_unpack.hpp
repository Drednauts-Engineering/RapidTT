#pragma once
// Unpacks the weights of host RAM (T1792-I) for the chunks.
// 1. DST is a ring of four sections, each for a chunk of up to four pages: while the packer empties one, the SFPU works in the
//    next one, and the unpacker fills the one after that. A page has two faces, and its eight tiles come out in the same 32 rows.
//    Three semaphores count the sections. No thread asks another one where to write, so none waits for a RISC-V.
// 2. All tiles of a chunk are packed by one MOP, with SCRATCH_SEC2 (+20 = +320 B) and the replay buffer as llk_pack_untilize.h uses them.
// 3. The configuration of the unpacker stays for all stripes of decode_chunk_stripes, and is put back at the end.
// Down: pack_untilize_dest_init<2>(16) uses the same SCRATCH_SEC2 and replay buffer. So chunk_pack_setup() runs again behind pack_untilize_uninit(16),
// before every group of such weights.
namespace u4short {
// Sections that are empty, that have pages, and that have tiles. All are 0 outside of a decode. No other function that this kernel calls uses these semaphores.
constexpr uint8_t EMPTY = ckernel::semaphore::PACK_DONE, FILLED = ckernel::semaphore::UNPACK_MATH_DONE, MADE = ckernel::semaphore::FPU_SFPU;
constexpr uint32_t SECTIONS = 4;
constexpr uint32_t first_row(uint32_t section) { return section/2*DEST_REGISTER_HALF_SIZE+section%2*128; }

// Before the first get_tile_address() of the kernel, for which the other threads wait.
inline void ring_setup() {
#ifdef TRISC_UNPACK
    using namespace ckernel;
    for (uint32_t s : {EMPTY, FILLED, MADE}) TT_SEMINIT(15, 0, semaphore::t6_sem(s));
    tensix_sync();
#endif
}

// The packer's thread has given all of DST back when it comes here.
inline void ring_begin() {
#ifdef TRISC_PACK
    for (uint32_t i = 0; i < SECTIONS; ++i) ckernel::t6_semaphore_post(EMPTY);
#endif
}

// And DST is as empty as before: the products add to what is there.
inline void ring_end() {
#ifdef TRISC_UNPACK
    for (uint32_t i = 0; i < SECTIONS; ++i) {
        ckernel::t6_semaphore_wait_on_zero<ckernel::p_stall::STALL_SYNC>(EMPTY);
        ckernel::t6_semaphore_get(EMPTY);
    }
#endif
    for (uint32_t half = 0; half < 2; ++half) { tile_regs_acquire(); tile_regs_commit(); tile_regs_wait(); tile_regs_release(); }
}

inline void short_pack_stride() {
#ifdef TRISC_PACK
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::PACK);
    ckernel::cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(256);         // four rows for a tile
    TTI_NOP;
    TTI_NOP;
#endif
}

inline void short_pack_setup() {
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::packer;
    TT_SETDMAREG(0, 20, 0, LO_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TT_SETDMAREG(0, 0, 0, HI_16(p_gpr_pack::OUTPUT_ADDR_OFFSET));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::OUTPUT_ADDR_OFFSET, 0, SCRATCH_SEC2_val_ADDR32);
    TTI_NOP;
    load_replay_buf(replay_buf_offset, 2, [] {
        TTI_CFGSHIFTMASK(1, 0b011, 31, 0, 0b11, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
        TTI_NOP;
    });
#endif
}

template <uint32_t pages>
inline void short_pack_init() {
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::packer;
    short_pack_stride();
    const uint32_t pacr = TT_OP_PACR(
        p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE,
        ADDR_MOD_1, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED,
        p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
    ckernel_template tmp(8*pages, 1, pacr, TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0));
    tmp.set_last_outer_loop_instr(TT_OP_NOP);
    tmp.set_end_op(TT_OP_REPLAY(replay_buf_offset, 2, 0, 0));
    tmp.program();
#else
    short_pack_stride();
#endif
}

template <uint32_t pages>
inline void short_pack([[maybe_unused]] uint32_t section) {
#ifdef TRISC_PACK
    using namespace ckernel;
    using namespace ckernel::packer;
    const uint32_t oid = get_output_id(17);
    auto& cb = get_local_cb_interface(oid);
    const uint32_t addr = cb.fifo_wr_ptr + cb.fifo_wr_tile_ptr - 1;
    cb.fifo_wr_tile_ptr += 8 * pages * cb.fifo_page_size;
    // The packer is done with the section before: see below.
    TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, section%2*32);
    TT_WRCFG(section/2 ? p_gpr_pack::DEST_OFFSET_HI : p_gpr_pack::DEST_OFFSET_LO, p_cfg::WRCFG_32b, DEST_TARGET_REG_CFG_PACK_SEC0_Offset_ADDR32);
    program_packer_destination(addr);
    TTI_SEMWAIT(p_stall::STALL_TDMA | p_stall::STALL_SYNC, semaphore::t6_sem(MADE), p_stall::STALL_ON_ZERO);
    t6_semaphore_get(MADE);
    ckernel_template::run();
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    t6_semaphore_post<p_stall::PACK>(EMPTY);
#endif
}

template <uint32_t pages>
inline void ti_unpack_init() {
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t id = get_operand_id(20);
    const uint32_t dst_fmt = unpack_dst_format[id];
    static constexpr uint32_t unpack_srca_to_dest =
        TT_OP_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    ckernel_template tmp(2*pages, 1, unpack_srca_to_dest);
    tmp.program();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);
    TT_SETDMAREG(0, LOWER_HALFWORD(canonical_unpA_z_stride(dst_fmt) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT),
                 0, LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
#endif
}

template <uint32_t pages>
inline void ti_copy_pages([[maybe_unused]] uint32_t section, [[maybe_unused]] uint32_t cb) {
#ifdef TRISC_UNPACK
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t id = get_operand_id(cb);
    const uint32_t addr = get_local_cb_interface(id).fifo_rd_ptr - 1;
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
    wait_for_next_context(2);
    const uint32_t upk0_reg =
        (unp_cfg_context == 0) ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32;
    cfg[upk0_reg] = addr;
    semaphore_post(semaphore::UNPACK_SYNC);
    const uint32_t dst_byte_addr = 16 * (4 + first_row(section));
    if (unp_cfg_context == 0) cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
    else cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
    TTI_SEMWAIT(p_stall::STALL_UNPACK | p_stall::STALL_SYNC, semaphore::t6_sem(EMPTY), p_stall::STALL_ON_ZERO);
    t6_semaphore_get(EMPTY);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel_template::run();
    t6_semaphore_post<p_stall::UNPACK0>(FILLED);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
#endif
}

inline void ti_unpack_done() {
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::unpacker;
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(4 * 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(4 * 16);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x4);
#endif
}

}  // namespace u4short
