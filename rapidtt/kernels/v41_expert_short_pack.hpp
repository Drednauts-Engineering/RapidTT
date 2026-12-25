#pragma once
// The packer goes on by 4096 B in DST for each tile of FP32. Here a tile of DST is two slots of 16x32, and the packer reads the first four rows of the first
// face of each. Neither the offset of the upper half nor the stride along Z changes. Setting it up for CB16 puts the usual stride back.
inline void short_pack_stride() {
#ifdef TRISC_PACK
    TTI_STALLWAIT(ckernel::p_stall::STALL_CFG, ckernel::p_stall::PACK);
    ckernel::cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(2048);
    TTI_NOP;
    TTI_NOP;
#endif
}

#if defined(EP_FAST) && (EP_FAST & 262144)
// EP_FAST & 262144: unpacks the weights of packets.
// 1. Eight tiles are packed by one MOP, with SCRATCH_SEC2 (+20 = +320 B) and the replay buffer as llk_pack_untilize.h uses them.
// 2. The unpacker takes two faces to DST (TB1920: 14 vectors = 1792 B, T1792-I: 13 vectors = 1664 B), and its configuration stays for all pages of a stripe.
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

inline void short_pack_init() {
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::packer;
    short_pack_stride();
    const uint32_t pacr = TT_OP_PACR(
        p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE,
        ADDR_MOD_1, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED,
        p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
    ckernel_template tmp(8, 1, pacr, TT_OP_INCADCZW(p_setadc::PAC, 0, 0, 1, 0));
    tmp.set_last_outer_loop_instr(TT_OP_NOP);
    tmp.set_end_op(TT_OP_REPLAY(replay_buf_offset, 2, 0, 0));
    tmp.program();
#else
    short_pack_stride();
#endif
}

inline void short_pack_8() {
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::packer;
    const uint32_t oid = get_output_id(17);
    auto& cb = get_local_cb_interface(oid);
    const uint32_t addr = cb.fifo_wr_ptr + cb.fifo_wr_tile_ptr - 1;
    cb.fifo_wr_tile_ptr += 8 * cb.fifo_page_size;
    set_dst_write_addr<false>(0);
    program_packer_destination(addr);
    ckernel_template::run();
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
#else
    pack_tile(0,17); pack_tile(1,17); pack_tile(2,17); pack_tile(3,17);
    pack_tile(4,17); pack_tile(5,17); pack_tile(6,17); pack_tile(7,17);
#endif
}

#if EXPERT_FILL_TB
// The page's TB1920 packet, which trits::page() has left in the rows 4..31 of DST, but for its indices. It goes to the second half of the
// page of CB20 that UNPACK has just read, where the writer finds it. PACK has no credits of CB20: it follows UNPACK, page for page.
inline void tb_pack(uint32_t k) {
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::packer;
    const auto& cb = get_local_cb_interface(20);
    set_dst_write_addr<false>(0);
    program_packer_destination(cb.fifo_wr_ptr + cb.fifo_page_size * k + cb.fifo_page_size / 2 - 1);
    TTI_SETADCXY(p_setadc::PAC, 0, 0, 4, 0, 0b0010);
#pragma GCC unroll 6
    for (uint32_t i = 0; i < 6; ++i)
        TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_0, p_pacr::ADDR_CNT_CTXT_0,
                 p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, ADDR_MOD_1, p_pacr::ADDR_CNT_CTXT_0,
             p_pacr::P_ZERO_OUTPUT_DISABLED, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
#elif !defined(ARCH_BLACKHOLE)
    pack_tile(k, 20);
#endif
}

inline void tb_follow([[maybe_unused]] uint32_t pages) {
#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
    auto& cb = get_local_cb_interface(20);
    cb.fifo_wr_ptr += pages * cb.fifo_page_size;
    if (cb.fifo_wr_ptr >= cb.fifo_limit) cb.fifo_wr_ptr -= cb.fifo_size;
#endif
}
#endif

inline void ti_unpack_init() {
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t id = get_operand_id(20);
    const uint32_t dst_fmt = unpack_dst_format[id];
    static constexpr uint32_t unpack_srca_to_dest =
        TT_OP_UNPACR(SrcA, 0b00010001, 0, 0, 0, 1, 0, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
    ckernel_template tmp(2, 1, unpack_srca_to_dest);
    tmp.program();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0x0);
    TT_SETDMAREG(0, LOWER_HALFWORD(canonical_unpA_z_stride(dst_fmt) << UNP0_ADDR_CTRL_ZW_REG_1_Zstride_SHAMT), 0, LO_16(p_gpr_unpack::TMP_LO));
    TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, UNP0_ADDR_CTRL_ZW_REG_1_Zstride_ADDR32);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
#endif
}

inline void ti_copy_page([[maybe_unused]] uint32_t k) {
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t id = get_operand_id(20);
    const uint32_t addr = get_local_cb_interface(id).fifo_rd_ptr - 1 + get_local_cb_interface(id).fifo_page_size * k;
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    volatile uint32_t tt_reg_ptr *cfg = get_cfg_pointer();
    wait_for_next_context(2);
    const uint32_t upk0_reg = (unp_cfg_context == 0) ? THCON_SEC0_REG3_Base_address_ADDR32 : THCON_SEC0_REG3_Base_cntx1_address_ADDR32;
    cfg[upk0_reg] = addr;
    semaphore_post(semaphore::UNPACK_SYNC);
    const uint32_t dst_byte_addr = 16 * (4 + mailbox_read(ThreadId::MathThreadId));
    if (unp_cfg_context == 0) cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
    else cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
    wait_for_dest_available();
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel_template::run();
    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
#elif defined(TRISC_MATH) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    const uint32_t id = get_operand_id(20);
    _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC_MODE, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn, false>(
        0, unpack_src_format[id], unpack_dst_format[id], TensorShape{16, 16, 1, 2});
#elif !defined(ARCH_BLACKHOLE)
    copy_tile(20, k, 0);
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
#endif
