#pragma once
// Of the unit's rows of down those that have a nonzero h, for each row of the step its own in increasing order, times that h.
//
// The FPU has the products: SrcA gets a row as it stands in L1, BFP4 whose exponent is always the same, and SrcB the h of all rows that one row of the step needs, one below the
// other. A product goes to 128 outputs at once, and takes the phases 0 and 2: the upper and the lower bits of h, 11 in all (nn_mxfp4.hpp). A magnitude 5 is worth -.5 and 7 is 1.5.
// With B, the same row but -6 for 5 and -4 for 7, W = (A+B)/2 for all of them, and nothing is rounded in the two products. B is made once for all rows of the step, in the L1 that `up`
// and the exponents had. Each output has an exponent for 16 inner values: the SFPU multiplies with these what the FPU has added up, and adds the groups. One grid-rounded row per unit
// goes to the packer, which adds it to the sums of this core in L1. The order of all sums depends on this row alone, and never on who is beside it.
//
// The order of the outputs in the rows and in the exponents is that of moe.rows_apart(): 16 consecutive ones are a line of DST, and the four bytes of a word of exponents belong to the
// same lane of four consecutive vectors.
namespace experts::down {
inline nn::Span clocks;
constexpr uint32_t groups = 2*columns, half_row = 384, halves = row_bytes/half_row;     // SrcA has room for 768 values, 384 bytes: a row of Nano, half a row of Flash
// In lines of DST, 16 numbers each: the exponents of all groups stand behind everything else. Before them are the rows of B while it is made, and then what comes of one row of the step,
// and the sums of some groups.
constexpr uint32_t raw_lines = row_bytes/64, batch = 408/raw_lines, powers = batch*raw_lines, behind = 6144/row_bytes;      // of a row in words. behind: the exponents, in rows
constexpr uint32_t tall_sum = 2*width, total = 0, sums = tall_sum, areas = (powers-sums)/tall_sum;
static_assert(powers == 408 && tall_sum%16 == 0 && areas >= 3);
constexpr uint32_t exponent = 126;                      // of the rows: a magnitude m is m/8 then. With W = (A+B)/2 and 2^(e-129) for the exponent e 2^(e-127) is left
// From the beginning of the unit in L1: 64 lines for SrcB, twice, then B, and the rows as they are. One h for eight lines: broadcasts begin there
// B has only the rows in use, one behind the other.
constexpr uint32_t factors = 4096, made = 8*upper-32*columns*row_bytes, unit_words = unit_bytes/16;
constexpr uint32_t cb_made = 7;                         // Kind<1> has it for the B of `up`. Nobody needs those now, and it says when ours are there
static_assert(2*factors+NN_SIMULATED*576 <= made && made+32*columns*row_bytes == 8*upper);

// Where the oldest unit stands in this ring, as the unpacker and the packer count
inline uint32_t turn = 0;
inline uint32_t front() { return mxfp4::base(cb_routed)+turn%(NN_RING/deep)*unit_words; }

// A bit for each inner value whose h is not 0: of each row of the step, and of all together. Each mover has found half of them (nn_experts_io.cpp: read_rows)
constexpr uint32_t bit_words = columns;
struct Need {
    uint32_t of[most][bit_words], all[bit_words] = {}, count = 0;

    Need(const Unit& unit, uint32_t weights) {
        const auto from = reinterpret_cast<const volatile uint32_t*>(weights+bits_at);
        for (uint32_t r = 0; r < most; ++r) if (most == 1 || unit.share[r])
#pragma GCC unroll 4
            for (uint32_t w = 0; w < bit_words; ++w) all[w] |= of[r][w] = from[r*bit_words+w] | from[bits_bytes/4+r*bit_words+w];
        for (uint32_t w = 0; w < bit_words; ++w) count += __builtin_popcount(all[w]);
    }
    // Only of rows that take this expert
    bool any(uint32_t r) const {
        uint32_t bits = 0;
#pragma GCC unroll 4
        for (uint32_t w = 0; w < bit_words; ++w) bits |= of[r][w];
        return bits;
    }
};
// The bits, one after the other
struct Next {
    const uint32_t* const bits;
    uint32_t w = 0, left;
    Next(const uint32_t* bits) : bits(bits), left(bits[0]) {}
    uint32_t operator()() {
        while (!left) left = bits[++w];
        const uint32_t j = __builtin_ctz(left);
        left &= left-1;
        return 32*w+j;
    }
};

#ifdef TRISC_UNPACK
#define DOWN_UNPACR(source, mode, valid) TTI_UNPACR(source, mode, 0, 0, 0, 1, valid, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1)
// The exponents and the rows that somebody needs to DST, as words
inline void bring(const Need& need) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    constexpr uint32_t words = static_cast<uint32_t>(DataFormat::Int32), line = row_bytes/4;
    wait_for_idle();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(words);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(words);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(line | line << 16);
    cfg_reg_rmw_tensix<UNP0_ADDR_CTRL_ZW_REG_1_Zstride_RMW>(row_bytes);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(1);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(16*4);
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(16*4);
    TTI_SETC16(SRCA_SET_Base_ADDR32, 0);
    static_assert(8*upper-55296 == behind*row_bytes);                                       // in L1 the rows stand right behind the exponents
    const uint32_t from = front()+55296/16-1;
    Next next(need.all);
    for (uint32_t done = 0; !done || done < need.count;) {
        (void)mailbox_read(ThreadId::MathThreadId);     // DST is free
        wait_for_dest_available();
        wait_for_next_context(2);
        get_cfg_pointer()[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] = from;
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        TTI_SETADCZW(p_setadc::UNP_A, 0, 0, 0, 0, 0b1111);
        if (!done) {
            TTI_SETADCXX(p_setadc::UNP_A, row_bytes/2-1, 0);
#pragma GCC unroll 8
            for (uint32_t g = 0; g < groups; ++g) {
                TTI_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_Z, 2*g);
                TTI_SETADC(p_setadc::UNP_A, p_setadc::CH_1, p_setadc::SET_Z, batch+2*g);
                DOWN_UNPACR(SrcA, 0, 0);
            }
        }
        TTI_SETADCXX(p_setadc::UNP_A, row_bytes/4-1, 0);
        TTI_SETADC(p_setadc::UNP_A, p_setadc::CH_1, p_setadc::SET_Z, 0);
        const uint32_t n = need.count-done < batch ? need.count-done : batch;
        for (uint32_t i = 0; i < n; ++i) {
            TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_Z, behind+next());
            DOWN_UNPACR(SrcA, 0b00010000, 0);
        }
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
        t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
        done += n;
        if (!need.count) break;
    }
}

// From here on SrcA gets rows
inline void setup() {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    wait_for_idle();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    cfg_reg_rmw_tensix<THCON_SEC0_REG0_TileDescriptor_ADDR32, 0, 0x0f>(static_cast<uint32_t>(DataFormat::Bfp4_b));
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Out_data_format_RMW>(unpack_dst_format[get_operand_id(cb_routed)]);
    constexpr uint32_t line = NN_SIMULATED ? 256 : 2*half_row;                             // values
    cfg_reg_rmw_tensix<THCON_SEC0_REG5_Tile_x_dim_cntx0_ADDR32, 0, 0xffffffff>(line | line << 16);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx0_RMW>(0);
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Unpack_if_sel_cntx1_RMW>(0);
#if !NN_SIMULATED
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(1);
    cfg_reg_rmw_tensix<UNP0_FORCED_SHARED_EXP_shared_exp_RMW>(exponent);
#endif
    TTI_SETC16(SRCA_SET_Base_ADDR32, 4);
}

// 768 values to SrcA: line `at` of B and of the rows as they are, which stand behind it
inline void line(uint32_t at) {
#if NN_SIMULATED
    // The simulator knows no forced exponent. It gets an ordinary tile with the same values.
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t room = front()+2*factors/16;
    const auto from = reinterpret_cast<const volatile uint32_t*>((front()+(made+at*half_row)/16) << cb_addr_shift);
    const auto to = reinterpret_cast<volatile uint32_t*>(room << cb_addr_shift);
    tensix_sync();
    for (uint32_t i = 0; i < 16; ++i) to[i] = 0x01010101*exponent;
    for (uint32_t i = 0; i < half_row/4; ++i) to[16+i] = from[i];
    get_cfg_pointer()[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] = room-1;
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#else
    TT_SETADC(p_setadc::UNP_A, p_setadc::CH_0, p_setadc::SET_Z, at);
#endif
    DOWN_UNPACR(SrcA, 0, 1);
}

// The packer has written B
inline void await_b() {
    llk_wait_tiles(cb_made, up_tiles);
    llk_pop_tiles(cb_made, up_tiles);
}

// What the products of row r of the step need. first: B is not known to be there yet
inline void feed(const Need& need, uint32_t r, uint32_t h, bool& first) {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    uint32_t left = 0, last = 0, word = 0, before = 0;  // before: rows of B for the inner values of the words before this one
    for (uint32_t w = 0; w < bit_words; ++w) left += __builtin_popcount(need.of[r][w]);
    Next next(need.of[r]);
    while (left) {
        const uint32_t n = left < 8 ? left : 8;
        uint8_t slot[8], b[8];
        wait_for_next_context(2);                       // the other one can still read its own factors
        const uint32_t room = front()+unp_cfg_context*(factors/16);
        const auto to = reinterpret_cast<volatile uint32_t*>(room << cb_addr_shift);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t s = next();
            for (; word < s/32; ++word) before += __builtin_popcount(need.all[word]);
            slot[i] = s;
            b[i] = before+__builtin_popcount(need.all[word] & ((1u << s%32)-1));
            to[128*i] = last = values(h, r, s/16)[s%16]+0x1000;    // SrcB cuts off the last 13 bits
        }
        invalidate_l1_cache();
        while (to[128*(n-1)] != last) {}                // they have to be there before the unpacker looks
        volatile uint32_t tt_reg_ptr* cfg = get_cfg_pointer();
        _llk_unpack_configure_addresses_(front()+made/16-1, room-1, cfg);
        semaphore_post(semaphore::UNPACK_SYNC);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        TTI_SETADCZW(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1111);
        TTI_SETADCXY(p_setadc::UNP_AB, 0, 0, 0, 0, 0b1010);
        TTI_SETADCXX(p_setadc::UNP_A, 2*half_row-1, 0);
        TT_SETADCXX(p_setadc::UNP_B, 128*(n-1)+15, 0);
        DOWN_UNPACR(SrcB, 0, 1);
        for (uint32_t i = 0; i < n; ++i)
#pragma GCC unroll 2
            for (uint32_t k = 0; k < halves; ++k) {
                line(128+halves*slot[i]+k);
                if (first) await_b();
                first = false;
                line(halves*b[i]+k);
            }
        t6_semaphore_get(semaphore::UNPACK_SYNC);
        switch_config_context(unp_cfg_context);
        left -= n;
    }
}
#undef DOWN_UNPACR

inline void finish() {
    using namespace ckernel;
    using namespace ckernel::unpacker;
    wait_for_idle();
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
#if !NN_SIMULATED
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Force_shared_exp_RMW>(0);
#endif
}
#endif

#ifdef TRISC_MATH
using sfpi::vInt;
using sfpi::vUInt;

// Lines of DST count as 0 for the FPU, or as written
template <bool zero>
inline void mark_lines(uint32_t from, uint32_t to) {
    for (uint32_t f = from/16; f < (to+15)/16; ++f) TT_ZEROACC(p_zeroacc::CLR_16, 1, !zero, ADDR_MOD_7, f);
}

// Rows of A in DST become B: 5 (0101) is 1110 there, and 7 is 1100. For the other sign, too.
inline void correct(uint32_t count) {
    using namespace ckernel;
    constexpr uint32_t shift = 5, raw = sfpi::SFPLOAD_MOD0_FMT_INT32;                       // SFPSHFT: by the immediate, from another register
    addr_mod_t{.dest = {.incr = 2}}.set(ADDR_MOD_5);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_UPPER, 0x1111);
    TTI_SFPLOADI(7, sfpi::SFPLOADI_MOD0_LOWER, 0x1111);
    load_replay_buf(0, 10, [] {
        TTI_SFPLOAD(0, raw, ADDR_MOD_7, 0);
        TTI_SFPSHFT(0xffe, 0, 1, shift);
        TTI_SFPAND(0, 0, 1, 0);
        TTI_SFPAND(0, 7, 1, 0);                         // 1 for 5 and 7
        TTI_SFPXOR(0, 1, 0, 0);
        TTI_SFPSHFT(1, 1, 2, shift);
        TTI_SFPXOR(0, 2, 0, 0);
        TTI_SFPSHFT(3, 1, 2, shift);
        TTI_SFPXOR(0, 2, 0, 0);
        TTI_SFPSTORE(0, raw, ADDR_MOD_5, 0);
    });
    for (uint32_t done = 0; !done || done < count;) {
        const uint32_t n = count-done < batch ? count-done : batch;
        if (done) _llk_math_wait_for_dest_available_<DST_SYNC_MODE>();                      // the packer has the last ones
        math::math_unpack_to_dest_math_ready();
        mailbox_write(ThreadId::UnpackThreadId, 1);
        math::math_unpack_to_dest_tile_ready();
        mark_lines<false>(0, done ? n*raw_lines : 512);
        begin_vectors();
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
        for (uint32_t i = 0; i < (n*raw_lines+3)/4*2; ++i) TTI_REPLAY(0, 10, 0, 0);         // a vector has four lines, but only half of their columns
        end_vectors();
        done += n;
        _llk_math_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE>();
        if (!count) break;
    }
    _llk_math_wait_for_dest_available_<DST_SYNC_MODE>();
    mark_lines<true>(sums, sums+areas*tall_sum);
}

constexpr uint32_t one_group = 15;
inline void setup() {
    using namespace ckernel;
    addr_mod_t{.srca = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_0);
    addr_mod_t{.srca = {.clr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 2}}.set(ADDR_MOD_1);
    addr_mod_t{.srca = {.clr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_2);                          // A is done, now B
    addr_mod_t{.srca = {.clr = 1}, .dest = {.incr = 8, .c_to_cr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_3);          // now the other half of the row
    addr_mod_t{.srca = {.clr = 1}, .srcb = {.incr = 8}, .dest = {.clr = 1}, .fidelity = {.clr = 1}}.set(ADDR_MOD_4);    // now the next row, with the next h
    // The FPU waits when it adds to eight lines that it has written less than six instructions before. Here they are six apart.
    load_replay_buf(0, 11, [] {
#pragma GCC unroll 5
        for (uint32_t i = 0; i < 5; ++i) TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_0, 0);
        TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_1, 0);
#pragma GCC unroll 5
        for (uint32_t i = 0; i < 5; ++i) TTI_ELWMUL(p_setrwc::CLR_NONE, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_0, 0);
    });
    // Four vectors of the sums of a group, x 2^e: the four bytes of register 4 are their exponents. The next group has its ones a sum further.
    addr_mod_t{.dest = {.incr = tall_sum}}.set(ADDR_MOD_5);
    load_replay_buf(11, one_group, [] {
        constexpr uint32_t shift = 5, zero = p_sfpu::LCONST_0;
#pragma GCC unroll 3
        for (uint32_t v = 3; v; --v) {
            TTI_SFPLOAD(6, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_7, sums+2*v);
            TTI_SFPSHFT(-8*v & 0xfff, 4, 5, shift);
            TTI_SFPSETEXP(0, zero, 5, 0);
            TTI_SFPMAD(6, 5, v, v, 0);
        }
        TTI_SFPLOAD(6, sfpi::SFPLOAD_MOD0_FMT_FP32, ADDR_MOD_5, sums);
        TTI_SFPSETEXP(0, zero, 4, 0);
        TTI_SFPMAD(6, 4, 0, 0, 0);
    });
    math::_configure_default_zero_flag_state_();
}

// total += x 2^e for the sums of `n` groups, of which the i-th one stands in area i. Four totals at a time stay in the registers 0 to 3, and get the groups in their order.
inline void add_up(const uint8_t* of, uint32_t n, bool begun) {
    constexpr uint32_t f32 = sfpi::SFPLOAD_MOD0_FMT_FP32;
    uint32_t bring[areas];
    for (uint32_t i = 0; i < n; ++i) bring[i] = TT_OP_SFPLOAD(4, sfpi::SFPLOAD_MOD0_FMT_INT32, ADDR_MOD_7, powers+of[i]*(width/2)-i*tall_sum);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    for (uint32_t k = 0; k < width/4; ++k) {            // D is 8k, and a sum more for each group
#pragma GCC unroll 4
        for (uint32_t v = 0; v < 4; ++v) {
            if (begun) TTI_SFPLOAD(v, f32, ADDR_MOD_7, total+2*v);
            else TTI_SFPMOV(0, p_sfpu::LCONST_0, v, 0);
        }
        for (uint32_t i = 0; i < n; ++i) {
            ckernel::instrn_buffer[0] = bring[i]-6*k;
            TTI_REPLAY(11, one_group, 0, 0);
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 0, 0, 0, p_setrwc::SET_D);
#pragma GCC unroll 4
        for (uint32_t v = 4; v--;) TTI_SFPSTORE(v, f32, ADDR_MOD_7, total+2*v);             // the last one to be ready comes last
        TTI_SETRWC(p_setrwc::CLR_NONE, p_setrwc::CR_D, 8, 0, 0, p_setrwc::SET_D);
    }
}

inline void products(const uint32_t* bits) {
    using namespace ckernel;
    uint32_t in_b = 0, n = 0;
    uint8_t of[areas];
    bool begun = false;
    const auto flush = [&] {
        begin_vectors();
        if (!begun) _llk_math_wait_for_dest_available_<DST_SYNC_MODE>();                    // what came of the row before is packed
        add_up(of, n, begun);
        end_vectors();
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::WAIT_SFPU);
        mark_lines<true>(sums, sums+n*tall_sum);
        begun = true;
        n = 0;
    };
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
    for (uint32_t g = 0; g < groups; ++g) {
        uint32_t rows = __builtin_popcount(bits[g/2] >> 16*(g%2) & 0xffff);
        if (!rows) continue;
        look_at(sums+n*tall_sum);
        do {
#pragma GCC unroll 2
            for (uint32_t k = 0; k < halves; ++k) {
                TTI_REPLAY(0, 11, 0, 0);
                TTI_ELWMUL(p_setrwc::CLR_A, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_2, 0);
                TTI_REPLAY(0, 11, 0, 0);
                if (k+1 < halves) TTI_ELWMUL(p_setrwc::CLR_A, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_3, 0);
                else TTI_ELWMUL(p_setrwc::CLR_A, 0, p_elwise::SRCB_BCAST_ALL, ADDR_MOD_4, 0);
            }
            if (++in_b == 8) {
                TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_B);
                in_b = 0;
            }
        } while (--rows);
        of[n++] = g;
        if (n == areas) flush();
    }
    if (n || !begun) flush();                           // a step of one row can have nothing here, and its sums begin with that
    if (in_b) TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD_F);
}

inline void grid() {
    constexpr float anchor = float((1u << 24)-(1u << 18))/(1ull << NN_GRID);
    begin_vectors();
    const vFloat up = anchor;
#pragma GCC unroll 12
    for (uint32_t i = total/2; i < total/2+width; i += 4) {
        vFloat a = load(i), b = load(i+1), c = load(i+2), d = load(i+3);
        a += up; b += up; c += up; d += up;
        store(i, a-up); store(i+1, b-up); store(i+2, c-up); store(i+3, d-up);
    }
    end_vectors();
}

// In the heap a row has its two halves side by side. Bring all the left halves together (and the right ones) for the tile of y.
inline void lay_out() {
    begin_vectors();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < part_rows/4; ++g) {
#pragma GCC unroll 2
        for (uint32_t odd = 0; odd < 2; ++odd) {
            vFloat l = load(4*g+odd), r = load(4*g+odd+2);
            // The subrows (a b c d) (e f g h) become (a c e g) (b d f h).
            vFloat b = l, d = r, e = l, f = b, a = r, h = d;
            sfpi::subvec_transp(l, b, r, d, e, f, a, h);
            v_if ((sfpi::vConstTileId & 16) != 0) { l = r; b = d; }
            v_endif;
            store(32+at(0, g, odd), l);
            store(32+at(1, g, odd), b);
        }
    }
    if constexpr (part_rows == 16) {                     // the output line has whole tiles
#pragma GCC unroll 16
        for (uint32_t i = 48; i < 64; ++i) store(i, 0.f);
    }
    end_vectors();
}
#endif

#ifdef TRISC_PACK
// DST keeps what is in it: the exponents are for all rows of the step.
inline void keep() { _llk_pack_dest_section_done_<DST_SYNC_MODE, DST_ACCUM_MODE, false>(); }

#define DOWN_PACR(mod, lines, last) \
    TTI_PACR(p_pacr::CFG_CTXT_0, p_pacr::NO_ROW_PAD_ZERO, p_pacr::DST_ACCESS_NORMAL_MODE, mod, p_pacr::ADDR_CNT_CTXT_0, p_pacr::P_ZERO_OUTPUT_DISABLED, lines, 0, 0, p_pacr::NO_CTXT_CTRL, 0, last)
// B, four lines of DST at a time. Behind an odd number of rows of six lines two more come that nobody reads.
inline void write(uint32_t count) {
    using namespace ckernel;
    using namespace ckernel::packer;
    constexpr uint32_t words = static_cast<uint32_t>(DataFormat::Int32);
    static_assert(batch*raw_lines%4 == 0);
    _llk_pack_reconfig_data_format_<true>(words, words, row_bytes/16);
    addr_mod_pack_t{.y_src = {.incr = 4}}.set(ADDR_MOD_0);
    addr_mod_pack_t{.y_src = {.clr = 1}}.set(ADDR_MOD_1);
    set_dst_write_addr(0);
    TTI_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Y, 0);
    const uint32_t to = front()-1+made/16;
    for (uint32_t done = 0; !done || done < count;) {
        const uint32_t n = count-done < batch ? count-done : batch;
        _llk_packer_wait_for_math_done_();
        if (n) {
            program_packer_destination(to+done*(row_bytes/16));
            for (uint32_t k = (n*raw_lines+3)/4; --k;) DOWN_PACR(ADDR_MOD_0, p_pacr::ALL_INTF_ACTIVE, 0);
            DOWN_PACR(ADDR_MOD_1, p_pacr::ALL_INTF_ACTIVE, 1);
        }
        keep();
        done += n;
        if (!count) break;
    }
}

// From here on one row of each output tile goes to its place among the sums, a tile of these further each time: SCRATCH_SEC2 has that way, as in llk_pack_untilize.h.
inline void setup() {
    using namespace ckernel;
    using namespace ckernel::packer;
    addr_mod_pack_t{.y_src = {.incr = 2}}.set(ADDR_MOD_2);
    addr_mod_pack_t{.y_src = {.clr = 1}}.set(ADDR_MOD_3);
    TTI_SETDMAREG(0, part_bytes/16, 0, LO_16(p_gpr_pack::TMP0));
    TTI_SETDMAREG(0, 0, 0, HI_16(p_gpr_pack::TMP0));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    TTI_WRCFG(p_gpr_pack::TMP0, 0, SCRATCH_SEC2_val_ADDR32);
    TTI_NOP;
}

// The two interfaces pack the left and the right half of a row.
inline void pack(uint32_t row) {
    using namespace ckernel;
    using namespace ckernel::packer;
    set_dst_write_addr(0);
    TTI_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Y, total);
    program_packer_destination(mxfp4::base(cb_sum)-1+row*8);
    for (uint32_t t = width; --t;) {
        DOWN_PACR(ADDR_MOD_2, p_pacr::TWO_INTFS_ACTIVE, 1);
        TTI_CFGSHIFTMASK(1, 0b011, 32-1, 0, 0b11, THCON_SEC0_REG1_L1_Dest_addr_ADDR32);
        TTI_NOP;
    }
    DOWN_PACR(ADDR_MOD_3, p_pacr::TWO_INTFS_ACTIVE, 1);
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
}
#undef DOWN_PACR
#endif

inline void multiply(const Unit& unit, bool first) {
    [[maybe_unused]] const uint32_t h = get_tile_address(cb_hidden, 0);
    const uint32_t weights = get_tile_address(cb_routed, 0);
    MATH((clocks.begin()));
    invalidate_l1_cache();
    const Need need(unit, weights);
    tile_regs_acquire();
    cb_reserve_back(cb_made, up_tiles);
    pack_reconfig_l1_acc(0);
    UNPACK((bring(need)));
    MATH((correct(need.count)));
    PACK((write(need.count)));
    cb_push_back(cb_made, up_tiles);
    pack_reconfig_data_format(cb_hidden);
    pack_init(cb_hidden);
    reconfig_data_format_srcb(cb_z, cb_hidden);
    setup();
    UNPACK(bool first_row = true);
    pack_reconfig_l1_acc(most > 1 || !first);
    for (uint32_t r = 0; r < most; ++r) if (most == 1 || (unit.share[r] && need.any(r))) {
        UNPACK((feed(need, r, h, first_row)));
        MATH((products(need.of[r])));
        MATH((grid()));
        tile_regs_commit();
        tile_regs_wait();
        PACK((pack(r)));
        PACK((keep()));
    }
    UNPACK(if (first_row) await_b());
    // Leave DST empty, as everybody else does
    MATH((_llk_math_wait_for_dest_available_<DST_SYNC_MODE>()));
    tile_regs_commit();
    tile_regs_wait();
    tile_regs_release();
    ++turn;
    MATH((clocks.end()));
    UNPACK((finish()));
}
}  // namespace experts::down
