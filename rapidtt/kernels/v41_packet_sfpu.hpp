#pragma once
// Unpacks a page of host RAM (T1792-I) with integers on the SFPU.
#ifdef TRISC_MATH
namespace trits {
// Input/output are U32 pairs in face order; one vector holds 32 independent words.
// Process the even, then the odd byte pair as two 16-bit fields in every lane.
// If n = sum(t_i 3^i), sum(t_i 4^i) = n + q1 + 4 q2 + 16 q3 + 64 q4,
// qj = floor(n/3^j). For n<243 these quotients are exactly the high bits of
// 171n, 57n, 19n (>>9), and 203n (>>14). 203*242 < 65536: no field carries.
constexpr int sh = 5, cc = sfpi::SFPIADD_MOD1_CC_NONE;
constexpr int ui = sfpi::SFPLOAD_MOD0_FMT_INT32, uo = sfpi::SFPSTORE_MOD0_FMT_INT32;

#if defined(EP_FAST) && (EP_FAST & 262144)
// EP_FAST & 262144: the masks are shifted with the digits, and the digit 2 becomes 3 at the end, in one pass over 15 vectors: 854 instructions for a page and
// not 926. What stays in registers during pair(): L12=0x00ff00ff, L13=0x00f000f0, L14=0x007c007c, L0=0x007f007f, L6=0x00c000c0.
template<int z, int i, bool odd>
sfpi_inline void pair() {
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, 2*i);
    if constexpr (odd) { TTI_SFPSHFT(0xff8, 1, 1, sh); }
    TTI_SFPAND(0, 12, 1, 0);                 // L1 = n
    TTI_SFPMOV(0, 1, z, 0);
    TTI_SFPSHFT(1, 1, 2, sh);
    TTI_SFPIADD(0, 1, 2, cc);
    TTI_SFPSHFT(4, 1, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // L2 = 19n
    TTI_SFPSHFT(0xffb, 2, 3, sh);            // >> 5
    TTI_SFPAND(0, 13, 3, 0);                 // & 0x00f000f0 = 16 q3
    TTI_SFPIADD(0, 3, z, cc);
    TTI_SFPSHFT(1, 2, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 57n
    TTI_SFPSHFT(0xff9, 2, 3, sh);            // >> 7
    TTI_SFPAND(0, 14, 3, 0);                 // & 0x007c007c = 4 q2
    TTI_SFPIADD(0, 3, z, cc);
    TTI_SFPSHFT(1, 2, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 171n
    TTI_SFPSHFT(0xff7, 2, 3, sh);            // >> 9
    TTI_SFPAND(0, 0, 3, 0);                  // & 0x007f007f = q1
    TTI_SFPIADD(0, 3, z, cc);
    TTI_SFPSHFT(5, 1, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 203n
    TTI_SFPSHFT(0xff8, 2, 3, sh);            // >> 8
    TTI_SFPAND(0, 6, 3, 0);                  // & 0x00c000c0 = 64 q4
    TTI_SFPIADD(0, 3, z, cc);
}

template<int i>
sfpi_inline void vector() {
    pair<4, i, false>(); pair<5, i, true>();
    // Bits [15:10] and [31:26] of L4/L5 are 0 (max base-4 value is 0x2aa), so (x >> 8) & 0x00ff00ff = 5th digit.
    TTI_SFPSHFT(0xff8, 4, 2, sh);
    TTI_SFPAND(0, 12, 2, 0);
    TTI_SFPSHFT(0xff8, 5, 3, sh);
    TTI_SFPAND(0, 12, 3, 0);
    TTI_SFPSHFT(8, 3, 3, sh);
    TTI_SFPOR(0, 3, 2, 0);
    if constexpr (i%4 == 0) {
        TTI_SFPMOV(0, 2, 7, 0);
    } else {
        TTI_SFPSHFT(2*(i%4), 2, 2, sh);
        TTI_SFPOR(0, 2, 7, 0);
    }
    if constexpr (i%4 == 3) { TTI_SFPSTORE(7, uo, ADDR_MOD_7, 2*(16*(6+i/8)+(i/4)%2)); }
    TTI_SFPAND(0, 12, 4, 0);
    TTI_SFPAND(0, 12, 5, 0);
    TTI_SFPSHFT(8, 5, 5, sh);
    TTI_SFPOR(0, 5, 4, 0);
    TTI_SFPSTORE(4, uo, ADDR_MOD_7, 2*(16*(i/2)+i%2));
}

template<int slot>
sfpi_inline void map2to3() {
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, 2*slot);
    TTI_SFPSHFT(0xfff, 1, 2, sh);
    TTI_SFPAND(0, 14, 2, 0);                 // L14 = 0x55555555
    TTI_SFPOR(0, 2, 1, 0);
    TTI_SFPSTORE(1, uo, ADDR_MOD_7, 2*slot);
}

#if EXPERT_FILL_TB
// The page goes to a compact home too. This is map2to3 for the vectors V = 3r, 3r+1, 3r+2, and it leaves round r of the page's TB1920
// packet (v41_home_sfpu.hpp) in the vectors 2..15 of DST, which are free: they lie between the slots of the first and the second tile. What
// W1, W2 and F are says trits.encode(). L4 carries F from an even round to the odd one behind it. 98 operations more for a page.
#define TI_SLOT(v) (2*(16*((v)/2)+(v)%2))
#define TI_PACKET(v) (2*(2+(v)))
template<int r>
sfpi_inline void map2to3_packed() {
    TTI_SFPLOAD(0, ui, ADDR_MOD_7, TI_SLOT(3*r));
    TTI_SFPSHFT(0xfff, 0, 3, sh);
    TTI_SFPAND(0, 14, 3, 0);                 // L3 = digits 2 of the first
    TTI_SFPOR(0, 3, 0, 0);
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, TI_SLOT(3*r));
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, TI_SLOT(3*r+1));
    TTI_SFPSHFT(0xfff, 1, 2, sh);
    TTI_SFPAND(0, 14, 2, 0);
    TTI_SFPOR(0, 2, 1, 0);
    TTI_SFPSTORE(1, uo, ADDR_MOD_7, TI_SLOT(3*r+1));
    TTI_SFPLOAD(2, ui, ADDR_MOD_7, TI_SLOT(3*r+2));
    TTI_SFPSHFT(0xfff, 2, 5, sh);
    TTI_SFPAND(0, 14, 5, 0);                 // L5 = E, digits 2 of the third
    TTI_SFPMOV(0, 2, r%2 ? 6 : 4, 0);
    TTI_SFPAND(0, 14, r%2 ? 6 : 4, 0);       // F = its digits 1
    TTI_SFPOR(0, 5, 2, 0);
    TTI_SFPSTORE(2, uo, ADDR_MOD_7, TI_SLOT(3*r+2));
    TTI_SFPMOV(0, 5, 7, 0);
    TTI_SFPAND(0, 0, 7, 0);                  // L7 = E0: the first is not 0
    TTI_SFPXOR(0, 7, 5, 0);                  // L5 = E1: it is
    TTI_SFPAND(0, 7, 3, 0);
    TTI_SFPOR(0, 3, r%2 ? 6 : 4, 0);         // F |= its sign in E0
    TTI_SFPSHFT(1, 7, 3, sh);
    TTI_SFPOR(0, 3, 0, 0);
    TTI_SFPXOR(0, 7, 0, 0);                  // the first with 10 in E0
    TTI_SFPSHFT(1, 5, 3, sh);                // L3 = 10 in E1
    TTI_SFPOR(0, 3, 5, 0);
    TTI_SFPAND(0, 1, 5, 0);
    TTI_SFPOR(0, 5, 0, 0);                   // W1: the second in E1
    TTI_SFPXOR(0, 5, 1, 0);
    TTI_SFPOR(0, 3, 1, 0);                   // W2: the second, 10 in E1
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, TI_PACKET((5*r+1)/2));
    TTI_SFPSTORE(1, uo, ADDR_MOD_7, TI_PACKET((5*r+1)/2+1));
    if constexpr (r%2) {
        TTI_SFPSHFT(1, 6, 6, sh);
        TTI_SFPOR(0, 6, 4, 0);
    }
    if constexpr (r%2 || r == 4) { TTI_SFPSTORE(4, uo, ADDR_MOD_7, TI_PACKET(2+5*(r/2))); }
}
#endif

__attribute__((noinline)) void page() {
    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vConstIntPrgm0 = 0x00ff00ffu;
    sfpi::vConstIntPrgm1 = 0x00f000f0u;
    sfpi::vConstIntPrgm2 = 0x007c007cu;
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFPLOAD(0, ui, ADDR_MOD_7, 2*12);     // literal tail, before writing vector 12
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, 2*(16*7+1));
#if EXPERT_FILL_TB
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, TI_PACKET(13));
#endif
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x007f);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x007f);
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_UPPER, 0x00c0);
    TTI_SFPLOADI(6, sfpi::SFPLOADI_MOD0_LOWER, 0x00c0);
    vector<0>(); vector<1>(); vector<2>(); vector<3>();
    vector<4>(); vector<5>(); vector<6>(); vector<7>();
    vector<8>(); vector<9>(); vector<10>(); vector<11>();
    sfpi::vConstIntPrgm2 = 0x55555555u;
#if EXPERT_FILL_TB
    map2to3_packed<0>(); map2to3_packed<1>(); map2to3_packed<2>(); map2to3_packed<3>(); map2to3_packed<4>();
#else
    map2to3<0>();   map2to3<1>();   map2to3<16>();  map2to3<17>();
    map2to3<32>();  map2to3<33>();  map2to3<48>();  map2to3<49>();
    map2to3<64>();  map2to3<65>();  map2to3<80>();  map2to3<81>();
    map2to3<96>();  map2to3<97>();  map2to3<112>();
#endif
    _llk_math_eltwise_sfpu_done_();
}
#else
template<int z, int i, bool odd>
sfpi_inline void pair() {
    TTI_SFPLOAD(1, ui, ADDR_MOD_7, 2*i);
    if constexpr (odd) { TTI_SFPSHFT(0xff8, 1, 1, sh); }
    TTI_SFPAND(0, 12, 1, 0);                 // L1 = n
    TTI_SFPMOV(0, 1, z, 0);
    TTI_SFPSHFT(1, 1, 2, sh);
    TTI_SFPIADD(0, 1, 2, cc);
    TTI_SFPSHFT(4, 1, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // L2 = 19n
    TTI_SFPSHFT(0xff7, 2, 3, sh);
    TTI_SFPAND(0, 0, 3, 0);
    TTI_SFPSHFT(4, 3, 3, sh);
    TTI_SFPIADD(0, 3, z, cc);                // 16 q3
    TTI_SFPSHFT(1, 2, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 57n
    TTI_SFPSHFT(0xff7, 2, 3, sh);
    TTI_SFPAND(0, 0, 3, 0);
    TTI_SFPSHFT(2, 3, 3, sh);
    TTI_SFPIADD(0, 3, z, cc);                // 4 q2
    TTI_SFPSHFT(1, 2, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 171n
    TTI_SFPSHFT(0xff7, 2, 3, sh);
    TTI_SFPAND(0, 0, 3, 0);
    TTI_SFPIADD(0, 3, z, cc);                // q1
    TTI_SFPSHFT(5, 1, 3, sh);
    TTI_SFPIADD(0, 3, 2, cc);                // 203n
    TTI_SFPSHFT(0xff2, 2, 3, sh);
    TTI_SFPAND(0, 13, 3, 0);
    TTI_SFPSHFT(6, 3, 3, sh);
    TTI_SFPIADD(0, 3, z, cc);                // 64 q4
    TTI_SFPSHFT(0xfff, z, 3, sh);
    TTI_SFPAND(0, 14, 3, 0);
    TTI_SFPOR(0, 3, z, 0);                   // base-4 digit 2 -> native code 3
}

template<int i>
sfpi_inline void vector() {
    pair<4, i, false>(); pair<5, i, true>();
    // The first vector pair is read before its own slot is written.
    // Other pairs land beyond the 13 compact input vectors, in
    // 2-KiB-spaced slots inside the 16-KiB acquired half of FP32 DST.
    // Fifth digits from four inputs form one extra output vector in L7.
    TTI_SFPSHFT(0xff8, 4, 6, sh);
    TTI_SFPAND(0, 13, 6, 0);
    TTI_SFPSHFT(0xff8, 5, 3, sh);
    TTI_SFPAND(0, 13, 3, 0);
    TTI_SFPSHFT(8, 3, 3, sh);
    TTI_SFPOR(0, 3, 6, 0);
    if constexpr (i%4 == 0) {
        TTI_SFPMOV(0, 6, 7, 0);
    } else {
        TTI_SFPSHFT(2*(i%4), 6, 6, sh);
        TTI_SFPOR(0, 6, 7, 0);
    }
    if constexpr (i%4 == 3) { TTI_SFPSTORE(7, uo, ADDR_MOD_7, 2*(16*(6+i/8)+(i/4)%2)); }
    TTI_SFPAND(0, 12, 4, 0);
    TTI_SFPAND(0, 12, 5, 0);
    TTI_SFPSHFT(8, 5, 5, sh);
    TTI_SFPOR(0, 5, 4, 0);
    TTI_SFPSTORE(4, uo, ADDR_MOD_7, 2*(16*(i/2)+i%2));
}

__attribute__((noinline)) void page() {
    _llk_math_eltwise_sfpu_start_(0);
    sfpi::vConstIntPrgm0 = 0x00ff00ffu;
    sfpi::vConstIntPrgm1 = 0x00030003u;
    sfpi::vConstIntPrgm2 = 0x01550155u;
    TTI_SFPENCC(sfpi::SFPENCC_IMM12_BOTH, 0, 0, sfpi::SFPENCC_MOD1_EI_RI);
    TTI_SFPLOAD(0, ui, ADDR_MOD_7, 2*12);     // literal tail, before writing vector 12
    TTI_SFPSTORE(0, uo, ADDR_MOD_7, 2*(16*7+1));
    // >>9 leaves only 7 bits in each field. Do not let bit 16 leak into bit 7.
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_UPPER, 0x007f);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_LOWER, 0x007f);
    vector<0>(); vector<1>(); vector<2>(); vector<3>();
    vector<4>(); vector<5>(); vector<6>(); vector<7>();
    vector<8>(); vector<9>(); vector<10>(); vector<11>();
    _llk_math_eltwise_sfpu_done_();
}
#endif
}  // namespace trits
#endif

#include "v41_expert_short_pack.hpp"
#if EXPERT_FILL_TB
static_assert(EXPERT_COLD && EXPERT_WARM == 2 && (EP_FAST & 262144));   // the other decoder of T1792-I makes no packets
#endif
#if EXPERT_WARM == 2
// CB20 of a resident (warm) job carries TB1920 packets, of a PCIe (cold) job T1792-I packets.
// Without a PCIe stream on the card (EXPERT_COLD == 0) every TI job is resident.
#include "v41_home_sfpu.hpp"
#ifdef TRISC_MATH
inline void ti_page([[maybe_unused]] bool cold) {
#if EXPERT_COLD
    if (cold) trits::page(); else home_trits::page<true>();
#else
    home_trits::page<true>();
#endif
}
#endif
#define TI_PAGE(cold) ti_page(cold)
#else
#define TI_PAGE(cold) trits::page()
#endif

#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
// Hands pages over by the hardware's semaphores alone. TRISC0 and TRISC1 count the halves of DST in the same way. TRISC1 says that MATH is done only behind
// tile_regs_acquire(), when the packer has left the half, and waits for the unpacker before it clears and computes. So the unpacker never writes to DST while
// the SFPU works.
inline void packet_copy_page([[maybe_unused]] uint32_t k, [[maybe_unused]] uint32_t& dest_id) {
#if defined(TRISC_UNPACK) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const uint32_t id = get_operand_id(20);
    const uint32_t addr = get_local_cb_interface(id).fifo_rd_ptr - 1 + get_local_cb_interface(id).fifo_page_size * k;
    const uint32_t dst_byte_addr = 16u * (4u + (dest_id ? DEST_REGISTER_HALF_SIZE : 0u));
    // STALL_CFG waits for the last unpack before the base and the destination of the next context change.
    t6_semaphore_wait_on_zero<p_stall::STALL_UNPACK>(semaphore::MATH_DONE);
    t6_semaphore_get<p_stall::UNPACK0>(semaphore::MATH_DONE);
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TT_SETDMAREG(0, LOWER_HALFWORD(addr), 0, LO_16(p_gpr_unpack::TMP_LO));
    TT_SETDMAREG(0, UPPER_HALFWORD(addr), 0, HI_16(p_gpr_unpack::TMP_LO));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::UNPACK);
    if (unp_cfg_context == 0) {
        TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, THCON_SEC0_REG3_Base_address_ADDR32);
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx0_address_RMW>(dst_byte_addr);
    } else {
        TTI_WRCFG(p_gpr_unpack::TMP_LO, p_cfg::WRCFG_32b, THCON_SEC0_REG3_Base_cntx1_address_ADDR32);
        cfg_reg_rmw_tensix<THCON_SEC0_REG5_Dest_cntx1_address_RMW>(dst_byte_addr);
    }
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    ckernel_template::run();
    t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
    switch_config_context(unp_cfg_context);
    dest_id ^= 1u;
#elif defined(TRISC_MATH) && defined(ARCH_BLACKHOLE)
    using namespace ckernel;
    t6_semaphore_post<p_stall::MATH>(semaphore::MATH_DONE);
    t6_semaphore_wait_on_zero<p_stall::STALL_SYNC>(semaphore::UNPACK_TO_DEST);
    t6_semaphore_get<p_stall::MATH | p_stall::WAIT_SFPU>(semaphore::UNPACK_TO_DEST);
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, ckernel::math::get_dest_index_in_faces(0, 0));
    TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, ckernel::math::get_dest_index_in_faces(0, 1));
#elif !defined(ARCH_BLACKHOLE)
    copy_tile(20, k, 0);
#endif
}
#endif

// No live partial crosses decode. The movers and PACK have independent
// credits for the same native pages. The FPU waits on all of them.
template<uint32_t pages, uint32_t projections>
#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
inline void decode_stripe([[maybe_unused]] bool cold, [[maybe_unused]] uint32_t& dest_id) {
#else
inline void decode_stripe([[maybe_unused]] bool cold) {
#endif
    constexpr uint32_t chunk = RAPIDTT_BURST;
    reconfig_data_format_srca(20);
    copy_init(20);
    MATH((_llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>()));
    pack_reconfig_data_format<true>(17);
#if defined(EP_FAST) && (EP_FAST & 262144)
    ti_unpack_init();
    short_pack_init();
#else
    short_pack_stride();
#endif
    for (uint32_t op = 0; op < projections; ++op) {
        for (uint32_t b=0; b<pages; b+=chunk) {
            cb_wait_front(20,chunk);
#if EXPERT_WARM
            if (!cold) cb_wait_front(21,chunk);
#endif
            cb_reserve_back(17,chunk*8);
            PACK((get_local_cb_interface(17).fifo_wr_tile_ptr=4));
            for (uint32_t k=0; k<chunk; ++k) {
                tile_regs_acquire();
#if !(defined(EP_KNOCK) && (EP_KNOCK & 8))
#if defined(EP_W7) && (EP_W7 & 1) && defined(EP_FAST) && (EP_FAST & 524288) && RAPIDTT_ROWS > 1
                packet_copy_page(k, dest_id);
#elif defined(EP_FAST) && (EP_FAST & 262144)
                ti_copy_page(k);
#else
                copy_tile(20,k,0);
#endif
#endif
#if !(defined(EP_KNOCK) && (EP_KNOCK & 2))
                MATH((TI_PAGE(cold)));
#endif
                tile_regs_commit(); tile_regs_wait();
#if !(defined(EP_KNOCK) && (EP_KNOCK & 4))
#if defined(EP_FAST) && (EP_FAST & 262144)
                short_pack_8();
#if EXPERT_FILL_TB
                if (cold) tb_pack(k);
#endif
#else
                pack_tile(0,17); pack_tile(1,17); pack_tile(2,17); pack_tile(3,17);
                pack_tile(4,17); pack_tile(5,17); pack_tile(6,17); pack_tile(7,17);
#endif
#endif
                tile_regs_release();
            }
            cb_push_back(17,chunk*8);
            cb_pop_front(20,chunk);
#if EXPERT_FILL_TB
            tb_follow(chunk);
#endif
#if EXPERT_WARM
            if (!cold) cb_pop_front(21,chunk);
#endif
        }
#if EXPERT_COLD
        if (cold) {
            cb_reserve_back(23,1);
            cb_push_back(23,1);
        }
#endif
    }
#if defined(EP_FAST) && (EP_FAST & 262144)
    ti_unpack_done();
#endif
#if !(defined(EP_W4) && (EP_W4 & 4))
    reconfig_data_format_srca(1);
#endif
    pack_reconfig_data_format<true>(16);
}
