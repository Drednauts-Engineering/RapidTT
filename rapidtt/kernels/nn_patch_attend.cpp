// The attention of a layer with many patches (nn/patches.py): a = softmax(q k'/sqrt(head)) v, every core for some rows of some heads.
//
// The queries stay, keys and values come in blocks of NN_KEYS tiles, and with each of them which rows it is for. A value has some ones: a tile more,
// or the right half of its last tile if the head leaves it free (NN_WIDE_V == NN_HEAD). So the sum of the weights of a row comes out of the same
// product as its values, and is what the result is divided by at the end. Nothing asks for the largest score of a row before: the weights are e^s as they are. That holds as
// long as the largest scores of all rows are between -76 and 76. Where the sum says that they were not, the result is ALARM.
//
// With NN_CAREFUL they can be five times as large. Then the keys come twice. The first time only finds c = 4 ln(sum of e^(s/4)) for every row,
// which is as much as its largest score or up to 4 ln(keys) more, and the second time the weights are e^(s-c). For this the queries have one tile
// more, with -c in its first column, and the keys one with ones there.
//
// Only the thread that packs uses the SFPU: for e^s, and at the end to divide.
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_patch_sfpu.hpp"
#include "nn_product.hpp"

namespace {
using namespace patch;
constexpr uint32_t cb_q = 0, cb_k = 1, cb_v = 2, cb_p = 3, cb_sums = 4, cb_summed = 5, cb_job = 7, cb_out = 16;
constexpr uint32_t head = NN_HEAD, keys = NN_KEYS, wide = NN_WIDE_V;    // tiles of a head, keys in a block, tiles of a value with the ones
constexpr uint32_t together = NN_TOGETHER, abreast = NN_ABREAST;        // rows whose weights are there at the same time, keys of a product
constexpr uint32_t most = NN_MOST, deep = head+NN_CAREFUL;              // rows of queries that have room, tiles of a query with c
constexpr float COARSE = .25f;                                          // of the scores, the first time
constexpr uint32_t scale = NN_SCALE;                                    // the bits of 1/sqrt(head)
constexpr auto SCORES = NN_FINE ? MathFidelity::HiFi2 : MathFidelity::LoFi, VALUES = MathFidelity::LoFi;    // values have five bits, keys maybe too
constexpr float ALARM = 0x1p100f;

// ---- on the thread that packs ------------------------------------------------------------------------------------------------------
// TT-Metal's fast e^x (after N. N. Schraudolph, A Fast, Compact Approximation of the Exponential Function): 256*(x/ln 2+127) as an integer has
// the exponent of 2^(x/ln 2) and the first eight bits of what a straight line gives for its mantissa. It is off by up to 3 % to either side. Its 16
// bits without a sign reach from e^-88 to e^88, and with the macros of its second half a vector takes one clock. What is below -88 comes out as if it
// were as far above it, for the rounding drops the sign: e^-120 as e^-56. Beside a largest score of -76 that is nothing before -170. The first half of
// theirs, which makes -88 of all that, takes two clocks more. It is only there with NN_CAREFUL, whose scores less c get to -600.
// The macros are from ckernel_sfpu_exp.h of TT-Metal, changed: (c) 2026 Tenstorrent USA, Inc. and (c) 2026 Jason Davies, Apache-2.0 (THIRD_PARTY.md).
#ifdef TRISC_PACK
inline void exp_start() {
    llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(ckernel::sfpu::exp_init<true, scale, true, true>);
#ifndef DISABLE_SFPLOADMACRO
    load_replay_buf(0, 32, [] {
#define FOUR TTI_SFPLOADMACRO(0, 0, ADDR_MOD_6, 0); TTI_SFPLOADMACRO(1, 0, ADDR_MOD_6, 0); TTI_SFPLOADMACRO(2, 0, ADDR_MOD_6, 0); TTI_SFPLOADMACRO(3, 0, ADDR_MOD_6, 0);
        FOUR FOUR FOUR FOUR                                             // half a tile of DST, and on to the next one
#if NN_CAREFUL
#define TWO(i) TTI_SFPLOADMACRO(i, 0, ADDR_MOD_6, 0); TTI_SFPNOP; TTI_SFPLOADMACRO(i+1, 0, ADDR_MOD_6, 0); TTI_SFPNOP;
        TWO(4) TWO(6) TWO(4) TWO(6)                                     // a quarter of a tile gets no less than -88
#undef TWO
#else
        FOUR FOUR FOUR FOUR
#endif
#undef FOUR
    });
#endif
}

// The next ones are e^(x*share).
inline void exp_of(float share) {
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::WAIT_SFPU);
    sfpi::vConstFloatPrgm0 = 256.f/.69314718f*__builtin_bit_cast(float, scale)*share;
    sfpi::vConstFloatPrgm2 = -88.5f/__builtin_bit_cast(float, scale)/share;
}

// The next tile of DST
inline void exp_tile() {
#ifdef DISABLE_SFPLOADMACRO
    for (uint32_t i = 0; i < 32; ++i) {
        TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
        if constexpr (NN_CAREFUL) TTI_SFPSWAP(0, p_sfpu::LREG14, p_sfpu::LREG0, 9);
        TTI_SFPMAD(p_sfpu::LREG12, p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LREG0, 0);
        TTI_SFP_STOCH_RND(0, 0, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_UINT16);
        TTI_SFPSHFT(15, p_sfpu::LREG0, p_sfpu::LREG0, 1);
        TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_6, 0);
    }
#elif NN_CAREFUL
    TTI_REPLAY(0, 16, 0, 0);
    TTI_REPLAY(0, 16, 0, 0);
#else
    TTI_REPLAY(0, 32, 0, 0);
#endif
}

// e^x of the tiles of DST, and into the buffer cb. A tile goes while the SFPU is at the next one. The first n columns of tile `veiled`, if there is
// such a one, are zeros: keys that are not there.
inline void hide(uint32_t t, uint32_t n);
inline void exp_pack(uint32_t cb, uint32_t first, uint32_t veiled, uint32_t n) {
    const auto& room = get_local_cb_interface(cb);
    const uint32_t size = room.fifo_page_size, to = room.fifo_wr_ptr-1+first*size;
    const bool behind = veiled >= abreast;
    const auto pack = [&](uint32_t t) { _llk_pack_<DST_SYNC_MODE, DST_ACCUM_MODE, PackMode::Default>(t, to+t*size); };
    _llk_math_eltwise_sfpu_start_(0);
#if NN_CAREFUL && !defined(DISABLE_SFPLOADMACRO)
    for (uint32_t i = 0; i < 4*abreast; ++i) TTI_REPLAY(16, 16, 0, 0);
    TTI_SFPNOP;
    TTI_SFPNOP;
    TTI_SFPNOP;
    _llk_math_eltwise_sfpu_done_();                                     // back to the first tile
#endif
#pragma GCC unroll 4
    for (uint32_t t = 0; t < abreast; ++t) {
        exp_tile();
        if (behind && t) pack(t-1);
    }
#pragma GCC unroll 6
    for (uint32_t i = 0; i < 6; ++i) TTI_SFPNOP;                        // until the last macro is through
    _llk_math_eltwise_sfpu_done_();
    if (!behind) hide(veiled, n);
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
    for (uint32_t t = behind ? abreast-1 : 0; t < abreast; ++t) pack(t);
}

// Zeros in the first n columns of a tile of DST: keys that are not there
inline void hide(uint32_t t, uint32_t n) {
    _llk_math_eltwise_sfpu_start_(t);
    for (uint32_t i = 0; i < 32; ++i) {
        const sfpi::vInt column = (sfpi::vConstTileId & 14)+int(16*(i/8%2)+i%2);
        v_if (column < int(n)) { store(0, 0.f); }
        v_endif;
        sfpi::dst_reg++;
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 0: the sums of e^(s/4), in all columns of the right half. Then -c, before the scale of the scores. The logarithm is off by up to .06.
inline void lift() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t g = 0; g < 8; ++g) {
        const vFloat sum = load(at(g, 2)), whole = sfpi::convert<vFloat>(sfpi::convert<sfpi::vSMag>(sfpi::exexp(sum)), sfpi::RoundMode::Nearest);
        const vFloat log = whole+sfpi::setexp(sum, 127)-1.f;                                    // of base 2
        const vFloat c = log*(-.69314718f/COARSE/__builtin_bit_cast(float, scale));
        for (uint32_t k = 0; k < 4; ++k) store(at(g, k), c);
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 0: the sums of the weights, in all columns of the right half. Tiles 1..n: what is divided by them.
template <uint32_t n>
inline void divide() {
    _llk_math_eltwise_sfpu_start_(0);
    for (uint32_t half = 0; half < 2; ++half) {
        for (uint32_t g = 0; g < 4; ++g) {
            const vFloat sum = load(at(0, 2)), near = sfpi::approx_recip(sum);
            const sfpi::vInt exponent = sfpi::exexp(sum);
            vFloat one = near*(vFloat(2.f)-sum*near), more = 0.f;       // 7 bits, then 14
            v_if (exponent > 110 || exponent < -110) {
                one = 0.f;
                more = ALARM;
            }
            v_endif;
#pragma GCC unroll 3
            for (uint32_t t = 1; t <= n; ++t) {
                vFloat a = load(32*t+at(0, 0)), b = load(32*t+at(0, 1)), c = load(32*t+at(0, 2)), d = load(32*t+at(0, 3));
                a = a*one+more, b = b*one+more, c = c*one+more, d = d*one+more;
                store(32*t+at(0, 0), a), store(32*t+at(0, 1), b), store(32*t+at(0, 2), c), store(32*t+at(0, 3), d);
            }
            sfpi::dst_reg += 2;
        }
        for (uint32_t i = 0; i < 4; ++i) sfpi::dst_reg += 2;            // the odd faces
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

// ---- for some rows and the keys that are there --------------------------------------------------------------------------------------
// p[rows][n] = e^(q[row..row+rows) k'), of so many inputs. hidden: columns of tile `tile` of these keys that have no key.
inline void weights(uint32_t row, uint32_t rows, uint32_t n, uint32_t tile, uint32_t hidden, uint32_t inputs) {
    product::begin<SCORES, abreast>(cb_q, cb_k, true, 1, deep);
    pack_reconfig_data_format(cb_p);
    pack_reconfig_l1_acc(0);
    for (uint32_t r = 0; r < rows; ++r) {
        cb_reserve_back(cb_p, keys);
        for (uint32_t c = 0; c < n; c += abreast) {
            tile_regs_acquire();
            product::add<SCORES, abreast>(cb_q, cb_k, (row+r)*deep, c*deep, inputs);
            tile_regs_commit();
            tile_regs_wait();
            PACK((exp_pack(cb_p, c, tile-c, hidden)));
            tile_regs_release();
        }
        cb_push_back(cb_p, keys);
    }
    if (rows < together) {                          // the buffer goes round as a whole
        cb_reserve_back(cb_p, (together-rows)*keys);
        cb_push_back(cb_p, (together-rows)*keys);
    }
}

// sums[row..row+rows)[from..from+columns) += p[rows][n] v
template <uint32_t from, uint32_t columns>
inline void values(uint32_t row, uint32_t rows, uint32_t n) {
    product::begin<VALUES, columns>(cb_p, cb_v, false, wide);
    for (uint32_t r = 0; r < rows; ++r) {
        cb_wait_front(cb_p, (r+1)*keys);
        tile_regs_acquire();
        product::add<VALUES, columns>(cb_p, cb_v, r*keys, from, n);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < columns; ++j) pack_tile<true>(j, cb_sums, (row+r)*wide+from+j);
        tile_regs_release();
    }
}

// What the packer has written so far is there for the unpacker.
inline void settled() {
    cb_reserve_back(cb_summed, 1);
    cb_push_back(cb_summed, 1);
    cb_wait_front(cb_summed, 1);
    cb_pop_front(cb_summed, 1);
}

// -c of these rows behind their queries. base: the first row of the buffer that is in use
inline void lifted(uint32_t base, uint32_t row, uint32_t rows) {
    settled();
    pack_reconfig_l1_acc(0);
    pack_reconfig_data_format(cb_q);
    reconfig_data_format_srca(cb_v, cb_sums);
    copy_init(cb_sums);
    for (uint32_t r = row; r < row+rows; ++r) {
        tile_regs_acquire();
        copy_tile(cb_sums, r*wide+wide-1, 0);
        tile_regs_commit();
        tile_regs_wait();
        PACK((lift()));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        pack_tile<true>(0, cb_q, (base+r)*deep+head);
        tile_regs_release();
    }
    reconfig_data_format_srca(cb_sums, cb_v);
    settled();
}

// Tiles c..c+n-1 of a row, whose tiles in cb_sums begin at `from`
template <uint32_t n>
inline void finish(uint32_t from, uint32_t c) {
    tile_regs_acquire();
    copy_tile(cb_sums, from+wide-1, 0);
    for (uint32_t i = 0; i < n; ++i) copy_tile(cb_sums, from+c+i, 1+i);
    tile_regs_commit();
    cb_reserve_back(cb_out, n);
    tile_regs_wait();
    PACK((divide<n>()));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t i = 0; i < n; ++i) pack_tile(1+i, cb_out);
    tile_regs_release();
    cb_push_back(cb_out, n);
}

// rows x head tiles of cb_out
inline void finish_rows(uint32_t row, uint32_t rows) {
    settled();
    pack_reconfig_l1_acc(0);
    pack_reconfig_data_format(cb_out);
    reconfig_data_format_srca(cb_v, cb_sums);
    copy_init(cb_sums);
    for (uint32_t r = row; r < row+rows; ++r) {
        for (uint32_t c = 0; c+3 <= head; c += 3) finish<3>(r*wide, c);
        if constexpr (head%3) finish<head%3>(r*wide, head/3*3);
    }
    reconfig_data_format_srca(cb_sums, cb_v);
}
}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_q, cb_k, cb_p);
    PACK((exp_start()));
    uint32_t base = 0;
    for (;;) {
        cb_wait_front(cb_job, 1);
        const uint32_t a = read_tile_value(cb_job, 0, 0), b = read_tile_value(cb_job, 0, 1);
        const uint32_t first = a & 0xff, rows = a >> 8 & 0xff, n = a >> 16 & 0xff, step = a >> 24;          // tiles of queries in their buffer, of keys
        const uint32_t tile = b & 0xff, hidden = b >> 8 & 0xff;                                             // of these one without keys in so many columns
        const uint32_t unused = b >> 16 & 0xff, done = b >> 24;                                             // queries that go before and behind it
        cb_pop_front(cb_job, 1);
        if (!rows) return;
        const bool begins = step & 1, ends = step & 2, coarse = NN_CAREFUL && step & 4;                    // with these keys; the first time
        if (unused) {
            cb_wait_front(cb_q, unused*deep);
            cb_pop_front(cb_q, unused*deep);
            base = 0;
        }
        if constexpr (NN_CAREFUL) { PACK((exp_of(coarse ? COARSE : 1.f))); }
        cb_wait_front(cb_k, keys*deep);
        for (uint32_t row = first; row < first+rows; row += together) {
            const uint32_t left = first+rows-row, some = left < together ? left : together;
            if (begins) cb_wait_front(cb_q, (row+some)*deep);
            weights(row, some, n, tile, hidden, coarse ? head : deep);       // the first time there is no c yet
            if (row == first) cb_wait_front(cb_v, keys*wide);
            pack_reconfig_data_format(cb_sums);
            pack_reconfig_l1_acc(!begins);
            if (coarse) {
                values<wide-1, 1>(row, some, n);                    // only the sums
            } else if constexpr (wide > 4) {                        // as many as DST has room for
                values<0, 3>(row, some, n);
                values<3, wide-3>(row, some, n);
            } else {
                values<0, wide>(row, some, n);
            }
            cb_wait_front(cb_p, together*keys);
            cb_pop_front(cb_p, together*keys);
            if (ends && coarse) lifted(base, row, some);
            else if (ends) finish_rows(row, some);
        }
        cb_pop_front(cb_k, keys*deep);
        cb_pop_front(cb_v, keys*wide);
        if (done) {
            cb_pop_front(cb_q, done*deep);
            base = base+done == most ? 0 : base+done;
        }
    }
}
