#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_attn_long.hpp"
#include "nn_fast_powers.hpp"
#include "nn_mark.hpp"
#include "nn_products.hpp"
#define NN_PACK_COMPUTES
#include "nn_rotary.hpp"
#include "nn_sigmoid.hpp"

// Attention of a chunk: the arithmetic (nn_attn_long.hpp says who does what). DST has two halves of four tiles in FP32. While the FPU multiplies in
// one, the thread that packs makes weights of the scores in the other. It alone uses the SFPU.
//
// All that the FPU gets is in BFP8, so nothing has to be set up between scores and values (nn_products.hpp). NN_LOOSE_KEYS, NN_LOOSE_VALUES: without
// the lower bits of keys, of values.
// Common arguments: the table of the chunk, what a score is multiplied with to be the logarithm of a weight to base 2, the eps of the norm.
using namespace long_run;

namespace {
inline float number(uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(i)); }

// The packer can add up the weights when it writes them. If the FPU does nothing twice, that would take too long: then it adds them itself.
constexpr bool adds = NN_LOOSE_KEYS && NN_LOOSE_VALUES;

nn::Span to_prepare, for_queries, for_batches, for_weights, to_finish;          // how long the threads were busy with that, or waited for it

// A unit in a batch: the tiles that it sees there, and where in it are its own rows, and the ones that are cut as they are a window away
struct Look {
    uint32_t batch, unit, from, to;
    int32_t own, oldest;
    bool fresh;                                             // the first batch of the unit
};
}  // namespace

#ifdef TRISC_UNPACK
namespace {
uint32_t batches;                                           // where place 0 of the batches is

inline uint32_t tile_of_batch(uint32_t j, uint32_t i) {
    return batches-1+(j%places*8*batch+i)*get_local_cb_interface(cb_old).fifo_page_size;
}

// SrcA and SrcB get the tiles from `first` on in pairs, the last one of an odd number with zeros. The unpackers find the next ones themselves: this
// processor would take longer for an address than the FPU for a sum.
constexpr uint32_t gpr_two = 14;                            // the size of two tiles
template <uint32_t at_a, uint32_t at_b>
inline void walk(uint32_t count) {
    for (uint32_t i = 0; i < count; i += 2) {
        TTI_WRCFG(p_gpr_unpack::TMP0, 0, at_a);
        TTI_WRCFG(p_gpr_unpack::TMP1, 0, at_b);
        TTI_NOP;
        TTI_UNPACR(SrcA, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        if (i+1 < count) TTI_UNPACR(SrcB, 0, 0, 0, 0, 1, 1, p_unpacr::RAREFYB_DISABLE, 0, 0, 0, 0, 1);
        else TTI_UNPACR_NOP(SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, p_unpacr_nop::CLR_SRC_0, p_unpacr_nop::UNP_ZEROSRC);
        TTI_ADDDMAREG(0, p_gpr_unpack::TMP0, p_gpr_unpack::TMP0, gpr_two);
        TTI_ADDDMAREG(0, p_gpr_unpack::TMP1, p_gpr_unpack::TMP1, gpr_two);
        TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    }
}
inline void set_gpr(uint32_t gpr, uint32_t value) {
    TT_SETDMAREG(0, LOWER_HALFWORD(value), 0, LO_16(gpr));
    TT_SETDMAREG(0, UPPER_HALFWORD(value), 0, HI_16(gpr));
}
inline void pairs(uint32_t cb, uint32_t first, uint32_t count) {
    wait_for_next_context(2);
    semaphore_post(semaphore::UNPACK_SYNC);
    set_gpr(p_gpr_unpack::TMP0, products::tile(cb, first));
    set_gpr(p_gpr_unpack::TMP1, products::tile(cb, first+1));
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::THCON);
    if (unp_cfg_context == 0) walk<THCON_SEC0_REG3_Base_address_ADDR32, THCON_SEC1_REG3_Base_address_ADDR32>(count);
    else walk<THCON_SEC0_REG3_Base_cntx1_address_ADDR32, THCON_SEC1_REG3_Base_cntx1_address_ADDR32>(count);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
}
}  // namespace
#endif

#ifdef TRISC_MATH
namespace {
// DST tile 0 += the sums of so many pairs of tiles
inline void add(uint32_t count) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    for (uint32_t i = 0; i < count; ++i) {
#pragma GCC unroll 7
        for (uint32_t r = 0; r < 7; ++r) TTI_ELWADD(p_setrwc::CLR_NONE, 1, 0, ADDR_MOD_5, 0);
        TTI_ELWADD(p_setrwc::CLR_AB, 1, 0, ADDR_MOD_3, 0);
    }
}

}  // namespace
#endif

#ifdef TRISC_PACK
namespace {
using sfpi::vFloat, sfpi::vInt, line::at, line::base, line::load, line::store;

// DST tile t has the weights of 32 rows for the positions of 32 rows. Zeros for the positions behind the row's own (behind), or for all others.
template <bool behind>
inline void hide(uint32_t t) {
    _llk_math_eltwise_sfpu_start_(t);
    const vInt diagonal = (sfpi::vConstTileId & 14)-sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) >> 4);        // column - row
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const int after = 4*int(g)-16*int(k/2)-int(k%2);
            if constexpr (behind) {
                v_if (diagonal > after) { store(at(0, g, k), 0.f); }
                v_endif;
            } else {
                v_if (diagonal <= after) { store(at(0, g, k), 0.f); }
                v_endif;
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
    fast_powers::record<false>();
}

// DST tiles 0..n-1: every number becomes the sum of its row.
inline void add_up(uint32_t n) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t t = 0; t < n; ++t)
#pragma GCC unroll 1
        for (uint32_t g = 0; g < line::groups; ++g) {
            base(at(t, g, 0));
            vFloat sum = load(at(0, 0, 0))+load(at(0, 0, 1));
            sum += load(at(0, 0, 2))+load(at(0, 0, 3));
            sum = line::sum_row(sum);
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(at(0, 0, k), sum);
        }
    _llk_math_eltwise_sfpu_done_();
}

// DST tile 0: sums of values, 1: that of the weights of the row, 2: gates. Tile 0: mean values times the sigmoids of the gates, V/(W+W 2^(-1.44 gate)).
// The power is that of fast_powers::raise(), so a sigmoid is off by 1 % in the mean square, and the inverse has seven bits. In a model of all formats that
// is nothing beside what the products leave out: 4.67 % become 4.78 %.
inline void divide_init() {
    fast_powers::constants<false>(-1.4426950f);
    sfpi::vConstFloatPrgm2 = 64000.f;                       // of 2^123: a larger power could be no number
}
inline void divide() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < line::groups; ++g) {
        base(at(0, g, 0));
        const vFloat sum = load(at(1, 0, 0));
#pragma GCC unroll 2
        for (uint32_t k = 0; k < 4; k += 2) {
            vFloat x = load(at(2, 0, k)), y = load(at(2, 0, k+1));
            x = x*sfpi::vConstFloatPrgm0+sfpi::vConstFloatPrgm1;
            y = y*sfpi::vConstFloatPrgm0+sfpi::vConstFloatPrgm1;
            x = sfpi::min(x, vFloat(sfpi::vConstFloatPrgm2));
            y = sfpi::min(y, vFloat(sfpi::vConstFloatPrgm2));
            x = sfpi::max(x, 0.f);                          // the SFPU would round -5 to 5
            y = sfpi::max(y, 0.f);
            x = sfpi::as<vFloat>(sfpi::as<sfpi::vUInt>(sfpi::convert<sfpi::vUInt16>(x, sfpi::RoundMode::Nearest)) << 15);
            y = sfpi::as<vFloat>(sfpi::as<sfpi::vUInt>(sfpi::convert<sfpi::vUInt16>(y, sfpi::RoundMode::Nearest)) << 15);
            x = x*sum+sum;
            y = y*sum+sum;
            x = sfpi::approx_recip(x);
            y = sfpi::approx_recip(y);
            x = load(at(0, 0, k))*x;
            y = load(at(0, 0, k+1))*y;
            store(at(0, 0, k), x);
            store(at(0, 0, k+1), y);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tiles 0 and 1: numbers of queries, and those that are a pair with them. 2 and 3: cos and sin of the angles by which they turn.
inline void turn() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < line::groups; ++g) {
        base(at(0, g, 0));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat x = load(at(0, 0, k)), y = load(at(1, 0, k)), a = load(at(2, 0, k)), b = load(at(3, 0, k));
            vFloat z = y*b;
            z = x*a-z;
            store(at(0, 0, k), z);
            z = y*a;
            z = x*b+z;
            store(at(1, 0, k), z);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// Tile t of DST becomes tile i of a buffer. pack_tile() has a macro for that, which is set up for four tiles here.
inline void pack_one(uint32_t t, uint32_t cb, uint32_t i) {
    set_dst_write_addr<false>(t);
    program_packer_destination(get_output_tile_address<true>(cb, i));
#pragma GCC unroll 16
    for (uint32_t r = 0; r < 16; ++r) {                     // four rows of 16 numbers at a time. At the end of a face, and of the tile, the counters go on
        if (r == 15) TTI_PACR(p_pacr::CFG_CTXT_0, 0, 0, ADDR_MOD_1, 0, 0, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
        else if (r%4 == 3) TTI_PACR(p_pacr::CFG_CTXT_0, 0, 0, ADDR_MOD_2, 0, 0, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
        else TTI_PACR(p_pacr::CFG_CTXT_0, 0, 0, ADDR_MOD_0, 0, 0, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
}
// All four tiles of DST, to the tiles i.. of a buffer in FP32: tiles in BFP8 have their exponents in front, and cannot be written in one go.
inline void pack_four(uint32_t cb, uint32_t i) { _llk_pack_<DST_SYNC_MODE, DST_ACCUM_MODE>(0, get_output_tile_address<true>(cb, i)); }
}  // namespace
#endif

namespace {
// The state for the products, at the start and behind what else uses the FPU
inline void begin() {
    products::begin(cb_query, cb_old);
    if (!adds) return;
    UNPACK((set_gpr(gpr_two, 2*get_local_cb_interface(cb_weight).fifo_page_size)));
    // Without a second phase of the products this one is free, for sums: eight rows at a time.
    MATH((addr_mod_t{.srca = {.incr = 8}, .srcb = {.incr = 8}, .dest = {.incr = 8}}.set(ADDR_MOD_5)));
}

// The weights of a unit for a batch go to L1, and their sum to the one of those before them.
void score(const Look& look) {
    UNPACK((products::turned(true)));
    MATH((products::turned(true)));
    cb_wait_front(cb_query, 4*look.unit+4);
    cb_reserve_back(cb_weight, batch);
    [[maybe_unused]] bool fresh = look.fresh;
    if (adds) PACK((products::packer(DataFormat::Bfp8_b, false)));
    for (uint32_t b = look.from/together*together; b < look.to; b += together) {
        tile_regs_acquire();
        UNPACK(({ for (uint32_t k = 0; k < 4; ++k) products::left_times_right(products::tile(cb_query, 4*look.unit+k), tile_of_batch(look.batch, b+k*batch)); }));
        MATH((products::multiply<!NN_LOOSE_KEYS>(4)));
        tile_regs_commit();
        tile_regs_wait();
        const uint32_t from = b < look.from ? look.from-b : 0, to = look.to-b < together ? look.to-b : together;
        PACK((fast_powers::raise(from, to-from)));
        if (look.own >= int32_t(b+from) && look.own < int32_t(b+to)) PACK((hide<true>(look.own-b)));
        if (look.oldest >= int32_t(b+from) && look.oldest < int32_t(b+to)) PACK((hide<false>(look.oldest-b)));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        if (!adds) PACK((products::packer(DataFormat::Bfp8_b, false)));
        for (uint32_t t = from; t < to; ++t) PACK((pack_one(t, cb_weight, b+t)));
        if (!adds) {
            PACK((products::packer(DataFormat::Float32, !fresh)));
            for (uint32_t t = from; t < to; ++t) {
                PACK((pack_one(t, cb_sum, sums*look.unit+4)));
                if (fresh) PACK((products::packer(DataFormat::Float32, true)));
                fresh = false;
            }
        }
        tile_regs_release();
    }
    cb_push_back(cb_weight, batch);
}

// Weights x values, and the sum of the weights
void gather(const Look& look) {
    const uint32_t count = look.to-look.from;
    for_weights.begin();
    cb_wait_front(cb_weight, batch);
    for_weights.end();
    UNPACK((products::turned(false)));
    MATH((products::turned(false)));
    tile_regs_acquire();
    UNPACK(({ for (uint32_t t = look.from; t < look.to; ++t) products::left_times_right(products::tile(cb_weight, t), tile_of_batch(look.batch, 4*batch+4*t)); }));
    MATH((products::multiply<!NN_LOOSE_VALUES>(count)));
    tile_regs_commit();
    tile_regs_wait();
    PACK((products::packer(DataFormat::Float32, !look.fresh)));
    PACK((pack_four(cb_sum, sums*look.unit)));
    tile_regs_release();
    if (adds) {
        tile_regs_acquire();
        UNPACK((pairs(cb_weight, look.from, count)));
        MATH((add(up(count, 2))));
        tile_regs_commit();
        tile_regs_wait();
        PACK((pack_one(0, cb_sum, sums*look.unit+4)));
        tile_regs_release();
    }
    cb_pop_front(cb_weight, batch);
}

// ---- before and behind them --------------------------------------------------------------------------------------------------------
uint32_t copied = ~0u;                                      // the buffer that copies to DST come from
inline void copy(uint32_t cb, uint32_t from, uint32_t to) {
    if (cb != copied) {
        reconfig_data_format_srca(cb);
        copy_init(cb);
        copied = cb;
    }
    copy_tile(cb, from, to);
}

inline void again() {                                       // products
    PACK((fast_powers::constants<false>(number(1))));
    PACK((fast_powers::record<false>()));
    reconfig_data_format_srca(cb_old);
    begin();
    copied = ~0u;
}

// Queries of a unit get their norm, from the projections to cb_normed, or to cb_query if they do not turn.
void norm() {
    constexpr uint32_t to = turns ? cb_normed : cb_query;
    for_queries.begin();
    cb_wait_front(cb_x, 4);
    for_queries.end();
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; ++t) copy(cb_x, t, t);
    tile_regs_commit();
    cb_pop_front(cb_x, 4);
    cb_reserve_back(to, 4);
    tile_regs_wait();
    PACK((rotary::prepare<true, rotary::By::nothing>(line::groups, 1.f, number(2))));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    PACK((products::packer(turns ? DataFormat::Float32 : DataFormat::Bfp8_b, false)));
    for (uint32_t t = 0; t < 4; ++t) PACK((pack_one(t, to, t)));
    tile_regs_release();
    cb_push_back(to, 4);
}

// They turn by their positions, from there to cb_query. The angles stay for the next unit, if it has the same rows.
void turn_unit(bool stay) {
    cb_wait_front(cb_normed, 4);
    cb_wait_front(cb_turn, 4);
    cb_reserve_back(cb_query, 4);
    for (uint32_t h = 0; h < 2; ++h) {
        tile_regs_acquire();
        for (uint32_t half = 0; half < 2; ++half) copy(cb_normed, 2*half+h, half);
        for (uint32_t sin = 0; sin < 2; ++sin) copy_tile(cb_turn, 2*sin+h, 2+sin);          // in the same format
        tile_regs_commit();
        tile_regs_wait();
        PACK((turn()));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        PACK((products::packer(DataFormat::Bfp8_b, false)));
        for (uint32_t half = 0; half < 2; ++half) PACK((pack_one(half, cb_query, 2*half+h)));
        tile_regs_release();
    }
    cb_pop_front(cb_normed, 4);
    if (!stay) cb_pop_front(cb_turn, 4);
    cb_push_back(cb_query, 4);
}

// The queries of so many units from `first` on. While one turns the next one has its norm already, so that no thread waits for the other.
void prepare(const Units& units, uint32_t first, uint32_t some) {
    PACK((line::roots()));
    for (uint32_t normed = 0, turned = 0; normed < some || turned < some;) {
        if (!turns || (normed < some && normed < turned+2)) {
            norm();
            ++normed;
            turned += !turns;
        } else {
            ++turned;
            turn_unit(units.again(first+turned));
        }
    }
    again();
}

// The unpackers go on when the packer has written everything.
inline void settle() {
    cb_reserve_back(cb_ready, 1);
    cb_push_back(cb_ready, 1);
    cb_wait_front(cb_ready, 1);
    cb_pop_front(cb_ready, 1);
}

// So many other workers have seen some batches of unit 0, and send their sums.
void take(uint32_t shares) {
    cb_wait_front(cb_shares, sums*(ways_most-1));
    PACK((products::packer(DataFormat::Float32, true)));
    for (uint32_t i = 0; i < shares; ++i)
        for (uint32_t t = 0; t < sums; t += 4) {
            tile_regs_acquire();
            for (uint32_t k = t; k < sums && k < t+4; ++k) copy(cb_shares, sums*i+k, k-t);
            tile_regs_commit();
            tile_regs_wait();
            if (t == 0) PACK((pack_four(cb_sum, 0)));
            else PACK((pack_one(0, cb_sum, 4)));
            tile_regs_release();
        }
}

// These units have seen their last batch.
void finish(uint32_t first, uint32_t end) {
    settle();
    PACK((products::packer(DataFormat::Float32, false)));
    for (uint32_t u = first; u < end; u += 4) {
        const uint32_t n = end-u < 4 ? end-u : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) copy(cb_sum, sums*(u+i)+4, i);
        tile_regs_commit();
        tile_regs_wait();
        PACK((add_up(n)));
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t i = 0; i < n; ++i) PACK((pack_one(i, cb_sum, sums*(u+i)+4)));
        tile_regs_release();
    }
    settle();
    PACK((divide_init()));
    PACK((products::packer(DataFormat::Bfp8_b, false)));
    for (uint32_t u = first; u < end; ++u) {
        cb_wait_front(cb_gate, 4);
        cb_reserve_back(cb_out, 4);
        for (uint32_t t = 0; t < 4; ++t) {
            tile_regs_acquire();
            if (t%2) copy(cb_gate, t, 2);                   // so that the format changes only once
            copy(cb_sum, sums*u+t, 0);
            copy(cb_sum, sums*u+4, 1);
            if (!(t%2)) copy(cb_gate, t, 2);
            tile_regs_commit();
            tile_regs_wait();
            PACK((divide()));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            PACK((pack_one(0, cb_out, t)));
            tile_regs_release();
        }
        cb_pop_front(cb_gate, 4);
        cb_push_back(cb_out, 4);
    }
    again();
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const Chunk c(get_common_arg_val<uint32_t>(0));
    const uint32_t me = NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(), core = me%part;
    if (me >= kv*part || !core) return;
    const Units units(core-1, c);
    if (!units.count) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_query, cb_old, cb_weight);
    pack_reconfig_data_format(cb_weight, cb_sum);           // from here on packer() changes no more than it has to
    PACK((llk_pack_init<PackMode::Default, false, true, true>(cb_sum, 4)));
    PACK((fast_powers::start<false>()));
    UNPACK((batches = get_local_cb_interface(cb_old).fifo_rd_ptr));
    cb_reserve_back(cb_sum, sums*units.count);

    // The weights of a unit are on their way to L1 while those of the next one are made. So its values have to wait for them, also over the end of a
    // batch, if no unit is through with it: then the batch stays until the next one is there.
    Look last;
    bool open = false, kept = false;                        // the last one waits for its values. So does the batch before this one
    // The last batch of a unit, or of what this worker does for it
    auto end = [&](uint32_t u) {
        const uint32_t t = units.row(u), last = c.own(t)/batch;
        return u || !units.guest() ? last : last-(last-c.first(t)/batch+units.ways-units.turn)%units.ways;
    };
    for (uint32_t j = 0, done = 0, ready = 0; j < c.batches; ++j) {
        uint32_t some = 0;                                  // units that begin here. While they get their queries the batch comes
        while (ready+some < units.count && c.first(units.row(ready+some)) < batch*(j+1)) ++some;
        to_prepare.begin();
        if (some) prepare(units, ready, some);
        to_prepare.end();
        ready += some;
        for_batches.begin();
        cb_wait_front(cb_old, 8*batch*(1+kept));
        for_batches.end();
        if (j == 0) nn::mark(1);
        bool any = false;
        for (uint32_t u = done; u < units.count; ++u) {
            const uint32_t t = units.row(u), first = c.first(t), own = c.own(t), begin = batch*j;
            if (own < begin || first >= begin+batch || !units.sees(u, j-first/batch)) continue;
            const Look look = {j, u, first < begin ? 0 : first-begin, own-begin < batch ? own-begin+1 : batch, int32_t(own-begin),
                               c.cut(t) ? int32_t(first-begin) : -1, j-first/batch == (u ? 0 : units.turn)};
            score(look);
            if (open) gather(last);
            if (kept) cb_pop_front(cb_old, 8*batch);
            last = look;
            open = any = true;
            kept = false;
        }
        if (any && j+1 < c.batches && end(done) != j) {
            kept = true;
            continue;
        }
        if (open) gather(last);
        cb_pop_front(cb_old, 8*batch*(1+kept));
        open = kept = false;
        uint32_t through = done;
        while (through < units.count && end(through) == j) ++through;
        if (through == done) continue;
        to_finish.begin();
        if (!done && units.guest()) {
            cb_reserve_back(cb_share, 1);
            cb_push_back(cb_share, 1);
            ++done;
        } else if (!done && units.ways > 1) take(units.ways-1);
        if (done < through) finish(done, through);
        done = through;
        to_finish.end();
    }
    nn::mark(2);
    nn::mark(3, to_prepare);
    nn::mark(4, for_queries);
    nn::mark(5, for_batches);
    nn::mark(6, for_weights);
    nn::mark(7, to_finish);
}
