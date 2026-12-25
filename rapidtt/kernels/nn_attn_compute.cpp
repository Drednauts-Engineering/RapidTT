#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_attn.hpp"
#include "nn_fast_powers.hpp"
#include "nn_mark.hpp"
#include "nn_products.hpp"
#include "nn_rotary.hpp"
#include "nn_sigmoid.hpp"
#include <type_traits>

// Attention of a step: the arithmetic (nn_attn.hpp says who does what). DST has eight tiles in FP32, and the SFPU works for the thread that computes. Only
// the members have it in two halves: while the FPU multiplies in one, the thread that packs makes weights of the scores in the other, with the SFPU.
// Common arguments: the table of the rows, the window, whether queries and keys turn, the factor of the queries, the eps of the norms.
using namespace attn;

#ifdef TRISC_MATH
namespace {
using namespace line;
using namespace powers_of_two;

// DST tiles 0..tiles-1: the gates
inline void open(uint32_t groups, uint32_t tiles) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g)
#pragma GCC unroll 1
        for (uint32_t t = 0; t < tiles; ++t) {
            base(at(t, g, 0));
#pragma GCC unroll 2
            for (uint32_t k = 0; k < 4; k += 2) {
                vFloat x = load(at(0, 0, k)), y = load(at(0, 0, k+1));
                sigmoids(x, y);
                store(at(0, 0, k), x);
                store(at(0, 0, k+1), y);
            }
        }
    _llk_math_eltwise_sfpu_done_();
}

// DST tiles 0..tiles-1: sums of values. The next one: of weights, all of its columns together. Mean values.
template <uint32_t tiles>
inline void divide(uint32_t groups) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        base(at(0, g, 0));
        const vFloat sum = sum_row(load(at(tiles, 0, 0))+load(at(tiles, 0, 1))+(load(at(tiles, 0, 2))+load(at(tiles, 0, 3))));
        vFloat inverse = sfpi::approx_recip(sum);
#pragma GCC unroll 2
        for (uint32_t i = 0; i < 2; ++i) inverse = inverse*(2.f-sum*inverse);
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 4*tiles; ++i) {
            const uint32_t to = at(i/4, 0, i%4);
            store(to, load(to)*inverse);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST tiles 0..tiles-1, times as many behind them
template <uint32_t tiles>
inline void times(uint32_t groups) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        base(at(0, g, 0));
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 4*tiles; ++i) {
            const uint32_t to = at(i/4, 0, i%4);
            store(to, load(to)*load(32*tiles+to));
        }
    }
    _llk_math_eltwise_sfpu_done_();
}

template <class F>
inline void of_width(uint32_t tiles, F f) {
    if (tiles == 1) f(std::integral_constant<uint32_t, 1>());
    else if (tiles == 2) f(std::integral_constant<uint32_t, 2>());
    else f(std::integral_constant<uint32_t, 4>());
}
}  // namespace
#endif

#ifdef TRISC_PACK
namespace {
using sfpi::vFloat, sfpi::vInt;

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// Zeros in the lanes of x whose columns, `first`+0, 2.. 14, are before `limit`, or in the others. y has the next columns. moves: for every row of the
// four the limit is one further.
template <bool before, bool moves>
sfpi_inline void hide(vFloat& x, vFloat& y, int32_t first, int32_t limit) {
    vInt column = (sfpi::vConstTileId & 14)+first;
    if constexpr (moves) column = column-sfpi::as<vInt>(sfpi::as<sfpi::vUInt>(sfpi::vConstTileId) >> 4);
    if constexpr (before) {
        v_if (column < limit) { x = 0.f; }
        v_endif;
        v_if (column < limit-1) { y = 0.f; }
        v_endif;
    } else {
        v_if (column >= limit) { x = 0.f; }
        v_endif;
        v_if (column >= limit-1) { y = 0.f; }
        v_endif;
    }
}

// DST tiles 0..n-1: scores in bits, 32 positions each, of `groups` times four stacked rows. They become weights, 0 for what the row does not see. A
// row r sees the columns from lowest+r on, counted from the first tile, and those before highest, or highest+r if it grows. A head has `places` for
// its rows.
inline void weigh(uint32_t n, uint32_t groups, uint32_t places, int32_t lowest, int32_t highest, bool grows) {
    if (groups > 4) fast_powers::raise_fine(0, 32*n);
    else for (uint32_t t = 0; t < n; ++t) fast_powers::raise_fine(t, 16);
    if (lowest+int32_t(places) <= 1 && highest >= int32_t(32*n)) return;            // every row sees all of them
    const bool four = places > 1;                           // in a group there are four rows of a head, not one of each of four heads
    bool cut = false;
    for (uint32_t t = 0; t < n; ++t) {
        for (uint32_t g = 0; g < groups; ++g) {
            const int32_t r = 4*g & (places-1), low = lowest+r-int32_t(32*t), high = highest+(grows ? r : 0)-int32_t(32*t);
            const bool cut_low = low+3*four > 0, cut_high = high < 32;
            if (!cut_low && !cut_high) continue;
            cut = true;
            for (uint32_t right = 0; right < 2; ++right) {
                TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base()+64*t+32*(g/4)+16*right+4*(g%4));
                TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
                vFloat x = load(0), y = load(1);
                if (cut_low) four ? hide<true, true>(x, y, 16*right, low) : hide<true, false>(x, y, 16*right, low);
                if (cut_high) four && grows ? hide<false, true>(x, y, 16*right, high) : hide<false, false>(x, y, 16*right, high);
                store(0, x);
                store(1, y);
            }
        }
    }
    if (cut) {
        math::clear_dst_reg_addr();
        fast_powers::record<true>();
    }
}
}  // namespace
#endif

namespace {
inline float number(uint32_t i) { return __builtin_bit_cast(float, get_common_arg_val<uint32_t>(i)); }

inline void copy_from(uint32_t cb, uint32_t first, uint32_t n, uint32_t dst) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t t = 0; t < n; ++t) copy_tile(cb, first+t, dst+t);
}

inline void pack_to(uint32_t cb, uint32_t first, uint32_t n, uint32_t dst = 0) {
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < n; ++t) pack_tile<true>(dst+t, cb, first+t);
}

// The DST tiles from dst on are the next n of a buffer.
inline void push(uint32_t cb, uint32_t n, uint32_t dst = 0) {
    cb_reserve_back(cb, n);
    tile_regs_wait();
    pack_to(cb, 0, n, dst);
    cb_push_back(cb, n);
}

// Four tiles of queries or keys, normed, and in a block their numbers times the factors
inline void norm(uint32_t cb, uint32_t first, uint32_t groups, float scale) {
    tile_regs_acquire();
    copy_from(cb, first, 4, 0);
    copy_from(cb_factors, 0, 4, 4);
    MATH((rotary::prepare<true, rotary::By::factors>(groups, scale, number(4))));
    tile_regs_commit();
    push(cb_normed, 4);
    tile_regs_release();
    cb_wait_front(cb_normed, 4);
}

// The same for the tiles in DST if this is no block. Then they turn by the angles in the tiles 4..7, if this layer has any.
#ifdef TRISC_MATH
inline void finish_rows(uint32_t groups, bool turned, float scale) {
    if (turned) rotary::prepare<!block, rotary::By::angles>(groups, scale, number(4));
    else if (!block) rotary::prepare<!block, rotary::By::nothing>(groups, scale, number(4));
}
#endif

// The lead: keys and values of the new rows
void lead(const Run& run, bool turned) {
    cb_wait_front(cb_k, 4*kv);
    cb_wait_front(cb_v, 4*kv);
    if (turned) cb_wait_front(cb_turn, 4);
    nn::mark(1);
    cb_reserve_back(cb_new, 8*kv);
    for (uint32_t v = 0; v < kv; ++v) {
        const uint32_t groups = up(run.rows, 4);
        if (block) norm(cb_k, 4*v, groups, 1.f);
        tile_regs_acquire();
        copy_from(block ? cb_normed : cb_k, block ? 0 : 4*v, 4, 0);
        if (turned) copy_from(cb_turn, 0, 4, 4);
        MATH((finish_rows(groups, turned, 1.f)));
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_new, 8*v, 4);
        tile_regs_release();
        if (block) cb_pop_front(cb_normed, 4);
        tile_regs_acquire();
        copy_from(cb_v, 4*v, 4, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(cb_new, 8*v+4, 4);
        tile_regs_release();
    }
    cb_push_back(cb_new, 8*kv);
    nn::mark(2);
}

// A home: its queries
void prepare(const Run& run, const Homes& homes, uint32_t core, bool turned) {
    const uint32_t mine = homes.of(core);
    if (turned) cb_wait_front(cb_turn, 4);
    cb_wait_front(cb_q, 4*mine);
    nn::mark(1);
    for (uint32_t i = 0, n = core-1; i < mine; ++i, n += homes.count) {
        const uint32_t groups = homes.stack.groups(n%homes.tall);
        if (block) norm(cb_q, 4*i, groups, number(3));
        tile_regs_acquire();
        copy_from(block ? cb_normed : cb_q, block ? 0 : 4*i, 4, 0);
        if (turned) copy_from(cb_turn, 0, 4, 4);
        MATH((finish_rows(groups, turned, number(3))));
        tile_regs_commit();
        push(cb_turned, 4);
        tile_regs_release();
        if (block) cb_pop_front(cb_normed, 4);
    }
    nn::mark(2);
}

// An end: the gates of its results
void gates(const Homes& homes, const Ends& ends, uint32_t core) {
    const uint32_t tiles = ends.of(core)*ends.columns;
    cb_wait_front(cb_gate, tiles);
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    MATH((powers_init()));
    for (uint32_t t = 0; t < tiles; t += 4) {
        const uint32_t n = tiles-t < 4 ? tiles-t : 4;
        tile_regs_acquire();
        copy_from(cb_gate, t, n, 0);
        MATH((open(homes.stack.groups(0), n)));
        tile_regs_commit();
        push(cb_open, n);
        tile_regs_release();
    }
}

// What a stacked row of tiles finds in n rows of tiles of keys and values is added to its sums. The keys stand column by column, `stride` tiles in a
// column, the values row by row.
struct Look {
    uint32_t keys, values;                              // where they begin, for the thread that unpacks
    uint32_t stride, n;
    int32_t lowest, highest;                            // positions that row 0 of the run sees, from the first of these on
    bool grows;
};
// One whose weights are on their way to L1. Its values have to wait for them, and meanwhile the scores of the next one are made. last: nobody else needs
// its batch from the cache any more.
struct Open {
    Look at;
    uint32_t sums;
    bool last, once;                                    // once: the only one for these sums. Its values are packed as they will be sent.
    bool fresh;                                         // the first one for these sums
};

// In 16 bytes. All keys and values are in BFP8. The thread that multiplies has no buffers and needs no address
inline uint32_t bytes_of_old() {
#ifdef TRISC_MATH
    return 0;
#else
    return get_local_cb_interface(cb_old).fifo_page_size;
#endif
}

inline void score(const Stack& stack, uint32_t query, uint32_t sums, uint32_t row, const Look& at, bool fresh) {
    UNPACK((products::turned(true)));
    MATH((products::turned(true)));
    cb_reserve_back(cb_weight, batch);
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t k = 0; k < 4; ++k)
            products::left_times_right(products::tile(cb_query, query+k), at.keys+k*at.stride*bytes_of_old(), at.n);
    }));
    MATH((products::multiply<true>(4, at.n)));
    products::commit();
    tile_regs_wait();
    PACK((weigh(at.n, stack.groups(row), 1 << stack.log, at.lowest, at.highest, at.grows)));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    PACK((products::packer(DataFormat::Float16_b, false)));
    for (uint32_t t = 0; t < at.n; ++t) pack_tile<true>(t, cb_weight, t);
    PACK((products::packer(DataFormat::Float32, !fresh)));
    for (uint32_t t = 0; t < at.n; ++t) {
        pack_tile<true>(t, cb_sum, sums+4);
        if (fresh && t == 0) PACK((products::packer(DataFormat::Float32, true)));
    }
    products::release();
    cb_push_back(cb_weight, batch);
}

inline void gather(const Open& o) {
    cb_wait_front(cb_weight, batch);
    UNPACK((products::turned(false)));
    MATH((products::turned(false)));
    tile_regs_acquire();
    UNPACK(({ for (uint32_t k = 0; k < o.at.n; ++k) products::left_times_right(products::tile(cb_weight, k), o.at.values+4*k*bytes_of_old()); }));
    MATH((products::multiply<true>(o.at.n)));
    products::commit();
    tile_regs_wait();
    PACK((products::packer(o.once ? DataFormat::Float16_b : DataFormat::Float32, !o.fresh)));
    for (uint32_t t = 0; t < 4; ++t) pack_tile<true>(t, o.once ? cb_part : cb_sum, o.sums+t);
    products::release();
    cb_pop_front(cb_weight, batch);
    if (o.last) cb_pop_front(cb_old, 8*batch);
}

// DST tiles 0..tiles-1 += parts of so many tiles of a buffer: number `first` and every step-th behind it, n of them. zero: a tile of zeros
inline void add_parts(uint32_t cb, uint32_t tiles, uint32_t first, uint32_t step, uint32_t n, uint32_t zero) {
    if (!n) return;
    reconfig_data_format(cb, cb);
    add_init(cb, cb, true);
    for (uint32_t i = 0; i < n; i += 2)
        for (uint32_t t = 0; t < tiles; ++t) add_tiles(cb, cb, tiles*(first+i*step)+t, i+1 < n ? tiles*(first+(i+1)*step)+t : zero, t);
}

void member(const Run& run, const Plan& p, const Part& me, uint32_t window) {
    const uint32_t numbers = p.numbers();
    const bool once = numbers <= 2 && up(me.to-me.from, batch)+me.newest == 1 && !me.more;
    cb_reserve_back(cb_sum, part_tiles*numbers);
    if (once) cb_reserve_back(cb_part, part_tiles*numbers);
    cb_wait_front(cb_query, 4*numbers);
    nn::mark(3);
    reconfig_data_format(cb_old, cb_query);                 // SrcA: keys and values. SrcB: queries, and weights, which have the same format
    pack_reconfig_data_format(cb_sum);
    products::halves<true>();
    products::begin(cb_query, cb_old);
    PACK((fast_powers::start<true>()));
    PACK((fast_powers::constants<true>(1.f)));
    PACK((fast_powers::record<true>()));

    Open open;
    bool any = false;
    [[maybe_unused]] uint32_t taken = 0;                    // batches from the cache: how many were there, and how many still are
    uint32_t kept = 0;
    auto close = [&] {
        gather(open);
        kept -= open.last;
    };
    auto look = [&](uint32_t h, const Look& at, bool fresh, bool old) {
        for (uint32_t s = 0; s < p.each; ++s) {
            const uint32_t number = h*p.each+s;
            score(p.stack, 4*number, part_tiles*number, me.row+s, at, fresh);
            if (any) close();
            open = {at, part_tiles*number, old && s+1 == p.each, once, fresh};
            any = true;
        }
    };
    for (uint32_t h = 0; h < p.every; ++h) {
        bool fresh = true;
        for (uint32_t t = me.from; t < me.to; t += batch, ++taken) {
            const uint32_t n = me.to-t < batch ? me.to-t : batch;
            uint32_t first = 0;
            UNPACK((first = get_local_cb_interface(cb_old).fifo_limit-get_local_cb_interface(cb_old).fifo_size-1+taken%room*8*batch*bytes_of_old()));
            cb_wait_front(cb_old, 8*batch*++kept);
            look(h, {first, first+4*batch*bytes_of_old(), batch, n, window ? int32_t(run.start+1-window-32*t) : -(1 << 20), int32_t(run.start-32*t),
                     false}, fresh, true);
            fresh = false;
        }
        if (me.newest) {
            cb_wait_front(cb_new, 8*kv);
            uint32_t first = 0;
            UNPACK((first = products::tile(cb_new, 8*h)));
            look(h, {first, first+4*bytes_of_old(), 1, 1, -(1 << 20), block ? int32_t(run.rows) : 1, !block}, fresh, false);
        }
    }
    if (any) close();
    PACK((products::packer(DataFormat::Float32, false)));
    PACK((fast_powers::end()));
    products::halves<false>();
    cb_push_back(cb_sum, part_tiles*numbers);
    nn::mark(4);
    cb_wait_front(cb_sum, part_tiles*numbers);
    if (me.more) cb_wait_front(cb_more, part_tiles*numbers_most+1);
    for (uint32_t i = 0; i < numbers; ++i) {
        tile_regs_acquire();
        if (once) {                                         // only the weights are left
            copy_from(cb_sum, part_tiles*i+4, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(cb_part, 4, 1);
            cb_push_back(cb_part, part_tiles);
            tile_regs_release();
            continue;
        }
        copy_from(cb_sum, part_tiles*i, part_tiles, 0);
        add_parts(cb_more, part_tiles, i, numbers, me.more, part_tiles*numbers_most);       // what it has got from others
        tile_regs_commit();
        push(cb_part, part_tiles);
        tile_regs_release();
    }
    nn::mark(5);
}

// An end: it adds up what the members have found.
void finish(const Plan& p, const Homes& homes, const Ends& ends, uint32_t core) {
    const uint32_t mine = ends.of(core), tiles = ends.columns;
    MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
    cb_wait_front(cb_parts, parts_most+1);
    if (gated) cb_wait_front(cb_open, tiles*mine);
    nn::mark(6);
    for (uint32_t i = 0; i < mine; ++i) {
        [[maybe_unused]] const uint32_t groups = homes.stack.groups(ends.stacked(ends.piece(core, i))%homes.tall);
        tile_regs_acquire();
        add_parts(cb_parts, tiles+1, i*p.first, 1, p.first, parts_most);
        MATH((of_width(tiles, [&](auto n) { divide<n>(groups); })));
        if (gated) {
            copy_from(cb_open, i*tiles, tiles, tiles);
            MATH((of_width(tiles, [&](auto n) { times<n>(groups); })));
        }
        tile_regs_commit();
        push(cb_out, tiles);
        tile_regs_release();
    }
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const Table table(get_common_arg_val<uint32_t>(0), most);
    const uint32_t window = get_common_arg_val<uint32_t>(1);
    const bool turned = get_common_arg_val<uint32_t>(2);
    invalidate_l1_cache();
    const uint32_t runs = table.runs();
    const Seat seat(NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(), runs);
    if (seat.run >= runs) return;
    const Run run = table.run(seat.run);
    const Homes homes(run.rows, across/runs*down);
    const Ends ends(homes, across/runs*down);
    const uint32_t core = seat.core;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_query, cb_old, cb_weight);
    if (!core || homes.of(core)) {
        rsqrt_tile_init();
        if (block) cb_wait_front(cb_factors, 4);
        if (!core) {
            lead(run, turned);
            return;
        }
        prepare(run, homes, core, turned);
    }
    if (gated && ends.of(core)) gates(homes, ends, core);
    const Plan plan(run, runs, window, ends);
    if (const Part me(plan, core); me.works) member(run, plan, me, window);
    if (ends.of(core)) finish(plan, homes, ends, core);
    nn::mark(9);
}
