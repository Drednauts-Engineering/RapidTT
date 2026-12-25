#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "internal/tt-1xx/cache.h"
#include "nn_experts.hpp"
#include "nn_mark.hpp"
#include "nn_experts_math.hpp"
#include "nn_bfp.hpp"
#include "nn_mxfp4.hpp"
#ifdef NN_SPARSE
#include "nn_experts_down.hpp"
#endif
#ifdef NN_FUSED
#include "nn_route.hpp"
#include "nn_route_math.hpp"
#include "nn_column_math.hpp"
#endif

namespace {
#ifdef NN_SPARSE
uint32_t ahead = 0;                                     // tiles in front of those that are counted: up is computed one unit ahead of down
#else
constexpr uint32_t ahead = 0;
#endif
ALWI void wait(uint32_t cb, uint32_t n) {
    cb_wait_front(cb, ahead+n);
    cb_wait_front(experts::twin(cb), ahead+n);
}
}  // namespace

// The formats of weights, by the numbers that nn/moe.py gives them
template <uint32_t kind> struct Kind;
template <> struct Kind<0> { using Format = Bfp; };
#if NN_UP_TILE == 320
template <> struct Kind<1> { using Format = Weights<false, 1>; };
#else
template <> struct Kind<1> { using Format = Mxfp4<experts::tall, experts::most, 7, experts::cb_hidden, wait>; };
#endif
template <> struct Kind<2> { using Format = Bfp4; };

// A core computes its units one by one: h = act(z x up) x the weight of the row in DST, and h x down is added to the sums of this core, in
// L1. h does not leave the core. Then the cores of the output line add up the sums of all cores. All these sums are exact (to_grid).
using namespace experts;

#ifdef TRISC_MATH
namespace {
// DST[0] += the parts in DST[1, 1+tiles), still in the order in which they stand in memory: what belongs together is `period` vectors
// apart. A part of one row is half of a vector: two of them stand in its rows 0, 1 and 2, 3, the left columns and the right ones.
constexpr uint32_t period = part_rows == 1 ? 2 : part_rows;

template <uint32_t tiles, bool first>
inline void pile(uint32_t count = tiles) {
    _llk_math_eltwise_sfpu_start_(0);
    // Operate on four independent sums at a time to keep the adder busy during the feedback of one (one row has just two).
    constexpr uint32_t step = period == 2 ? 2 : 4;
#pragma GCC unroll 8
    for (uint32_t i = 0; i < period; i += step) {
        vFloat a = 0.f, b = 0.f, c = 0.f, d = 0.f;
        if constexpr (!first) {
            a = load(i);
            b = load(i+1);
            if constexpr (step == 4) c = load(i+2), d = load(i+3);
        }
#pragma GCC unroll 7
        for (uint32_t t = 1; t <= count; ++t)
#pragma GCC unroll 16
            for (uint32_t v = i; v < 32; v += period) {
                a += load(32*t+v);
                b += load(32*t+v+1);
                if constexpr (step == 4) {
                    c += load(32*t+v+2);
                    d += load(32*t+v+3);
                }
            }
        store(i, a);
        store(i+1, b);
        if constexpr (step == 4) store(i+2, c), store(i+3, d);
    }
    _llk_math_eltwise_sfpu_done_();
}

// DST[0] in the order of a tile of the line
inline void lay_out() {
    if constexpr (part_rows == 32) return;
    _llk_math_eltwise_sfpu_start_(0);
    if constexpr (part_rows == 16) {                     // the output line has whole tiles
#pragma GCC unroll 16
        for (uint32_t i = 16; i < 32; ++i) store(i, 0.f);
    } else if constexpr (part_rows == 8) {                      // the right columns stand behind the left ones
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4; ++i) store(8+i, load(4+i));
    } else {
#pragma GCC unroll 2
        for (uint32_t odd = 0; odd < 2; ++odd) {
            vFloat a = load(odd), b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
            sfpi::subvec_transp(a, b, c, d, e, f, g, h);    // now each has one of the rows in all of its rows
            a += c;
            b += d;
            v_if (sfpi::vConstTileId >= 16) { a = 0.f; b = 0.f; }    // the step has one row
            v_endif;
            store(odd, a);
            store(8+odd, b);
        }
        store(2, 0.f);
        store(3, 0.f);
        store(10, 0.f);
        store(11, 0.f);
    }
    _llk_math_eltwise_sfpu_done_();
}
}  // namespace
#endif

namespace {
// The most of them, but no more than `most`, that divide so many
constexpr uint32_t divisor(uint32_t of, uint32_t most) {
    while (of % most) --most;
    return most;
}

// first: the sums of this core start here.
template <class Format, uint32_t cb>
void compute(const Unit& unit, uint32_t before, bool first, bool send) {
#ifdef NN_SPARSE
    // Up can be one unit ahead of the next down. Its weights already follow that unit in this ring.
    UNPACK(auto& input = get_local_cb_interface(cb));
    UNPACK(const uint32_t front = input.fifo_rd_ptr);
    if (!first) {
        ahead = tiles;
        UNPACK(input.fifo_rd_ptr += tiles*mxfp4::tile_words);
        UNPACK(if (input.fifo_rd_ptr >= input.fifo_limit) input.fifo_rd_ptr -= input.fifo_size);
    }
#endif
    // What DST has room for: the outputs of up for so many columns, and of down some pieces, or parts of them
    constexpr uint32_t room = 8/Format::per, each = 1+NN_GATED, some = divisor(columns, room/each);
#ifndef NN_SPARSE
    constexpr uint32_t part = divisor(piece, room), across = divisor(width/part, room/part)*part;
    constexpr auto tile_of = [](uint32_t row, uint32_t n) { return up_tiles+(n/piece*columns+row)*piece+n%piece; };             // of down, for output n
#endif
    reconfig_data_format_srca(before, cb);
    reconfig_data_format_srcb(cb_hidden, cb_z);
    pack_reconfig_l1_acc(0);
#if NN_UP_TILE == 320
    UNPACK((nn::mark(first ? 8 : 9)));
    UNPACK(input.fifo_rd_ptr += up_at/16);
    UNPACK((up2(cb)));
    pack_init(cb_hidden);
    UNPACK((nn::mark(first ? 10 : 11)));
#else
    Format::prepare(cb, 0, up_tiles);
#endif
    if (first) cb_wait_front(cb_z, width);                  // what prepare() does is done while z comes
    UNPACK((nn::mark(first ? 1 : 4)));
    cb_reserve_back(cb_hidden, columns);
    for (uint32_t c = 0; c < columns; c += some) {
        Format::start(cb_z, cb, some*each);             // every time: the activation needs an address mode of the products
        tile_regs_acquire();
        MATH((nn::mark(first ? 1 : 4)));
        constexpr uint32_t steps = 8;
        for (uint32_t k = 0; k < width; k += steps) {
            wait(cb, (k+steps)*outs);
            Format::times(cb_z, k, cb, k*outs+c*each, some*each, steps, outs);
        }
        MATH((nn::mark(first ? 2 : 5)));
        Format::finish(some*each);
        MATH((activate<some>(prepare(unit.share))));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < some; ++i) pack_tile<true>(i, cb_hidden, c+i);
        tile_regs_release();
    }
    cb_push_back(cb_hidden, columns);
    PACK((nn::mark(first ? 1 : 4)));

#ifdef NN_SPARSE
#if NN_UP_TILE == 320
    UNPACK(input.fifo_page_size = mxfp4::tile_words);
#endif
    UNPACK((input.fifo_rd_ptr = front));
    ahead = 0;
}

// Consume the oldest of the two h and their weights. Advance the two circular buffers together, even at the end.
inline void consume(const Unit& unit, bool first) {
    constexpr uint32_t cb = cb_routed;
    cb_wait_front(cb_hidden, columns);
    UNPACK((down::clocks.begin()));
    wait(cb_down, 1);
    UNPACK((down::clocks.end()));
    UNPACK((nn::mark(first ? 2 : 5)));
    down::multiply(unit, first);
    cb_pop_front(cb_down, 1);
    cb_pop_front(twin(cb_down), 1);
#else
    cb_wait_front(cb_hidden, columns);
    Format::prepare(cb, up_tiles, tiles-up_tiles);
    UNPACK((nn::mark(first ? 2 : 5)));
    reconfig_data_format_srcb(cb_z, cb_hidden);
    Format::start(cb_hidden, cb, part);
    pack_reconfig_l1_acc(!first);
    MATH(const uint32_t taken = groups_of(unit.share));
    for (uint32_t n = 0; n < width; n += across) {
        wait(cb, tile_of(columns-1, n+across-1)+1);
        tile_regs_acquire();
        for (uint32_t t = 0; t < across; t += part) Format::times(cb_hidden, 0, cb, tile_of(0, n+t), part, columns, piece, t);
        Format::finish(across);
        MATH((to_grid<across>(taken)));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < across; ++i) pack_tile<true>(i, cb_sum, send ? i : n+i);
        tile_regs_release();
        if (send) cb_push_back(cb_sum, across);
    }
#endif
    PACK((nn::mark(first ? 2 : 5)));
    cb_pop_front(cb_hidden, columns);
    cb_pop_front(cb, tiles);
    cb_pop_front(twin(cb), tiles);
}

// The FP32 parts are contiguous both in L1 and in DST. In place of a copy_tile() rendezvous for each,
// let the four-face MOP keep stepping through both, with one destination address and completion for the lot.
inline void parts([[maybe_unused]] uint32_t first, [[maybe_unused]] uint32_t count) {
#ifdef TRISC_UNPACK
    using namespace ckernel;
    using namespace ckernel::unpacker;
    const auto& cb = get_local_cb_interface(cb_parts);
    const uint32_t format = unpack_dst_format[get_operand_id(cb_parts)];
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    wait_for_next_context(2);
    get_cfg_pointer()[unp_cfg_context ? THCON_SEC0_REG3_Base_cntx1_address_ADDR32 : THCON_SEC0_REG3_Base_address_ADDR32] =
        cb.fifo_rd_ptr-1+first*cb.fifo_page_size;
    semaphore_post(semaphore::UNPACK_SYNC);
    set_dst_write_addr(unp_cfg_context, format);
    wait_for_dest_available();
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
    for (uint32_t i = 0; i < count; ++i) ckernel_template::run();
    unpack_to_dest_tile_done(unp_cfg_context, format);
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    switch_config_context(unp_cfg_context);
#elif defined(TRISC_MATH)
    using namespace ckernel;
    math::math_unpack_to_dest_math_ready();
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(1);
    math::math_unpack_to_dest_tile_ready();
    // The additional clear of zero flags for each face, as in _llk_math_eltwise_unary_datacopy_ on Blackhole.
    for (uint32_t t = 1; t <= count; ++t)
#pragma GCC unroll 4
        for (uint32_t f = 0; f < 4; ++f) TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, math::get_dest_index_in_faces(t%4, f));
#endif
}

// way: of the heap of this core, for a tile of the line (nn_experts.hpp)
void collect(uint32_t before, uint32_t way, uint32_t workers) {
    const uint32_t tiles = tiles_for(of_way(workers, way)), to = way ? cb_parts : cb_y;
    reconfig_full_operand_srca(before, cb_parts);
    copy_init(cb_parts);
    pack_reconfig_data_format(cb_sum, to);
    pack_init(to);
    pack_reconfig_l1_acc(0);
    cb_wait_front(cb_parts, each*heap);
    if (!way) cb_reserve_back(cb_y, each);
    for (uint32_t e = 0; e < each; ++e) {
        tile_regs_acquire();
        if (!tiles) MATH((pile<0, true>()));
        for (uint32_t t = 0; t < tiles; t += 7) {
            const uint32_t n = tiles-t >= 7 ? 7 : tiles-t;
            parts(e*heap+t, n);
            if (n == 7) MATH((t ? pile<7, false>() : pile<7, true>()));
            else MATH((t ? pile<7, false>(n) : pile<7, true>(n)));
        }
        if constexpr (ways > 1) {
            if (way) {                                  // as it is, for the core of the line
                tile_regs_commit();
                tile_regs_wait();
                pack_tile<true>(0, cb_parts);
                tile_regs_release();
                cb_push_back(cb_added, 1);
                PACK((nn::mark(6)));
                return;
            }
            cb_wait_front(cb_parts, heap+others);
            parts(heap, others);
            MATH((pile<7, false>(others)));
        }
#ifdef NN_SPARSE
        constexpr uint32_t result = part_rows > 1;
        if constexpr (result) MATH((down::lay_out()));
        else MATH((lay_out()));
#else
        constexpr uint32_t result = 0;
        MATH((lay_out()));
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(result, cb_y, e);
        tile_regs_release();
    }
    cb_push_back(cb_y, each);
    PACK((nn::mark(6)));
    cb_pop_front(cb_parts, each*heap+others);
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const uint32_t me = this_core();
    uint32_t before = cb_routed;
#ifdef NN_FUSED
    const uint32_t number = experts::number();
    if (number >= route::first && number < route::after) {
        before = route::cb_matrix;
        compute_kernel_hw_startup<SrcOrder::Reverse>(route::cb_x, route::cb_matrix, route::cb_scores);
        MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
        MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
        column::begin<route::rows>(route::cb_x, route::cb_matrix);
        tile_regs_acquire();
        for (uint32_t k = 0; k < width; k += route::page) {
            cb_wait_front(route::cb_x, k+route::page);
            wait(route::cb_matrix, k+route::page);
            column::add<route::rows>(route::cb_x, route::cb_matrix, k, route::page);
        }
        column::end<route::rows>();
        if (number == route::after-1) MATH((route::score<false>()));
        tile_regs_commit();
        cb_reserve_back(route::cb_scores, 1);
        tile_regs_wait();
        pack_tile(0, route::cb_scores);
        tile_regs_release();
        cb_push_back(route::cb_scores, 1);
        pack_reconfig_data_format(route::cb_scores, cb_hidden);
        pack_init(cb_hidden);
    } else if (me == route::root) {
        before = route::cb_values;
        compute_kernel_hw_startup(route::cb_values, cb_z, route::cb_shares);
        MATH((_llk_math_eltwise_unary_sfpu_init_once_()));
        MATH((ckernel::sfpu::sfpu_reciprocal_init<false>()));
        copy_init(route::cb_values);
        cb_wait_front(route::cb_values, 1);
        tile_regs_acquire();
        copy_tile(route::cb_values, 0, 0);
        MATH((route::weigh<most>(get_common_arg_val<uint32_t>(4))));
        tile_regs_commit();
        cb_reserve_back(route::cb_shares, 1);
        tile_regs_wait();
        pack_tile(0, route::cb_shares);
        tile_regs_release();
        cb_push_back(route::cb_shares, 1);
        pack_reconfig_data_format(route::cb_shares, cb_hidden);
        pack_init(cb_hidden);
    } else
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_z, cb_routed, cb_hidden);
    MATH((activation_init()));
#ifdef NN_FUSED
    cb_wait_front(route::cb_offers, 1);
    read_tile_value(route::cb_offers, 0, 0);             // the other two threads have to wait for the table as well
    invalidate_l1_cache();
#endif
    Units units(get_common_arg_val<uint32_t>(0), experts::number());
    const uint32_t workers = units.total < cores ? units.total : cores;
    if (units.more()) {
        cb_reserve_back(cb_sum, width);
#ifdef NN_SPARSE
        // up0, up1, down0, up2, down1, ... . The rows needed for down are read while the next up is computed.
        Unit previous = {};
        uint32_t i = 0;
        do {
            const Unit unit = units.next(0, 0);
            compute<Kind<NN_KIND>::Format, cb_routed>(unit, before, i == 0, false);
            before = cb_routed;
            if (i) consume(previous, i == 1);
            previous = unit;
            ++i;
        } while (units.more());
        consume(previous, i == 1);
        UNPACK((nn::mark(7, down::clocks)));
        MATH((nn::mark(7, down::clocks)));
#else
        for (bool first = true; units.more(); first = false) {
            const Unit unit = units.next(NN_PAGE, NN_SHARED_PAGE);
            const bool send = early && !units.more();
            if constexpr (NN_SHARED_RING) if (unit.shared) compute<Kind<NN_SHARED_KIND>::Format, cb_shared>(unit, before, first, send);
            if (!unit.shared) compute<Kind<NN_KIND>::Format, cb_routed>(unit, before, first, send);
            before = unit.shared ? cb_shared : cb_routed;
        }
#endif
        if (!early) cb_push_back(cb_sum, width);
        cb_pop_front(cb_z, width);
    }
    if (me < holders) {
        UNPACK((nn::mark(3)));
        collect(before, me/lines, workers);
        PACK((nn::mark(3)));
    }
}
