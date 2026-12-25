#include "nn_lookup_prepare.hpp"
#include "nn_lookup_gather.hpp"
#include "nn_lookup_weigh.hpp"
#include "nn_vectors.hpp"

// What is once for a list, before and behind its batches, has all of DST, and the thread that computes uses the SFPU. For the batches DST has two halves
// of four tiles: while the FPU multiplies in one, the thread that packs makes weights of the logits in the other (nn_lookup_weigh.hpp). The logits of a
// head come first, then the values for the head before it. So nobody waits until the weights are in L1.
using namespace lookup;

#ifdef TRISC_MATH
namespace {
#if !NN_NORM
// DST tiles 0..n-1 hold the logits. In tile 6 vector c of each group of four rows has their bits for tile c, already
// shifted for each lane. Tile 7 keeps the eight partial maxima of every row, in its first vector.
inline void raise(uint32_t n, bool start) {
    begin();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
#pragma GCC unroll 1
    for (uint32_t c = 0; c < n; ++c) {
        constexpr uint32_t length = 27;                    // load max, load bits, 12 instructions per pair, store max
        TTI_REPLAY(0, length, 1, 1);
        if (start && !c) TTI_SFPLOADI(weights::most, sfpi::SFPLOADI_MOD0_FLOATB, 0xf149);                   // -1e30
        else TTI_SFPLOAD(weights::most, weights::fp32, ADDR_MOD_7, weights::address(7, 0));
        TT_SFPLOAD(weights::sees, 4, ADDR_MOD_7, weights::address(6, at(0, c)));
        weights::largest(weights::address(c, 0));
        weights::largest(weights::address(c, at(0, 2)));
        TTI_SFPSTORE(weights::most, weights::fp32, ADDR_MOD_6, weights::address(7, 0));
#pragma GCC unroll 7
        for (uint32_t g = 1; g < 8; ++g) {
            if (g == 4) { TTI_INCRWC(0, 8, 0, 0); TTI_INCRWC(0, 8, 0, 0); }
            TTI_REPLAY(0, length, 0, 0);
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
    end();
}

// DST tile 0: the largest logits. Tile 1 gets the bases, their negative, in its first column and zeros in the others: the FPU adds them to the logits. They
// have the seven bits that it takes. Tile 0: the shifts that go with them, in the first vector of the rows. A row that sees nothing has any.
inline void shifts() {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat top = highest(load(0, at(g, 0)));
        v_if (top < -1e29f) { top = 0.f; }
        v_endif;
        vFloat base = sfpi::as<vFloat>(sfpi::as<sfpi::vInt>(-top) & 0xfffe0000);
        store(0, at(g, 0), weights::zero+base*weights::slope);
        v_if ((sfpi::vConstTileId & 14) != 0) { base = 0.f; }
        v_endif;
        store(1, at(g, 0), base);
#pragma GCC unroll 3
        for (uint32_t k = 1; k < 4; ++k) store(1, at(g, k), 0.f);
    }
    end();
}

// DST tiles 0 and 1: shifts of two parts of a list, 2 and 3: sums that go with them. Tile 4 gets the smaller one, for the larger logit, and
// tile 2 both sums with it. In the first vector of the rows, or if `all`, the sums are in all of them.
inline void join(bool all) {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat a = load(0, at(g, 0)), b = load(1, at(g, 0));
        store(4, at(g, 0), sfpi::min(a, b));
        // One of them stays as it is: two_to(0) is 1. A list can go on in many cores, and what is a little more than 1 adds up on the way.
        store(4, at(g, 1), two_to(sfpi::max(load(4, at(g, 0))-load(0, at(g, 0)), -125.f)));
        store(4, at(g, 2), two_to(sfpi::max(load(4, at(g, 0))-load(1, at(g, 0)), -125.f)));
#pragma GCC unroll 1
        for (uint32_t k = 0; k < (all ? 4 : 1); ++k)
            store(2, at(g, k), load(2, at(g, k))*load(4, at(g, 1))+load(3, at(g, k))*load(4, at(g, 2)));
    }
    end();
}
#endif

// DST tiles 0 and 1: weight x V, 2 and 3: the gates, 4: the sums of the weights, in all columns. The first n rows are there.
inline void finish(uint32_t n) {
    if (NN_GATE) vectors::activate<false>(2, 2);            // twice the sigmoid
    int32_t rows = n;                                       // from this group on
    vectors::by_rows(0, groups, [&rows](uint32_t) {
        const vFloat sum = load(4, at(0, 0));
        vFloat inverse = sfpi::approx_recip(sum);
#pragma GCC unroll 2
        for (uint32_t i = 0; i < 2; ++i) inverse = inverse*(2.f-sum*inverse);
        if (NN_GATE) inverse = inverse*.5f;
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 8; ++i) {
            vFloat x = load(i/4, at(0, i%4))*inverse;
            if (NN_GATE) x = x*load(2+i/4, at(0, i%4));
            store(i/4, at(0, i%4), x);
        }
        if (rows < 4) {
            v_if (sfpi::vConstTileId >= 16*rows) {
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) store(i/4, at(0, i%4), 0.f);
            }
            v_endif;
        }
        rows -= 4;
    });
}

// products::multiply(), with as many phases as the kernel has
inline __attribute__((always_inline)) void multiply(uint32_t steps, uint32_t wide) {
    if constexpr (NN_PHASES == 2) return products::multiply<true>(steps, wide);
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    for (uint32_t k = 0; k < steps; ++k)
        for (uint32_t t = 0; t < wide; ++t)
            for (uint32_t phase = 0; phase < NN_PHASES; ++phase) {
                TTI_REPLAY(ckernel::math::replay_buf_offset, 15, 0, 0);
                if (phase+1 < NN_PHASES) TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
                else if (t+1 < wide) TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_6, 0);
                else TTI_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
            }
    obey_throttle(16*NN_PHASES*steps*wide);
}
}  // namespace
#endif

namespace {
// n tiles from DST on to places of a buffer that is full in the end. add: to what is there
inline void keep(uint32_t cb, uint32_t first, uint32_t n, uint32_t place, bool add) {
    pack_reconfig_l1_acc(add);
    for (uint32_t i = 0; i < n; ++i) pack_tile<true>(first+i, cb, place+i);
    pack_reconfig_l1_acc(0);
}

// f(j, tiles) for the batches of a part
template <typename F> inline void each_batch(const Part& part, F f) {
    for (uint32_t j = part.from/chunks; j*chunks < part.to; ++j) f(j, least(chunks, part.to-j*chunks));
}

// ---- the batches ---------------------------------------------------------------------------------------------------------------------------------------
#ifdef TRISC_PACK
// DST tiles 0..n-1 go to the places i.. of a buffer with packer()'s format. pack_tile() sets the packer up for each of them. Here that is for all four at
// once, or if there are fewer, this has the instructions for one: four rows of 16 numbers at a time, and at the end of a face, and of the
// tile, the counters go on (nn_attn_long_compute.cpp).
inline void pack_some(uint32_t cb, uint32_t i, uint32_t n) {
    if (n == 4) {
        _llk_pack_<DST_SYNC_MODE, DST_ACCUM_MODE>(0, get_output_tile_address<true>(cb, i));
        return;
    }
    for (uint32_t t = 0; t < n; ++t) {
        set_dst_write_addr<false>(t);
        program_packer_destination(get_output_tile_address<true>(cb, i+t));
#pragma GCC unroll 16
        for (uint32_t r = 0; r < 16; ++r) {
            if (r == 15) TTI_PACR(p_pacr::CFG_CTXT_0, 0, 0, ADDR_MOD_1, 0, 0, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 1);
            else if (r%4 == 3) TTI_PACR(p_pacr::CFG_CTXT_0, 0, 0, ADDR_MOD_2, 0, 0, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
            else TTI_PACR(p_pacr::CFG_CTXT_0, 0, 0, ADDR_MOD_0, 0, 0, p_pacr::ALL_INTF_ACTIVE, 0, 0, 0, 0, 0);
        }
        TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
    }
}
#endif

struct Look {
    uint32_t n, own;                                        // tiles of the batch, and the one with the positions of the block, or more than there are
    const volatile tt_l1_ptr uint32_t* seen;                // what the rows look at, or nothing if they see all up to their own position
    bool first, masked;                                     // first batch of the part, and whether the FPU adds a mask
    uint32_t u;                                             // the head
};

// The weights of a head for a batch
inline void score(const Look& look) {
    UNPACK((products::turned(true)));
    MATH((products::turned(true)));
    cb_reserve_back(cb_weights, chunks);
    tile_regs_acquire();
    UNPACK(({
        for (uint32_t t = 0; t < tiles; ++t)
            products::left_times_right(products::tile(cb_queries, look.u*tiles+t), products::tile(cb_keys, t*chunks), look.n);
        if (folded && look.masked) products::left_times_right(products::tile(cb_identity, 0), products::tile(cb_keys, batch_tiles), look.n);
        if (!NN_NORM) products::left_times_right(products::tile(cb_bases, look.u), products::tile(cb_ones, 0), look.n);
    }));
    MATH((multiply(tiles+!NN_NORM+(folded && look.masked), look.n)));
    products::commit();
    tile_regs_wait();
    PACK((weights::raise(look.n)));
    if (!folded && look.seen) PACK((weights::hide(look.seen, look.n)));
    if (look.own < look.n && (every > 1 || (!look.seen && !look.masked))) PACK((weights::cut(look.own)));
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    PACK((products::packer(DataFormat::Float16_b, false)));
    PACK((pack_some(cb_weights, 0, look.n)));
    products::release();
    cb_push_back(cb_weights, chunks);
}

// These weights times V, and times 1, which gives their sums. Like the others these are without the last bits of the weights. Behind the last head nobody
// needs the bits of the batch any more: the thread that packs has read them.
inline void add_up(const Look& look) {
    const bool last = look.u+1 == hands;
    cb_wait_front(cb_weights, chunks);
    if (last && look.seen) cb_pop_front(cb_seen, 1);
    cb_wait_front(cb_values, batch_tiles);
    UNPACK((products::turned(false)));
    MATH((products::turned(false)));
    for (uint32_t t = 0; t <= tiles; t += 4) {
        const uint32_t wide = t < tiles ? 4 : 1;
        tile_regs_acquire();
        UNPACK(({
            for (uint32_t c = 0; c < look.n; ++c)
                products::left_times_right(products::tile(cb_weights, c), wide > 1 ? products::tile(cb_values, c*tiles+t) : products::tile(cb_ones, 0), wide);
        }));
        MATH((multiply(look.n, wide)));
        products::commit();
        tile_regs_wait();
        if (!t) PACK((products::packer(DataFormat::Float32, !look.first)));
        if (t < tiles) PACK((pack_some(cb_outs, look.u*tiles+t, 4)));
        else PACK((pack_some(cb_sums, look.u, 1)));
        products::release();
    }
    cb_pop_front(cb_weights, chunks);
    if (last) cb_pop_front(cb_values, batch_tiles);
}

// The bits of the next batch, or of the one behind it, for the thread that packs. There are two pages.
inline const volatile tt_l1_ptr uint32_t* bits(bool behind) {
    uint32_t at = 0;
    UNPACK(({
        const auto& pages = get_local_cb_interface(cb_seen);
        at = pages.fifo_rd_ptr+behind*pages.fifo_page_size;
        if (at >= pages.fifo_limit) at -= pages.fifo_size;
        at <<= cb_addr_shift;
        mailbox_write(ckernel::ThreadId::MathThreadId, at);
        mailbox_write(ckernel::ThreadId::PackThreadId, at);
    }));
    MATH((at = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    PACK((at = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
    invalidate_l1_cache();
    return reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(at);
}

inline void batches(const Chunk& chunk, const Part& part) {
    reconfig_full_operand(cb_keys, cb_queries);             // SrcA: K, V and ones. SrcB: queries and weights
    pack_reconfig_data_format(cb_sums);
    products::halves<true>();
    PACK((llk_pack_init<PackMode::Default, false, true, true>(cb_sums, 4)));
    products::begin(cb_queries, cb_keys);
    PACK((weights::start()));
    Look before{};
    bool open = false;                                      // the values for `before` are still to come
    each_batch(part, [&](uint32_t j, uint32_t n) {
        cb_wait_front(cb_keys, keys_in_batch);
        const bool wanted = listed(chunk, part.block);
        Look look{n, part.all-1-j*chunks, nullptr, j*chunks == part.from, folded && wanted, 0};
        if (!folded && wanted) {
            cb_wait_front(cb_seen, 1+open);
            look.seen = bits(open);
        }
        for (; look.u < hands; ++look.u) {
            score(look);
            if (open) add_up(before);
            before = look, open = true;
        }
        cb_pop_front(cb_keys, keys_in_batch);
    });
    add_up(before);
    PACK((products::packer(DataFormat::Float32, false)));
    PACK((llk_pack_init<PackMode::Default, false, true, true>(cb_sums, 1)));
    products::halves<false>();
    MATH((vectors::restore_constant()));                    // it has had other numbers
}

// ---- before and behind them ----------------------------------------------------------------------------------------------------------------------------
#if !NN_NORM
// The unpacker goes on when the packer is here.
inline void meet() {
    cb_reserve_back(cb_through, 1), cb_push_back(cb_through, 1);
    cb_wait_front(cb_through, 1), cb_pop_front(cb_through, 1);
}

// The largest logits of all rows, and then their shifts
inline void find_shifts(const Chunk& chunk, const Part& part) {
    pack_reconfig_data_format(cb_tops);
    each_batch(part, [&](uint32_t j, uint32_t n) {
        cb_wait_front(cb_keys, keys_in_batch);
        cb_wait_front(cb_masks, 1);
        const bool first = j*chunks == part.from;
        for (uint32_t u = 0; u < hands; ++u) {
            reconfig_full_operand(cb_keys, cb_queries);
            tile_regs_acquire();
            matmul_block_init<true>(cb_queries, cb_keys, true, n, 1, tiles);
            matmul_block_k<true>(cb_queries, cb_keys, u*tiles, 0, 0, true, n, 1, tiles, tiles, chunks);
            copy_from(cb_masks);
            copy_tile(cb_masks, 0, 6);
            if (!first) {
                cb_wait_front(cb_tops, 1);
                copy_tile(cb_tops, 0, 7);
                cb_pop_front(cb_tops, 1);
            }
            MATH((raise(n, first)));
            pack_to(cb_tops, 7, 1);
        }
        cb_pop_front(cb_masks, 1);
        cb_pop_front(cb_keys, keys_in_batch);
    });
    copy_from(cb_tops);
    cb_reserve_back(cb_shifts, hands), cb_reserve_back(cb_bases, hands);
    for (uint32_t u = 0; u < hands; ++u) {
        cb_wait_front(cb_tops, 1);
        tile_regs_acquire();
        copy_tile(cb_tops, 0, 0);
        cb_pop_front(cb_tops, 1);
        MATH((shifts()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_shifts);
        pack_tile<true>(0, cb_shifts, u);
        pack_reconfig_data_format(cb_bases);
        pack_tile<true>(1, cb_bases, u);
        tile_regs_release();
    }
    cb_push_back(cb_shifts, hands), cb_push_back(cb_bases, hands);
    cb_wait_front(cb_shifts, hands), cb_wait_front(cb_bases, hands);
}

// What the core before has of the same list, whose rows have other shifts there. Here the unpacker reads what the packer has written, while
// the buffers are not full yet: meet() makes it wait.
inline void add_landing() {
    cb_wait_front(cb_landing, landing);
    meet();
    copy_from(cb_landing);
    for (uint32_t u = 0; u < hands; ++u)
        for (uint32_t t = 0; t <= tiles; ++t) {             // At the end the sums of the weights, and the shifts themselves
            const uint32_t cb = t < tiles ? cb_outs : cb_sums, place = t < tiles ? u*tiles+t : u;
            tile_regs_acquire();
            copy_tile(cb_shifts, u, 0), copy_tile(cb_landing, hands*(tiles+1)+u, 1);
            copy_tile(cb, place, 2), copy_tile(cb_landing, t < tiles ? place : hands*tiles+u, 3);
            MATH((join(t < tiles)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(2, cb, place);
            if (t == tiles) pack_tile<true>(4, cb_shifts, u);
            tile_regs_release();
        }
    cb_pop_front(cb_landing, landing);
}
#else
// What the core before has of the same list
inline void add_landing() {
    cb_wait_front(cb_landing, landing);
    copy_from(cb_landing);
    for (uint32_t i = 0; i < hands*(tiles+1); i += tiles) {
        const uint32_t n = least(tiles, hands*(tiles+1)-i);
        tile_regs_acquire();
        for (uint32_t t = 0; t < n; ++t) copy_tile(cb_landing, i+t, t);
        tile_regs_commit();
        tile_regs_wait();
        if (i < hands*tiles) keep(cb_outs, 0, n, i, true);
        else keep(cb_sums, 0, n, i-hands*tiles, true);
        tile_regs_release();
    }
    cb_pop_front(cb_landing, landing);
}
#endif

inline void give_out(const Chunk& chunk, const Part& part) {
    pack_reconfig_data_format(cb_out);
    cb_wait_front(cb_outs, hands*tiles), cb_wait_front(cb_sums, hands);
    for (uint32_t u = 0; u < hands; ++u) {
        if (NN_GATE) cb_wait_front(cb_gates, tiles);
        cb_reserve_back(cb_out, tiles);
        for (uint32_t t = 0; t < tiles; t += 2) {
            tile_regs_acquire();
            copy_from(cb_outs);
            copy_tile(cb_outs, u*tiles+t, 0), copy_tile(cb_outs, u*tiles+t+1, 1);
            copy_tile(cb_sums, u, 4);
#if NN_GATE
            copy_from(cb_gates);
            copy_tile(cb_gates, t, 2), copy_tile(cb_gates, t+1, 3);
#endif
            MATH((finish(least<uint32_t>(32, chunk.n-32*part.block))));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_out, t), pack_tile<true>(1, cb_out, t+1);
            tile_regs_release();
        }
        cb_push_back(cb_out, tiles);
        if (NN_GATE) cb_pop_front(cb_gates, tiles);
    }
}
}  // namespace

void kernel_main() {
    const Chunk chunk;
    if (!chunk.n) return;
    cb_wait_front(cb_lengths, 1);
    const Parts parts(get_tile_address(cb_lengths, 0), chunk.blocks);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_queries, cb_keys, cb_weights);
    cb_wait_front(cb_ones, ones);
    if (folded) cb_wait_front(cb_identity, 1);
    parts.each(core(), [&](const Part& part) {
#if NN_NORM
        rsqrt_tile_init();
        for (uint32_t u = 0; u < hands; ++u)
            prepare<tiles>(cb_raw, cb_scale, cb_turns, cb_inverse, cb_queries, number(NN_COMMONS-2), u+1 < hands);
#endif
        cb_wait_front(cb_queries, hands*tiles);
        cb_reserve_back(cb_outs, hands*tiles), cb_reserve_back(cb_sums, hands);
#if !NN_NORM
        find_shifts(chunk, part);
#endif
        batches(chunk, part);
        cb_pop_front(cb_queries, hands*tiles);
        if (!NN_NORM) cb_pop_front(cb_bases, hands);

        if (!part.begins()) add_landing();
        cb_push_back(cb_outs, hands*tiles), cb_push_back(cb_sums, hands);
        if (part.ends()) {
            give_out(chunk, part);
        } else {
            cb_reserve_back(cb_full, 1), cb_push_back(cb_full, 1);
            cb_wait_front(cb_sent, 1), cb_pop_front(cb_sent, 1);
            cb_wait_front(cb_outs, hands*tiles), cb_wait_front(cb_sums, hands);
        }
        cb_pop_front(cb_outs, hands*tiles), cb_pop_front(cb_sums, hands);
        if (!NN_NORM) cb_pop_front(cb_shifts, hands);
    });
}
