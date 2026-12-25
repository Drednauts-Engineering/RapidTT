#include "nn_delta_chunk_finish.hpp"

// A keeper: the state S of a value head, block after block, and the outputs. Or some columns of both: then they are sent to the finisher.
using namespace delta;

#ifdef TRISC_MATH
namespace {
// The first DST tiles: -M S', those from z on: Z. E times exp(up). half: for the FPU, or 0
template<uint32_t z>
inline void solve(float a, float up, int half_of, uint32_t block = 0) {
    begin_vectors();
    const vFloat s = exponential(vFloat(-a)), e = exponential(vFloat(up));
    for (uint32_t t = 0; t < wide; ++t) {
        begin_vectors(t);
        const vInt half = half_of;
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t j = joined ? at(i/4, i%4) : i;
            const vFloat x = load(0, j)*s+load(z, j);
            if (joined && i >= tokens*updates) {              // The last eight rows are outputs, not errors. Put them back beside the gate.
                store(wide, at((block*tokens+i-tokens*updates)/4, i%4), x);
                store(0, j, 0.f);
            } else store(0, j, nearest(x*e, half));
        }
    }
    end_vectors();
}

// The DST tiles from o on: N S', from y on: Y. Their sum, in the rows of this block, which are tokens
template<uint32_t o, uint32_t y>
inline void sum(float a, uint32_t block) {
    begin_vectors();
    const vFloat s = exponential(vFloat(-a));
    by_rows(block*(tokens/4), tokens/4, [s](uint32_t) {
#pragma GCC unroll 4
        for (uint32_t t = 0; t < wide; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(o+t, at(0, k), load(o+t, at(0, k))*s+load(y+t, at(0, k)));
    });
}

// All of DST
inline void clear() {
    for (uint32_t t = 0; t < 8; ++t) {
        begin_vectors(t);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) store(0, i, 0.f);
    }
    end_vectors();
}

// `tiles` DST tiles times exp(-a)
inline void fade(float a, uint32_t tiles) {
    begin_vectors();
    const vFloat w = exponential(vFloat(-a));
    for (uint32_t t = 0; t < tiles; ++t) {
        begin_vectors(t);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < 32; ++i) store(0, i, load(0, i)*w);
    }
    end_vectors();
}
}  // namespace
#endif

namespace {
constexpr uint32_t some = key < 8/wide ? key : 8/wide;      // rows of S that DST has room for

// S' <- exp(-a) S'
inline void take_up(float a) {
    for (uint32_t t = 0; t < key; t += some) {
        tile_regs_acquire();
        copy_tiles(cb_s_exact, t*wide, 0, some*wide);
        MATH((fade(a, some*wide)));
        pack_tiles(cb_s, t*wide, some*wide);
    }
}

// The DST tiles 0..wide-1 are E: for S', and for the slot. One of several keepers packs nothing but FP32.
inline void pack_errors(uint32_t what) {
    if constexpr (split == 1) pack_reconfig_data_format(cb_e);
    if (what != the_end) for (uint32_t t = 0; t < wide; ++t) pack_tile<true>(t, cb_e, t);
    if (what >= beside) for (uint32_t t = 0; t < wide; ++t) pack_tile<true>(t, cb_errors, t);
}
inline void push_errors(uint32_t what) {
    if (what != the_end) cb_push_back(cb_e, wide);
    if (what >= beside) cb_push_back(cb_errors, wide);
}

// S' <- S'+W^T E. The packer adds, all 32 bits. fresh: S' <- W^T E
inline void add(uint32_t w, uint32_t e, uint32_t first, bool fresh = false) {
    if constexpr (split == 1) pack_reconfig_data_format(cb_s);
    pack_reconfig_l1_acc(!fresh);
    for (uint32_t t = 0; t < key; t += some) {
        tile_regs_acquire();
        reconfig_data_format(e, w);
        matmul_block_init(w, e, false, wide, some, 1);
        matmul_block(w, e, (w == cb_packet ? at_w : 0)+t, first, 0, false, wide, some, 1);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < some*wide; ++i) pack_tile<true>(i, cb_s, t*wide+i);
        tile_regs_release();
    }
    pack_reconfig_l1_acc(0);
}

// The unpacker waits until the packer is done with S'.
inline void settle() {
    cb_reserve_back(cb_turn, 1);
    cb_push_back(cb_turn, 1);
    cb_wait_front(cb_turn, 1);
    cb_pop_front(cb_turn, 1);
}

// The rows that a step has left: the tiles of k and of e
inline void fold(float c) {
    cb_wait_front(cb_left, key+wide), cb_wait_front(cb_decays, 1);
    cb_reserve_back(cb_w, key);
    turn(cb_left, 0, cb_w, 0);
    cb_push_back(cb_w, key);
    take_up(c);
    cb_wait_front(cb_w, key);
    add(cb_w, cb_left, key);
    settle();
    cb_pop_front(cb_w, key), cb_pop_front(cb_left, key+wide), cb_pop_front(cb_decays, 1);
}

// a: the A of S' before the block, after: with the decay of the block. what: happens to S' (nn_delta_chunk.hpp). b: which block of a tile of tokens
// it is. place: of the packet. Only its first name forgets the packets that are done.
inline void do_block(uint32_t part, float a, float after, uint32_t what, uint32_t b, uint32_t place) {
    cb_wait_front(cb_packet, packet);
    UNPACK((stamp(2)));
    if (what != the_end) cb_reserve_back(cb_e, wide);
    if (what >= beside) cb_reserve_back(cb_errors, wide);
    const float up = what == stays ? after : 0.f;
    const int half = what >= beside ? 0 : 1 << 13;              // for solve(): half_a, or for the slot the numbers themselves
    tile_regs_acquire();
    if constexpr (split == 1) {
        product(cb_packet, at_m, cb_s, 0, value, key);
        copy_tiles(cb_packet_exact, place+at_z, value, value);
        MATH((solve<value>(a, up, half)));
        tile_regs_commit();
        tile_regs_wait();
        pack_errors(what);
        tile_regs_release();
        push_errors(what);

        tile_regs_acquire();
        product(cb_packet, at_n, cb_s, 0, value, key);
        copy_tiles(cb_packet_exact, place+at_y, value, value);
        MATH((sum<0, value>(a, b)));
        finish_block(cb_packet_exact, place+at_gate, b);
    } else {                                                // M and N together, in the same tiles or one behind the other
        static_assert(at_n == at_m+key && (split == 1 || 4*wide <= 8));
        cb_reserve_back(cb_sent, wide);
        reconfig_data_format(cb_s, cb_packet);
        constexpr uint32_t high = joined ? 1 : 2;
        matmul_block_init(cb_packet, cb_s, false, wide, high, key);
        for (uint32_t i = 0; i < key; ++i) matmul_block(cb_packet, cb_s, at_m+i, i*wide, 0, false, wide, high, key);
        copy_tiles(cb_packet_exact, place+at_z+part*wide, 2*wide, wide);
        if constexpr (!joined) more_tiles(cb_packet_exact, place+at_y+part*wide, 3*wide, wide);
        MATH((solve<2*wide>(a, up, half, b)));
        if constexpr (!joined) MATH((sum<wide, 3*wide>(a, b)));
        tile_regs_commit();
        tile_regs_wait();
        pack_errors(what);
        for (uint32_t t = 0; t < wide; ++t) pack_tile<true>(wide+t, cb_sent, t);
        tile_regs_release();
        push_errors(what), cb_push_back(cb_sent, wide);
    }

    if (what == the_end) {
        cb_pop_front(cb_packet, packet);
        return;
    }
    if (what == beside && b == 0) {                             // S' was the S for the slot, and has been read
        cb_wait_front(cb_stored, 1);
        cb_pop_front(cb_stored, 1);
    }
    if (what == taken_up || what == beside) take_up(after);
    cb_wait_front(cb_e, wide);
    UNPACK((stamp(3)));
    add(cb_packet, cb_e, 0, what == forgotten);
    settle();
    cb_pop_front(cb_e, wide), cb_pop_front(cb_packet, packet);
}
}  // namespace

void kernel_main() {
    UNPACK((stamps(2)));
    PACK((stamps(4)));
    compute_kernel_hw_startup(cb_packet, cb_s, cb_e);
    rsqrt_tile_init();
    const uint32_t part = get_arg_val<uint32_t>(1);
    cb_wait_front(cb_s, key*wide);
    if constexpr (split == 1 && !NN_NORM_FIRST) cb_wait_front(cb_norm, 1);
    for (uint32_t done = 0;;) {
        cb_wait_front(cb_task, 1);
        const uint32_t what = read_tile_value(cb_task, 0, 0);
        const float x = __builtin_bit_cast(float, read_tile_value(cb_task, 0, 1)), y = __builtin_bit_cast(float, read_tile_value(cb_task, 0, 2));
        const uint32_t then = read_tile_value(cb_task, 0, 3), b = read_tile_value(cb_task, 0, 4);
        cb_pop_front(cb_task, 1);
        if (what == task_block) {
            UNPACK((stamp(1)));
            do_block(part, x, y, then, b, done++%packets*packet);
        } else if (what == task_fold) {
            fold(x);
        } else if (what == task_clear) {
            for (uint32_t t = 0; t < key; t += some) {
                tile_regs_acquire();
                MATH((clear()));
                pack_tiles(cb_s, t*wide, some*wide);
            }
            settle();
        } else if (what == task_state) {
            if (x != 0.f) take_up(x);
            cb_reserve_back(cb_final, 1);
            cb_push_back(cb_final, 1);
        } else {
            break;
        }
    }
}
