#include "nn_delta_chunk_math.hpp"
#include "api/compute/triangle_solve.h"

// A maker: from the projections of a tile of tokens to the packets for the keeper of the head.
using namespace delta;

#ifdef TRISC_MATH
namespace {
constexpr float floor = __builtin_bit_cast(float, static_cast<uint32_t>(NN_FLOOR));

// In the first DST tiles: a and b of the small rows in the even and odd columns of the rows 0..3, exp(A) and the bias below them. They become the
// decay -g in units of 2^-19, and beta.
inline void rates(uint32_t tiles) {
    for (uint32_t t = 0; t < tiles; ++t) {
        begin_vectors(t);
        vFloat x = load(0, 0)+load(0, 3);
        const vFloat u = exponential(-sfpi::abs(x));            // softplus(x) = max(x, 0)+ln(1+e^-|x|)
        vFloat y = u*-.00853924826f+.0440897867f;
        y = y*u-.107681952f;
        y = y*u+.177452594f;
        y = y*u-.244954705f;
        y = y*u+.332754821f;
        y = y*u-.499974042f;
        y = y*u+.999999821f;
        y = y*u;
        v_if (x > 0.f) { y += x; }
        v_endif;
        y *= load(0, 2);
        v_if (y > floor) { y = floor; }
        v_endif;
        store(0, 0, y*524288.f);
        x = 1.f+exponential(-load(0, 1));
        y = sfpi::approx_recip(x);
        y = y*(2.f-x*y);
        store(0, 1, y*(2.f-x*y));
    }
    end_vectors();
}

// The rows from `rows` on are not there. They can have anything, also what is not a number, and become 0.
inline void blank(uint32_t tiles, uint32_t rows) {
    for (uint32_t t = 0; t < tiles; ++t) {
        begin_vectors(t);
        for (uint32_t g = rows/4; g < 8; ++g)
            for (uint32_t k = 0; k < 4; ++k) {
                vFloat x = load(0, at(g, k));                   // vConstTileId is twice the lane: the column in the bits 1..3, the row above them
                v_if ((sfpi::vConstTileId >> 4) >= static_cast<int>(rows)-static_cast<int>(4*g)) { x = 0.f; }
                v_endif;
                store(0, at(g, k), x);
            }
    }
    end_vectors();
}

#if NN_UPDATES == 3
// Column by column of k or v, the DST tiles 0..2 are those of the three updates, a row for every token r. The small rows 3r+u of 8 tokens go to
// tile 3, those of the next ones to tile 4 and so on. Of four tokens the rows of the three tiles are a, b, c.
inline void interleave() {
    begin_vectors();
    // The four columns of vectors have the same offsets in all three inputs and all four outputs. Move DST instead of computing addresses.
    for (uint32_t k = 0; k < 4; ++k) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t to = 3+g/2, first = g%2*3;
            {
                vFloat a = load(0, at(g, 0)), b = load(1, at(g, 0)), c = load(2, at(g, 0)), d = a, e = b, f = c, h = a, i = b;
                sfpi::subvec_transp(a, b, c, d, e, f, h, i);    // row by row: a0 b0 c0 a0, a1 b1 c1 a1, ... and b0 c0 a0 b0, b1 c1 a1 b1, ...
                v_if (sfpi::vConstTileId >= 48) { a = b; }
                v_endif;
                store(to, at(first, 0), a);                     // a0 b0 c0 a1
                v_if (sfpi::vConstTileId >= 32) { f = h; }
                v_endif;
                store(to, at(first+1, 0), f);                   // b1 c1 a2 b2
            }
            vFloat c = load(2, at(g, 0)), a = load(0, at(g, 0)), b = load(1, at(g, 0)), d = c, e = c, f = c, h = c, i = c;
            sfpi::subvec_transp(c, a, b, d, e, f, h, i);
            v_if (sfpi::vConstTileId >= 16) { b = d; }
            v_endif;
            store(to, at(first+2, 0), b);                       // c2 a3 b3 c3
        }
        sfpi::dst_reg += 1;
        if (k == 1) {                                          // on to the right faces
#pragma GCC unroll 3
            for (uint32_t i = 0; i < 3; ++i) sfpi::dst_reg += 2;
        }
    }
    end_vectors();
}
#endif

// DST tile 0: q k, 1: k k, 2: the decays. They become H and L, but for the diagonal of L and what is above it: nobody reads that. block: of the
// tile of tokens. In H and q it has rows of its own.
inline void weigh(uint32_t block) {
    begin_vectors();
#pragma GCC unroll 4
    for (uint32_t k = 0; k < 4; ++k) {
        const vFloat c = c_of_column(2, k);
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
            const uint32_t i = at(g, k);
            if (g/4 < k/2) {                                    // all of these rows are before the columns
                if constexpr (updates == 1) store(0, i, 0.f);
                continue;
            }
            const vFloat d = fading(c-c_of_row(2, g));
            store(1, i, load(1, i)*d*b_of_row(2, g));
            if constexpr (updates == 1) {
                vFloat x = nearest(load(0, i)*d, half_b);
                if (g/4 == k/2) {
                    const vInt ahead = (sfpi::vConstTileId & 14)-(sfpi::vConstTileId >> 4)+static_cast<int>(k%2-4*(g%4));
                    v_if (ahead > 0) { x = 0.f; }
                    v_endif;
                }
                store(0, i, x);
            }
        }
    }
    if constexpr (updates > 1)                                  // a token sees all of its small rows
        for (uint32_t g = 0; g < tokens/4; ++g)
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t i = at(block*(tokens/4)+g, k);
                vFloat x = load(0, i)*fading(c_of_column(2, k)-c_of_token(2, g));
                const vInt row = sfpi::vConstTileId >> 4;
                vInt ahead = (sfpi::vConstTileId & 14)-row+static_cast<int>(16*(k/2)+k%2-4*updates*g-(updates-1));
#pragma GCC unroll 4
                for (uint32_t u = 1; u < updates; ++u) ahead -= row;
                v_if (ahead > 0) { x = 0.f; }
                v_endif;
                store(0, i, nearest(x, half_b));
            }
    end_vectors();
}

// DST tile 0: (I+L)^-1, 2: the decays. Its columns times -b d go to tile 0, and times b/2 to tile 1: v is there twice.
inline void divide() {
    begin_vectors();
#pragma GCC unroll 4
    for (uint32_t k = 0; k < 4; ++k) {
        const vFloat b = b_of_column(2, k), d = fading(-c_of_column(2, k));
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
            const vFloat x = load(0, at(g, k))*b;
            store(1, at(g, k), nearest(x*.5f, half_b));
            store(0, at(g, k), nearest(-x*d, half_b));
        }
    }
    end_vectors();
}

// DST tiles 0..key-1: q, key: the decays. Each row of the block times d_j
inline void fade(uint32_t block) {
    const uint32_t first = block*(tokens/4);
    by_rows(first, tokens/4, [first](uint32_t moved) {
        const uint32_t from = updates == 1 ? 0 : at(1, 6, 0)+2*(moved/2%4-first%4);
        const vFloat d = fading(-sfpi::vFloat(sfpi::dst_reg[32*key+from-(updates == 1 ? 0 : moved)].mode<sfpi::DataLayout::F32>()));
#pragma GCC unroll 4
        for (uint32_t t = 0; t < key; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(t, at(0, k), load(t, at(0, k))*d);
    });
}

// DST tiles 0..value-1: the gate, value: half the scale of the norm, that of tile t in the rows 4t..4t+3
inline void scale() {
    begin_vectors();
    for (uint32_t t = 0; t < value; ++t)
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat x = load(value, at(t, k));
#pragma GCC unroll 8
            for (uint32_t g = 0; g < 8; ++g) store(t, at(g, k), load(t, at(g, k))*x);
        }
    end_vectors();
}
}  // namespace
#endif

namespace {
constexpr uint32_t one = 0x3f800000, root = NN_ROOT;                // 1.f and 1/sqrt(32 x key)

// What the projections gave for n columns, with their convolution and twice its SiLU. rows: that are there. length: that they get, if it is not 0
template<uint32_t n, uint32_t length = 0>
inline void mix(uint32_t out, uint32_t rows) {
    cb_wait_front(cb_in, n), cb_wait_front(cb_filter, 1), cb_wait_front(cb_past, 1);
    cb_reserve_back(out, n);
    tile_regs_acquire();
    copy_tiles(cb_in, 0, 0, n);
    more_tiles(cb_filter, 0, n, 1), more_tiles(cb_past, 0, n+1, 1);
    MATH((convolve(n)));
    MATH((activate<true>(n)));
    if constexpr (length != 0) MATH((unit_length<n, length>()));
    if (rows < 32) MATH((blank(n, rows)));
    pack_tiles(out, 0, n);
    cb_pop_front(cb_in, n), cb_pop_front(cb_filter, 1), cb_pop_front(cb_past, 1);
    cb_push_back(out, n);
}

#if NN_UPDATES == 3
// n columns of all updates, by token, become those of the blocks.
inline void order(uint32_t from, uint32_t out, uint32_t n) {
    cb_wait_front(from, updates*n);
    cb_reserve_back(out, blocks*n);
    for (uint32_t t = 0; t < n; ++t) {
        tile_regs_acquire();
        for (uint32_t u = 0; u < updates; ++u) copy_tiles(from, u*n+t, u, 1);
        MATH((interleave()));
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t b = 0; b < blocks; ++b) pack_tile<true>(updates+b, out, b*n+t);
        tile_regs_release();
    }
    cb_pop_front(from, updates*n);
    cb_push_back(out, blocks*n);
}
#endif

// The packet of block b of the tile of tokens, whose k and v are the b-th of their buffers. place: of the packet, in tiles
inline void make(uint32_t b, uint32_t place) {
    cb_wait_front(cb_decays, 1);
    UNPACK((stamp(3)));
    cb_reserve_back(cb_products, 1), cb_reserve_back(cb_lower, 1);
    tile_regs_acquire();
    reconfig_data_format(cb_k, cb_q);
    matmul_block_init(cb_q, cb_k, true, 1, 1, key);             // k is turned
    for (uint32_t i = 0; i < 2; ++i)
        for (uint32_t t = 0; t < key; ++t) matmul_block(i ? cb_k : cb_q, cb_k, i*b*key+t, b*key+t, i, true, 1, 1, key);
    copy_tiles(cb_decays, 0, 2, 1);
    MATH((weigh(b)));
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_products);
    pack_tile(0, cb_products);
    pack_reconfig_data_format(cb_lower);
    pack_tile(1, cb_lower);                                 // in BF16: of its numbers the solver takes one instruction less
    tile_regs_release();
    cb_push_back(cb_products, 1), cb_push_back(cb_lower, 1);

    cb_wait_front(cb_products, 1), cb_wait_front(cb_lower, 1);
    UNPACK((stamp(4)));
    cb_reserve_back(cb_inverse, 2);
    tile_regs_acquire();
    more_tiles(cb_one, 0, 1, 1);
    triangle_solve_tile_init();
    triangle_solve_tile<DataFormat::Float16_b>(cb_lower, 0, 1, 0);
    copy_tiles(cb_decays, 0, 2, 1);
    MATH((divide()));
    pack_tiles(cb_inverse, 0, 2);
    cb_push_back(cb_inverse, 2);

    // M and Z, and with them N and Y: products are rounded, and what cancels has to do that in M and Z
    cb_wait_front(cb_inverse, 2);
    UNPACK((stamp(5)));
    cb_reserve_back(cb_solved, 1);
    tile_regs_acquire();
    product(cb_inverse, 0, cb_k, b*key, key);
    pack_tiles(cb_packet, at_m, key);
    tile_regs_acquire();
    product<key == value>(cb_inverse, 1, cb_v, b*value, value);
    pack_tiles(cb_packet, at_z, value);
    cb_push_back(cb_solved, 1);                                 // only says that they are there
    cb_pop_front(cb_inverse, 2);
    cb_wait_front(cb_solved, 1);
    UNPACK((stamp(6)));
    tile_regs_acquire();
    copy_tiles(cb_q_exact, 0, 0, key);
    more_tiles(cb_decays, 0, key, 1);
    MATH((fade(b)));
    product(cb_products, 0, cb_packet, place+at_m, key);
    pack_tiles(cb_packet, at_n, key);
    tile_regs_acquire();
    product<key == value>(cb_products, 0, cb_packet, place+at_z, value);
    pack_tiles(cb_packet, at_y, value);
    cb_pop_front(cb_solved, 1), cb_pop_front(cb_products, 1), cb_pop_front(cb_lower, 1);

    turn(cb_k, b*key, cb_packet, at_w);
    cb_pop_front(cb_decays, 1);
}

// The packets of a head: `some` blocks, whose q, k and v are there. made: packets that this core has made so far
inline void make_all(uint32_t some, uint32_t made) {
    // The gate goes right to the packet, if there is only one.
    constexpr uint32_t gates = blocks > 1 ? cb_gates : cb_packet;
    cb_wait_front(cb_in, value);
    cb_reserve_back(gates, blocks > 1 ? value : packet);
    tile_regs_acquire();
    copy_tiles(cb_in, 0, 0, value);
    MATH((activate<NN_SILU>(value)));
#if NN_NORM_FIRST
    cb_wait_front(cb_norm, 1);
    copy_tiles(cb_norm, 0, value, 1);
    MATH((scale()));
#endif
    pack_tiles(gates, blocks > 1 ? 0 : at_gate, value);
    cb_pop_front(cb_in, value);
#if NN_NORM_FIRST
    cb_pop_front(cb_norm, 1);
#endif
    if constexpr (blocks > 1) {
        cb_push_back(cb_gates, value);
        cb_wait_front(cb_gates, value);
    }
    cb_wait_front(cb_v, blocks*value);
    UNPACK((stamp(2)));
    for (uint32_t b = 0; b < some; ++b) {
        if constexpr (blocks > 1) {
            cb_reserve_back(cb_packet, packet);
            tile_regs_acquire();
            copy_tiles(cb_gates, 0, 0, value);
            pack_tiles(cb_packet, at_gate, value);
        }
        make(b, (made+b)%packets*packet);
        cb_push_back(cb_packet, packet);
        PACK((stamp(1)));
    }
    cb_pop_front(cb_v, blocks*value);
    if constexpr (blocks > 1) cb_pop_front(cb_gates, value);
}
}  // namespace

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0);
    UNPACK((stamps(2)));
    PACK((stamps(4)));
    compute_kernel_hw_startup(cb_q, cb_k, cb_packet);
    rsqrt_tile_init();
    cb_wait_front(cb_one, 1), cb_wait_front(cb_count, 1);
    const uint32_t n = read_tile_value(cb_count, 0, 0);
    cb_pop_front(cb_count, 1);
    for (uint32_t i = me, made = 0; i < pieces(n); i += makers) {
        const uint32_t row = i/(heads/together), rows = n-row*32 < 32 ? n-row*32 : 32, some = blocks_of(row, n);
        cb_wait_front(cb_rate, together*some);
        UNPACK((stamp(1)));
        cb_reserve_back(cb_factor, together*some);
        tile_regs_acquire();
        copy_tiles(cb_rate, 0, 0, together*some);
        MATH((rates(together*some)));
        pack_tiles(cb_factor, 0, together*some);
        cb_pop_front(cb_rate, together*some);
        cb_push_back(cb_factor, together*some);

        mix<key, root>(cb_q, rows);
#if NN_UPDATES == 1
        mix<key, one>(cb_k, rows);
#else
        for (uint32_t u = 0; u < updates; ++u) {
            mix<key, one>(cb_k_mixed, rows);
            mix<value>(cb_v_mixed, rows);
        }
        order(cb_k_mixed, cb_k, key);
        order(cb_v_mixed, cb_v, value);
#endif
        cb_wait_front(cb_q, key), cb_wait_front(cb_k, blocks*key);
        if (row == last_row(n)) {                               // the slot gets k, too
            cb_reserve_back(cb_keys, blocks*key);
            for (uint32_t t = 0; t < blocks*key; t += key) {
                tile_regs_acquire();
                copy_tiles(cb_k_exact, t, 0, key);
                pack_tiles(cb_keys, t, key);
            }
            cb_push_back(cb_keys, blocks*key);
        }
        for (uint32_t f = 0; f < together; ++f, made += some) {
#if NN_UPDATES == 1
            mix<value>(cb_v, rows);
#endif
            make_all(some, made);
        }
        cb_pop_front(cb_q, key), cb_pop_front(cb_k, blocks*key);
    }
}
