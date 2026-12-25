#include "nn_lookup_math.hpp"
#include "nn_lookup_write.hpp"

using namespace lookup;

#ifdef TRISC_MATH
namespace {
// DST tiles 0 and 1: the numbers that turn, each with the one at its place in the other tile. 2: cos in the rows 0..7 and sin in the rows
// 8..15, one for each of `rows` rows of the step. Tiles 3 and 4 get a vector for each of them.
template <uint32_t groups, uint32_t rows> inline void turn() {
    begin();
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 4*((rows+3)/4); ++i) {
        const uint32_t s = i/4;                             // four rows of the step
#pragma GCC unroll 2
        for (uint32_t sin = 0; sin < 2; ++sin) {
            vFloat a = load(2, at(2*sin+s, i%4)), b = a, c = a, d = a, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
            sfpi::subvec_transp(a, b, c, d, e, f, g, h);
            store(3+s, at(4*sin, i%4), a), store(3+s, at(4*sin+1, i%4), b);
            store(3+s, at(4*sin+2, i%4), c), store(3+s, at(4*sin+3, i%4), d);
        }
    }
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t row = g/(groups/rows);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat a = load(0, at(g, k)), b = load(1, at(g, k));
            const vFloat cos = load(3+row/4, at(row%4, k)), sin = load(3+row/4, at(4+row%4, k));
            store(0, at(g, k), a*cos-b*sin);
            store(1, at(g, k), b*cos+a*sin);
        }
    }
    end();
}

#if NN_CENTRED
// DST tiles 0..n-1: what this core has of x. Tile 0 gets the sums over the columns in every other column on its left, and those of the
// squares beside them.
inline void sum_up(uint32_t n) {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < line_rows/4; ++g) {
        vFloat sum = 0.f, squares = 0.f;
#pragma GCC unroll 1
        for (uint32_t t = 0; t < n; ++t) {
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) {
                const vFloat x = load(t, at(g, k));
                sum += x;
                squares = x*x+squares;
            }
        }
        store(0, at(g, 0), across(sum));
        store(0, at(g, 1), across(squares));
    }
    end();
}

// The sums of all cores for the rows of a block: nn_lookup_write.hpp says where they are in the DST tiles 0... Tile 2 gets 1/deviation in
// the rows of all heads of a row, in the first vector.
inline void deviations(float eps) {
    begin();
#pragma GCC unroll 1
    for (uint32_t i = 0; i < iq_rows; ++i) {
        vFloat sum = 0.f, squares = 0.f;
#pragma GCC unroll 1
        for (uint32_t v = 0; v < 4; ++v) {                  // four rows, a half of them
            const int32_t first = v/2*64+v%2*8;             // the core in the first lane. Lane l of row j has first+16j+l.
            const uint32_t from = at(i%4*2+v/2, v%2*2);
            vFloat a = load(i/4, from), b = load(i/4, from+1);
            v_if ((sfpi::vConstTileId & 48)+((sfpi::vConstTileId >> 1) & 7) >= int32_t(x_cores)-first) { a = 0.f, b = 0.f; }
            v_endif;
            sum += a, squares += b;
        }
        store(3, 0, across(sum)), store(3, 1, across(squares));
        store(3, 0, down(load(3, 0)));
        store(3, 1, down(load(3, 1)));
        const vFloat mean = load(3, 0)*(1.f/(32*x_tiles));
        const vFloat inverse = inverse_root(load(3, 1)*(1.f/(32*x_tiles))-mean*mean+eps);
#pragma GCC unroll 2
        for (uint32_t g = 0; g < asks/4; ++g) store(2, at(i*asks/4+g, 0), inverse);
    }
    end();
}

// DST tiles 0 and 1: queries, 2 and 3: what they get behind the norm, 4: deviations()
inline void centre() {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < iq_tall/4; ++g) {
        const vFloat inverse = load(4, at(g, 0));
#pragma GCC unroll 2
        for (uint32_t t = 0; t < 2; ++t)
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(t, at(g, k), load(t, at(g, k))*inverse+load(2+t, at(g, k)));
    }
    end();
}
#endif

// K of a quad. DST tile 0: tile t of the four positions in the rows 4t..4t+3, 2: the scale of the norm, likewise. 3: cos of the positions
// in the rows 0..3, sin in the rows 8..11
inline void key(float eps) {
    begin();
    vFloat sum = 0.f;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 4*tiles; ++i) {
        const vFloat x = load(0, at(i/4, i%4));
        sum = x*x+sum;
    }
    const vFloat inverse = inverse_root(across(sum)*(1.f/(32*tiles))+eps);
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 4*tiles; ++i) store(0, at(i/4, i%4), load(0, at(i/4, i%4))*load(2, at(i/4, i%4))*inverse);
#pragma GCC unroll 4
    for (uint32_t k = 0; k < 4; ++k) {
        const vFloat a = load(0, at(0, k)), b = load(0, at(1, k)), cos = load(3, at(0, k)), sin = load(3, at(2, k));
        store(0, at(0, k), a*cos-b*sin);
        store(0, at(1, k), b*cos+a*sin);
    }
    end();
}

// K and V of a quad from position `from` on, which the step does not have: a whole page is written, and nothing in it may be a wild number.
inline void clear(uint32_t from) {
    begin();
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 8*tiles; ++i) {
        vFloat x = load(i/32, i%32);
        v_if (sfpi::vConstTileId >= int32_t(16*from)) { x = 0.f; }
        v_endif;
        store(i/32, i%32, x);
    }
    end();
}

// The keys of a quad for the index. DST tile 0: the projections, tile t of the four positions in the rows 4t..4t+3. 1: the scale of the
// norm, likewise, and its bias 16 rows below. 2: cos and sin of the first position in the rows 0 and 8. The keys go to the tiles 4..7, the
// rows 4g..4g+3. If the quad is one group they all get its key.
inline void index_keys(uint32_t g, float eps) {
    constexpr uint32_t n = 4*key_tiles;                     // vectors
    begin();
    if constexpr (every == 4) {                             // the mean of the positions
#pragma GCC unroll 1
        for (uint32_t i = 0; i < n; ++i) store(0, at(i/4, i%4), down(load(0, at(i/4, i%4)))*.25f);
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 8; ++i) store(3, at(i/4*2, i%4), first_row(load(2, at(i/4*2, i%4))));
    } else {                                                // less the mean of the numbers
        vFloat sum = 0.f;
#pragma GCC unroll 1
        for (uint32_t i = 0; i < n; ++i) sum += load(0, at(i/4, i%4));
        const vFloat mean = across(sum)*(1.f/(32*key_tiles));
#pragma GCC unroll 1
        for (uint32_t i = 0; i < n; ++i) store(0, at(i/4, i%4), load(0, at(i/4, i%4))-mean);
    }
    vFloat sum = 0.f;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < n; ++i) {
        const vFloat x = load(0, at(i/4, i%4));
        sum = x*x+sum;
    }
    const vFloat inverse = inverse_root(across(sum)*(1.f/(32*key_tiles))+eps);
#pragma GCC unroll 1
    for (uint32_t i = 0; i < n; ++i) {
        vFloat x = load(0, at(i/4, i%4))*load(1, at(i/4, i%4))*inverse;
        if constexpr (every == 1) x += load(1, at(4+i/4, i%4));
        store(4+i/4, at(g, i%4), x);
    }
    if constexpr (every == 4) {
#pragma GCC unroll 1
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat a = load(4, at(g, k)), b = load(5, at(g, k)), cos = load(3, at(0, k)), sin = load(3, at(2, k));
            store(4, at(g, k), a*cos-b*sin);
            store(5, at(g, k), b*cos+a*sin);
        }
    }
    end();
}
}  // namespace
#endif

// A block of queries with `height` rows for `rows` rows of the step
template <uint32_t height, uint32_t rows, uint32_t n>
inline void prepare(uint32_t raw, uint32_t scale, uint32_t turns, uint32_t inverse, uint32_t out, float eps) {
    pack_reconfig_data_format<true>(inverse);
    copy_from(raw);
    cb_wait_front(raw, n);
    tile_regs_acquire();
    for (uint32_t t = 0; t < n; ++t) copy_tile(raw, t, t);
    MATH((lengths<height/4, n>(eps)));
    pack_to(inverse, 0, 1);

    pack_reconfig_data_format(inverse, out);
    cb_wait_front(inverse, 1), cb_wait_front(scale, 1), cb_wait_front(turns, 1);
    for (uint32_t first = 0, some = 2; first < n; first += some, some = n-2) {          // two tiles turn, the others do not
        tile_regs_acquire();
        copy_from(raw);
        for (uint32_t i = 0; i < some; ++i) copy_tile(raw, first+i, i);
        copy_from(inverse);
        copy_tile(inverse, 0, 6);
        copy_from(scale);
        copy_tile(scale, 0, 7);
        if (!first) MATH((norm<height/4, 2>(0)));
        else MATH((norm<height/4, n-2>(2)));
        if (!first) {
            copy_from(turns);
            copy_tile(turns, 0, 2);
            MATH((turn<height/4, rows>()));
        }
        pack_to(out, 0, some);
    }
}

#if NN_CENTRED
// The same for a block of queries for the index that come from behind a layer norm
inline void prepare_centred(float eps) {
    pack_reconfig_data_format<true>(cb_iq_inverse);
    copy_from(cb_all_sums);
    cb_wait_front(cb_iq_raw, key_tiles), cb_wait_front(cb_all_sums, sum_tiles), cb_wait_front(cb_iq_scale, key_tiles);
    tile_regs_acquire();
    for (uint32_t i = 0; i < sum_tiles; ++i) copy_tile(cb_all_sums, i, i);
    MATH((deviations(eps)));
    pack_to(cb_iq_inverse, 2, 1);

    pack_reconfig_data_format(cb_iq_inverse, cb_iq);
    cb_wait_front(cb_iq_inverse, 1);
    for (uint32_t first = 0; first < key_tiles; first += 2) {
        tile_regs_acquire();
        copy_from(cb_iq_raw);
        copy_tile(cb_iq_raw, first, 0), copy_tile(cb_iq_raw, first+1, 1);
        copy_from(cb_iq_scale);
        copy_tile(cb_iq_scale, first, 2), copy_tile(cb_iq_scale, first+1, 3);
        copy_from(cb_iq_inverse);
        copy_tile(cb_iq_inverse, 0, 4);
        MATH((centre()));
        pack_to(cb_iq, 0, 2);
    }
}
#endif

void kernel_main() {
    const uint32_t me = core(), mine = cores-1-me;
    const Rows rows;
    if (!rows.n) return;
    const float eps = number(1);
    compute_kernel_hw_startup(cb_fresh, cb_packed);
    rsqrt_tile_init();
    const uint32_t block = me-first_iq;
    const bool ask = queries && NN_INDEX && rows.any_chosen(), asks_here = ask && block < iq_blocks && block*iq_rows < rows.n;
#if NN_NORM
    if (queries && me < blocks*kv && me/kv*share < rows.n)
        prepare<tall, share, tiles>(cb_raw, cb_scale, cb_turns, cb_inverse, cb_queries, eps);
    if (asks_here) prepare<iq_tall, iq_rows, key_tiles>(cb_iq_raw, cb_iq_scale, cb_iq_turns, cb_iq_inverse, cb_iq, eps);
#endif
#if NN_CENTRED
    if (ask && me < x_cores) {
        const uint32_t n = least(x_each, x_tiles-me*x_each);
        pack_reconfig_data_format<true>(cb_sums);
        copy_from(cb_x);
        cb_wait_front(cb_x, x_each);
        tile_regs_acquire();
        for (uint32_t t = 0; t < n; ++t) copy_tile(cb_x, t, t);
        MATH((sum_up(n)));
        pack_to(cb_sums, 0, 1);
    }
    if (asks_here) prepare_centred(eps);
#endif
    if (facts) rows.quads([&](uint32_t quad, uint32_t r, uint32_t end) {
        const uint32_t last = rows.position(end-1);
        if (quad == mine/stored) {
            pack_reconfig_data_format<true>(cb_packed);
            copy_from(cb_fresh);
            cb_wait_front(cb_fresh, 2);
            tile_regs_acquire();
            copy_tile(cb_fresh, 0, 0), copy_tile(cb_fresh, 1, 1);
#if NN_NORM
            cb_wait_front(cb_scale, 1), cb_wait_front(cb_turns, 1);
            copy_from(cb_scale);
            copy_tile(cb_scale, 0, 2);
            copy_from(cb_turns);
            copy_tile(cb_turns, 0, 3);
            MATH((key(eps)));
#endif
            // Only a write starting at position 0 of a quad replaces the whole record (keep in nn_lookup_write_io.cpp).
            if (every == 4 && last%4 != 3 && rows.position(r)%4 == 0) MATH((clear(last%4+1)));
            pack_to(cb_packed, 0, 2);
        }
        if (quad == me-first_key && whole(last)) {
            pack_reconfig_data_format<true>(cb_key);
            cb_wait_front(cb_part, 1), cb_wait_front(cb_key_scale, 1);
            tile_regs_acquire();
            copy_from(cb_part);
            copy_tile(cb_part, 0, 0);
            copy_from(cb_key_scale);
            copy_tile(cb_key_scale, 0, 1);
            if (every == 4) {
                cb_wait_front(cb_key_turns, 1);
                copy_from(cb_key_turns);
                copy_tile(cb_key_turns, 0, 2);
            }
            MATH((index_keys(last/every%32/4, eps)));
            pack_to(cb_key, 4, key_tiles);
        }
    });
}
