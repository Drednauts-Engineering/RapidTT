#include "nn_mark.hpp"
#include "nn_tiles.hpp"
#include "nn_vectors.hpp"
#include "nn_gated_chunk.hpp"

// All three steps, and the sum that this core makes for its line. The products with the weights are in HiFi2, everything else in HiFi3.
//
// The thread that packs has the SFPU for itself: what a section needs of it is done there, while the math thread is at the products of the next section in
// the other half of DST, which has 4 tiles.
using namespace gated;

#ifdef TRISC_PACK
namespace {
using namespace vectors;
constexpr float eps = __builtin_bit_cast(float, static_cast<uint32_t>(NN_EPS));

// Tile 0 gets the sums of the rows of tile s in its vectors s.
inline void gather() {
    by_rows(0, 8, [](uint32_t) {
        const auto sum = [](uint32_t s) { return across(load(s, at(0, 0))+load(s, at(0, 1))+load(s, at(0, 2))+load(s, at(0, 3))); };
        const vFloat a = sum(0), b = sum(1), c = sum(2), d = sum(3);
        store(0, at(0, 0), a), store(0, at(0, 1), b), store(0, at(0, 2), c), store(0, at(0, 3), d);
    });
}

// DST tile 0: the sums of the squares. 1/rms, that of stream s in column 4s
inline void invert() {
    by_rows(0, 8, [](uint32_t) {
        vFloat y = load(0, at(0, 0));
#pragma GCC unroll 4
        for (uint32_t s = 1; s < 4; ++s) {
            const vFloat x = load(0, at(0, s));
            v_if ((sfpi::vConstTileId & 14) == static_cast<int>(4*s)) { y = x; }
            v_endif;
        }
        store(0, at(0, 0), nearest(inverse_root(y*(1.f/(32*parts))+eps), half_b));
    });
}

// The gates want z up a: then one of the coefficients below is a number that the SFPU has.
constexpr float a = .6210671559187881f;

// DST tile 0: n down. a times the SiLU of it, as the nearest number with the 7 bits that the FPU takes of it in HiFi2
inline void bend() {
    activate<true>(1);
    begin_vectors();
    const vInt half = 1 << 16, bits = 0xfffe0000;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) store(0, i, sfpi::as<vFloat>(sfpi::as<vInt>(nearest(load(0, i)*(.5f*a), half)) & bits));
    end_vectors();
}

// DST tile 0: n inject. Twice the sigmoid of it
inline void open() {
    activate<false>(1);
    begin_vectors();
    const vInt half = half_b;
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) store(0, i, nearest(load(0, i), half));
    end_vectors();
}

// Twice the sigmoid of u/a: 1+w with the sign of u, w = 1-1/q(|u|). (1+e^t)/2 is almost q(a t), a polynomial of degree 5: that is off by 1e-3 at most, and
// the reciprocal by 4e-3 of it. Two vectors of u at a time, tile s, times those of tile 2+s, are added to the registers 6 and 7.
template<uint32_t s>
inline void add_gated() {
    constexpr uint32_t u = row(32*s), m = row(32*(2+s)), c1 = p_sfpu::LCONST_0_8373;
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, u);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, u+row(1));
    TTI_SFPABS(0, 0, 2, 1);
    TTI_SFPABS(0, 1, 3, 1);
    TTI_SFPMAD(11, 2, 12, 4, 0);
    TTI_SFPMAD(11, 3, 12, 5, 0);
    TTI_SFPMAD(4, 2, 13, 4, 0);
    TTI_SFPMAD(5, 3, 13, 5, 0);
    TTI_SFPMAD(4, 2, 14, 4, 0);
    TTI_SFPMAD(5, 3, 14, 5, 0);
    TTI_SFPMAD(4, 2, c1, 4, 0);
    TTI_SFPMAD(5, 3, c1, 5, 0);
    TTI_SFPMAD(4, 2, unity, 4, 0);
    TTI_SFPMAD(5, 3, unity, 5, 0);
    TTI_SFPARECIP(0, 4, 4, 0);
    TTI_SFPARECIP(0, 5, 5, 0);
    TTI_SFPMAD(4, unity, unity, 4, 1);                          // 1-r
    TTI_SFPMAD(5, unity, unity, 5, 1);
    TTI_SFPSETSGN(0, 4, 0, 0);                                  // with the sign of u
    TTI_SFPSETSGN(0, 5, 1, 0);
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, m);
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, m+row(1));
    TTI_SFPMAD(0, 2, s ? 6 : zero, 6, 0);
    TTI_SFPMAD(1, 3, s ? 7 : zero, 7, 0);
    TTI_SFPMAD(unity, 2, 6, 6, 0);
    TTI_SFPMAD(unity, 3, 7, 7, 0);
}

// DST tiles 0 and 1: z up for two streams, 2 and 3: scale n. Tile 0 becomes their part of the mix.
inline void mix() {
    begin_vectors();
    set_constant<11, 0x34fa>();                                 // .31103515625
    set_constant<12, 0xb8e8>();                                 // -.61328125
    set_constant<13, 0x3c73>();                                 // 1.1123046875
    set_constant<14, 0x35b4>();                                 // .3564453125
    for (uint32_t i = 0; i < 16; ++i) {
        add_gated<0>(), add_gated<1>();
        TTI_SFPSTORE(6, f32, ADDR_MOD_7, row(0));
        TTI_SFPSTORE(7, f32, ADDR_MOD_7, row(1));
        sfpi::dst_reg += 2;
    }
    restore_constant();
    end_vectors();
}
}  // namespace
#endif

namespace {
uint32_t places, tiles_of_row, mine;    // of this core: its places, the tiles of a row of the streams, the number of its sum

// Where row t is in a buffer with room for `room` of them, seen from row `first`, the first one that is still there. The buffer is a circle: a negative
// number, too, is the way to the right address.
inline uint32_t place_of(uint32_t t, uint32_t first, uint32_t room) { return (t%room-first%room)*tiles_of_row; }

uint32_t gone = 0;                      // rows that have left cb_new: they are in GDDR and have been normed

constexpr MathFidelity elements = NN_ELEMENTS == 4 ? MathFidelity::HiFi4 : MathFidelity::HiFi3;

// What the math thread has made of a section is there. Between this and give() the SFPU can have its turn: PACK((f()))
inline void end_section() {
    tile_regs_commit();
    tile_regs_wait();
}

// The first n tiles of DST go to these places of a buffer.
inline void give(uint32_t cb, uint32_t to, uint32_t n) {
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    pack_reconfig_data_format(cb);
    for (uint32_t t = 0; t < n; ++t) pack_tile<true>(t, cb, to+t);
    tile_regs_release();
}

// The streams take y. The second step has not had the row before yet.
inline void write(uint32_t t) {
    if constexpr (adds) cb_wait_front(cb_take, ys*pages);
    if constexpr (ys != 0) cb_wait_front(cb_y, ys*places);
    if constexpr (!begins) cb_wait_front(cb_h, tiles_of_row);
    cb_reserve_back(cb_new, tiles_of_row);
    for (uint32_t c = 0; c < places; ++c) {
        tile_regs_acquire();
        if constexpr (begins) {
            tiles::copy(cb_y, c, 0, 1);
            end_section();
            pack_reconfig_data_format(cb_new);
            for (uint32_t s = 0; s < streams; ++s) pack_tile<true>(0, cb_new, c*streams+s);
            tile_regs_release();
        } else {
            tiles::copy(cb_h, c*streams, 0, streams);
            if constexpr (adds) {
                tiles::times<elements, BroadcastType::COL>(cb_y, cb_take);
                for (uint32_t j = 0; j < ys; ++j)
                    for (uint32_t s = 0; s < streams; ++s) tiles::multiply<elements, BroadcastType::COL>(cb_y, cb_take, j*places+c, j*pages+s, s);
            }
            end_section();
            give(cb_new, c*streams, streams);
        }
    }
    cb_push_back(cb_new, tiles_of_row);
    PACK((note(0, t)));
    if constexpr (stores && reads) {
        cb_reserve_back(cb_fresh, 1);
        cb_push_back(cb_fresh, 1);
    }
    if constexpr (ys != 0) cb_pop_front(cb_y, ys*places);
    if constexpr (adds) cb_pop_front(cb_take, ys*pages);
    if constexpr (!begins) cb_pop_front(cb_h, tiles_of_row);
    if constexpr (!reads) return;

    const uint32_t from = place_of(t, gone, late);
    cb_wait_front(cb_new, (t+1-gone)*tiles_of_row);
    cb_reserve_back(cb_squares, 1);
    tile_regs_acquire();
    tiles::times<elements>(cb_new, cb_new);
    for (uint32_t i = 0; i < tiles_of_row; ++i) tiles::multiply<elements>(cb_new, cb_new, from+i, from+i, i%streams);
    end_section();
    PACK((gather()));
    give(cb_squares, 0, 1);
    cb_push_back(cb_squares, 1);
}

// DST tile 0: the sum of what the cores of the line have
inline void add_up() {
    cb_wait_front(cb_shares, wide);
    tile_regs_acquire();
    if constexpr (wide%2) tiles::copy(cb_shares, 0, 0, 1);
    reconfig_data_format(cb_shares, cb_shares);
    add_init(cb_shares, cb_shares, true);
    for (uint32_t i = wide%2; i < wide; i += 2) add_tiles(cb_shares, cb_shares, i, i+1, 0);
}

inline void add_squares() {
    add_up();
    cb_reserve_back(cb_inverse, 1);
    end_section();
    PACK((invert()));
    give(cb_inverse, 0, 1);
    cb_push_back(cb_inverse, 1);
    cb_pop_front(cb_shares, wide);
}

inline void add_parts() {
    add_up();
    const uint32_t cb = mine <= rank ? cb_mixed : cb_taken;
    cb_reserve_back(cb, 1);
    end_section();
    if (mine <= rank) PACK((bend()));
    else PACK((open()));
    give(cb, 0, 1);
    cb_push_back(cb, 1);
    cb_pop_front(cb_shares, wide);
}

inline void norm(uint32_t t) {
    cb_wait_front(cb_factors, pages);
    cb_reserve_back(cb_normed, tiles_of_row);
    const uint32_t new_at = place_of(t, gone, late);
    tiles::times<elements, BroadcastType::COL>(cb_new, cb_factors);
    for (uint32_t i = 0; i < tiles_of_row; i += streams) {
        tile_regs_acquire();
        for (uint32_t s = 0; s < streams; ++s) tiles::multiply<elements, BroadcastType::COL>(cb_new, cb_factors, new_at+i+s, s, s);
        end_section();
        give(cb_normed, i, streams);
    }
    cb_push_back(cb_normed, tiles_of_row);
    cb_pop_front(cb_factors, pages);
    // The next row needs room.
    while (gone+late <= t+2 && gone <= t) {
        if constexpr (stores) {                                 // they have been copied to GDDR
            cb_wait_front(cb_saved, 1);
            cb_pop_front(cb_saved, 1);
        }
        cb_pop_front(cb_new, tiles_of_row);
        ++gone;
    }

    const uint32_t from = t ? place_of(t, t-1, 2) : 0;
    cb_wait_front(cb_normed, (1+(t > 0))*tiles_of_row);
    cb_wait_front(cb_down, tiles_of_row*rank);
    if constexpr (takes) cb_wait_front(cb_inject, tiles_of_row);
    cb_reserve_back(cb_parts, sums);
    for (uint32_t q = 0; q < rank; q += 4) {
        const uint32_t n = rank-q < 4 ? rank-q : 4;
        tile_regs_acquire();
        tiles::product(cb_normed, from, cb_down, q, n, tiles_of_row, rank);
        end_section();
        give(cb_parts, q, n);
    }
    if constexpr (takes) {
        tile_regs_acquire();
        tiles::product(cb_normed, from, cb_inject, 0, 1, tiles_of_row);
        end_section();
        give(cb_parts, rank, 1);
    }
    cb_push_back(cb_parts, sums);
}

inline void read(uint32_t t) {
    cb_wait_front(cb_z, rank), cb_wait_front(cb_up, tiles_of_row*rank), cb_wait_front(cb_scale, places);
    cb_reserve_back(cb_halves, 2*places);
    for (uint32_t i = 0; i < 2*places; ++i) {                   // two streams of a place
        const uint32_t c = i/2, s = i%2*2;
        tile_regs_acquire();
        tiles::product(cb_z, 0, cb_up, c*streams*rank+s, 2, rank, streams);
        tiles::times<elements, BroadcastType::ROW>(cb_normed, cb_scale);
        for (uint32_t j = 0; j < 2; ++j) tiles::multiply<elements, BroadcastType::ROW>(cb_normed, cb_scale, c*streams+s+j, c, 2+j, s+j);
        end_section();
        PACK((mix()));
        give(cb_halves, i, 1);
    }
    cb_push_back(cb_halves, 2*places);
    cb_wait_front(cb_halves, 2*places), cb_reserve_back(cb_x, places);
    reconfig_data_format(cb_halves, cb_halves);
    add_init(cb_halves, cb_halves);
    for (uint32_t c = 0; c < places; c += 4) {
        const uint32_t n = places-c < 4 ? places-c : 4;
        tile_regs_acquire();
        for (uint32_t i = 0; i < n; ++i) add_tiles(cb_halves, cb_halves, 2*(c+i), 2*(c+i)+1, i);
        end_section();
        give(cb_x, c, n);
    }
    cb_push_back(cb_x, places), cb_pop_front(cb_halves, 2*places);
    PACK((note(8, t)));
    cb_pop_front(cb_z, rank), cb_pop_front(cb_normed, tiles_of_row);
}
}  // namespace

void kernel_main() {
    const uint32_t line = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1), rows = first_row(line+1)-first_row(line);
    places = first_place(column+1)-first_place(column), tiles_of_row = streams*places, mine = column;
    compute_kernel_hw_startup(cb_new, cb_new, cb_new);
    PACK((addr_mod_t{}.set(ADDR_MOD_7)));
    PACK((llk_math_sfpu_init_once()));
    for (uint32_t t = 0; t < rows+2*reads; ++t) {
        UNPACK((note(0, t)));
        if (t < rows) write(t);
        if constexpr (!reads) continue;
        const bool middle = t >= 1 && t <= rows;
        if (middle) norm(t-1);
        if (t < rows && mine == 0) add_squares();
        if (t >= 2) read(t-2);
        if (middle && mine >= 1 && mine <= sums) add_parts();
    }
    UNPACK((nn::mark(15)));
}
