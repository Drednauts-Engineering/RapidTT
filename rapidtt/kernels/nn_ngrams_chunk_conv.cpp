#include "nn_tiles.hpp"
#include "nn_vectors.hpp"
#include "nn_ngrams_math.hpp"
#include "nn_ngrams_chunk.hpp"

// The convolution of the normed values, and all that the streams get.
using namespace ngrams_chunk;

#ifdef TRISC_MATH
namespace {
using sfpi::vFloat;
using vectors::at, vectors::load, vectors::store, vectors::row, vectors::f32, vectors::zero;

// ---- the convolution over the rows r, r-3, r-6 and r-9 ----
// DST tile 4 has the rows, 5 those before them, 3 the taps, the oldest in the rows 0..3. Tile 4 gets the sums. Four vectors, turned (SFPTRANSP), are the
// rows q, q+4, q+8, q+12 for q = 0..3. So those that begin d vectors earlier have rows q-4d and so on, and each of the four rows of an output needs
// one row of them. The sums are in the registers 4 to 7, which turn, too: so everything turns once more before the next vectors come.
template<int m, uint32_t k>                                         // vector m of the 8 columns k, below 0 in the tile before
constexpr uint32_t of_rows() { return row(m < 0 ? 32*5+at(8+m, k) : 32*4+at(m, k)); }

template<int m, uint32_t k>
inline void four() {
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, (of_rows<m, k>()));
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, (of_rows<m+1, k>()));
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, (of_rows<m+2, k>()));
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, (of_rows<m+3, k>()));
    TTI_SFPTRANSP(0, 0, 0, 0);
}

template<int g, uint32_t k>
inline void filter() {
    four<g, k>();
    TTI_SFPMUL(3, 14, zero, 7, 0);
    TTI_SFPMUL(0, 14, zero, 4, 0);
    TTI_SFPMUL(1, 14, zero, 5, 0);
    TTI_SFPMUL(2, 14, zero, 6, 0);
    TTI_SFPMAD(0, 13, 7, 7, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    four<g-1, k>();
    TTI_SFPMAD(1, 13, 4, 4, 0);
    TTI_SFPMAD(2, 13, 5, 5, 0);
    TTI_SFPMAD(3, 13, 6, 6, 0);
    TTI_SFPMAD(1, 12, 7, 7, 0);
    TTI_SFPMAD(0, 12, 6, 6, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    four<g-2, k>();
    TTI_SFPMAD(2, 12, 4, 4, 0);
    TTI_SFPMAD(3, 12, 5, 5, 0);
    TTI_SFPMAD(1, 11, 6, 6, 0);
    TTI_SFPMAD(2, 11, 7, 7, 0);
    TTI_SFPMAD(0, 11, 5, 5, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    four<g-3, k>();
    TTI_SFPMAD(3, 11, 4, 4, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(4, f32, ADDR_MOD_7, (of_rows<g, k>()));
    TTI_SFPSTORE(5, f32, ADDR_MOD_7, (of_rows<g+1, k>()));
    TTI_SFPSTORE(6, f32, ADDR_MOD_7, (of_rows<g+2, k>()));
    TTI_SFPSTORE(7, f32, ADDR_MOD_7, (of_rows<g+3, k>()));
}

template<uint32_t k, uint32_t tap = 0>
inline void set_taps() {
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, (row(32*3+at(tap, k))));
    TTI_SFPCONFIG(0, 11+tap, 0);
    if constexpr (tap < 3) set_taps<k, tap+1>();
}

template<uint32_t k = 0>
inline void convolve() {
    set_taps<k>();
    filter<4, k>();                                             // the lower half first: it needs what stands above it
    filter<0, k>();
    if constexpr (k < 3) convolve<k+1>();
}

// DST tile 0: stream s, 1: the value, 2: the factors, 4: twice the SiLU of the convolution
template<uint32_t s>
inline void add_all() {
    vectors::by_rows(0, 8, [](uint32_t) {
        const vFloat a = sfpu_rows::of_stream<s>(load(2, at(0, 0)));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat x = load(1, at(0, k))*a+load(0, at(0, k));
            store(0, at(0, k), load(4, at(0, k))*.5f+x);
        }
    });
}
}  // namespace
#endif

namespace {
uint32_t places, tiles_of_row;

// The streams take the values and their convolution.
inline void add(uint32_t t) {
    const uint32_t now = t%2 ? -tiles_of_row : tiles_of_row;    // from the row before, which is still there: the buffer is a circle
    cb_wait_front(cb_before, 2*tiles_of_row), cb_wait_front(cb_h, tiles_of_row), cb_wait_front(cb_value, places), cb_wait_front(cb_factors, 1);
    cb_wait_front(cb_taps, streams*places);
    cb_reserve_back(cb_out, tiles_of_row);
    for (uint32_t c = 0; c < places; ++c)
        for (uint32_t s = 0; s < streams; ++s) {
            const uint32_t i = streams*c+s;
            tile_regs_acquire();
            tiles::copy(cb_h, i, 0, 1);
            tiles::copy(cb_value, c, 1, 1);
            tiles::copy(cb_before, now+i, 4, 1);
            tiles::copy(cb_before, i, 5, 1);
            tiles::copy(cb_factors, 0, 2, 1);
            tiles::copy(cb_taps, i, 3, 1);
            MATH((vectors::begin_vectors(), convolve()));
            MATH((vectors::activate<true>(1, 4)));
            if (s == 0) MATH((add_all<0>()));
            else if (s == 1) MATH((add_all<1>()));
            else if (s == 2) MATH((add_all<2>()));
            else MATH((add_all<3>()));
            tiles::pack(cb_out, i, 1);
        }
    cb_push_back(cb_out, tiles_of_row);
}
}  // namespace

void kernel_main() {
    const uint32_t column = get_arg_val<uint32_t>(1);
    places = first_place(column+1)-first_place(column), tiles_of_row = streams*places;
    compute_kernel_hw_startup(cb_h, cb_h, cb_out);
    rsqrt_tile_init();
    cb_wait_front(cb_rows, 1);
    const uint32_t rows = read_tile_value(cb_rows, 0, 0);
    for (uint32_t t = 0; t < rows; ++t) {
        add(t);
        cb_pop_front(cb_before, tiles_of_row), cb_pop_front(cb_h, tiles_of_row), cb_pop_front(cb_value, places), cb_pop_front(cb_factors, 1);
    }
}
