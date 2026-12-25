#include "nn_gated.hpp"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "nn_sfpu.hpp"
#include "nn_vectors.hpp"
#if NN_PREFIX
#include "nn_sum.hpp"
#endif

using namespace gated;

#ifdef TRISC_MATH
namespace {
using namespace sfpu_rows;
constexpr uint32_t groups = NN_GROUPS;              // the first four rows only when the record is for one row
static_assert(groups*4 == rows || (groups == 1 && rows == 8));

constexpr uint32_t of_message(uint32_t b, uint32_t odd) { return 2*b+odd; }                // the vectors of a message, and of a quad
constexpr uint32_t of_quad(uint32_t s, uint32_t g) { return at(s/2, g, s%2); }

// The products with down and up are in HiFi2: the FPU takes all bits of the weights, but only 7 of the other operand and cuts off the rest. Of the streams
// that is .56 % on the average, so they are made larger by as much, which the product with inject takes back. z has no more bits: it is rounded to them.
constexpr float lost = 1.0056f;
constexpr int half = 1 << 16, seven = 0xfffe0000;

// ---- line cores ----------------------------------------------------------------------------------------------------------------------
// One handshake past the FPU for all four 8-row tiles. Use them in order: stream 3 overwrites the first vectors of the others.
sfpi_inline vFloat stream(uint32_t s, uint32_t g, uint32_t k) {
    return rows == 8 ? load(3, 8*s+4*(k/2)+2*g+k%2) : load(s, at(k/2, g, k%2));
}

template<uint32_t s>
inline void write_one() {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat t = load(5, rows == 8 ? 24+4*(s/2)+2*g+s%2 : of_quad(s, g));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k%2);
            vFloat h = stream(s, g, k);
            if constexpr (adds) h = load(4, i)*t+h;
            store(s, i, h);
            if constexpr (groups == 1) store(s, i+2, 0.f);
        }
    }
}

// DST tiles 0..3: the streams, 4: the update, 5: what they take of it
inline void write() {
    begin();
    write_one<0>(), write_one<1>(), write_one<2>(), write_one<3>();
    end();
}

inline void set() {
    begin();
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 4*groups; ++i) {
        const uint32_t k = at(i%4/2, i/4, i%2);
        const vFloat y = load(4, k);
        store(0, k, y), store(1, k, y), store(2, k, y), store(3, k, y);
        if constexpr (groups == 1) store(0, k+2, 0.f), store(1, k+2, 0.f), store(2, k+2, 0.f), store(3, k+2, 0.f);
    }
    end();
}

template<uint32_t s>
sfpi_inline vFloat square(uint32_t g) {
    vFloat x = load(s, at(0, g, 0));
    vFloat sum = x*x;
#pragma GCC unroll 3
    for (uint32_t k = 1; k < 4; ++k) {
        x = load(s, at(k/2, g, k%2));
        sum = x*x+sum;
    }
    return sum;
}

// x has the numbers of the rows 4g.. in every pair of lanes. They get their places in a vector of a message.
template<uint32_t g>
sfpi_inline void place(vFloat& all, vFloat x) {
    x += turned<4>(x);
    x += turned<2>(x);
    if constexpr (g%4 == 0) all = x;
    else put<g%4>(all, x);
}

template<uint32_t odd, uint32_t g>
sfpi_inline void squares_of(vFloat& all) {
    vFloat x = square<odd>(g);
    x += turned<1>(x);
    vFloat y = square<odd+2>(g);
    y += turned<1>(y);
    v_if ((sfpi::vConstTileId & 2) != 0) { x = y; }
    v_endif;
    place<g>(all, x);
}

template<uint32_t odd, uint32_t b>
inline void squares_block() {
    vFloat all;
    squares_of<odd, 4*b>(all);
    if constexpr (groups > 1) squares_of<odd, 4*b+1>(all);
    if constexpr (groups > 2) squares_of<odd, 4*b+2>(all), squares_of<odd, 4*b+3>(all);
    store(6, of_message(b, odd), all);
}

// DST tile 6: a message with the sums of the squares of the rows
inline void squares() {
    begin();
    squares_block<0, 0>(), squares_block<1, 0>();
    if constexpr (blocks > 1) squares_block<0, 1>(), squares_block<1, 1>();
    end();
}

template<uint32_t s>
inline void norm_one() {
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat a = load(4, of_quad(s, g))*lost;
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) store(s, at(k/2, g, k%2), stream(s, g, k)*a);
    }
}

// DST tiles 0..3: the streams, 4: 1/rms
inline void norm() {
    begin();
    norm_one<0>(), norm_one<1>(), norm_one<2>(), norm_one<3>();
    end();
}

template<uint32_t odd, uint32_t g>
sfpi_inline void takes_of(vFloat& all) {
    vFloat x = load(0, at(0, g, odd));
    v_if ((sfpi::vConstTileId & 12) == 4) { x = load(1, at(0, g, odd)); }
    v_endif;
    v_if ((sfpi::vConstTileId & 12) == 8) { x = load(2, at(0, g, odd)); }
    v_endif;
    v_if ((sfpi::vConstTileId & 12) == 12) { x = load(3, at(0, g, odd)); }
    v_endif;
    place<g>(all, x);
}

template<uint32_t b>
inline void takes_block() {
    vFloat even, odd;
    takes_of<0, 4*b>(even);
    if constexpr (groups > 1) takes_of<0, 4*b+1>(even);
    takes_of<1, 4*b>(odd);
    if constexpr (groups > 1) takes_of<1, 4*b+1>(odd);
    if constexpr (groups > 2) {
        takes_of<0, 4*b+2>(even), takes_of<0, 4*b+3>(even);
        takes_of<1, 4*b+2>(odd), takes_of<1, 4*b+3>(odd);
    }
    store(0, of_message(b, 0), even), store(0, of_message(b, 1), odd);          // where rows were that are done
}

// DST tiles 0..3: a stream times inject, of which the columns 4s..4s+3 are its own. Tile 0 becomes a message with what all of them give.
inline void takes() {
    begin();
    takes_block<0>();
    if constexpr (blocks > 1) takes_block<1>();
    end();
}

template<uint32_t s>
inline void scale_one() {
    const vFloat a = load(5, at(0, s, 0)), b = load(5, at(0, s, 1)), c = load(5, at(1, s, 0)), d = load(5, at(1, s, 1));
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat r = load(4, of_quad(s, g));
        store(s, at(0, g, 0), stream(s, g, 0)*(r*a));
        store(s, at(0, g, 1), stream(s, g, 1)*(r*b));
        store(s, at(1, g, 0), stream(s, g, 2)*(r*c));
        store(s, at(1, g, 1), stream(s, g, 3)*(r*d));
    }
}

// DST tiles 0..3: the streams, 4: 1/rms, 5: the scales of the norm, a row for each stream. It gets four: those of stream s are 4s..4s+3.
inline void scale() {
    begin();
#pragma GCC unroll 2
    for (uint32_t right = 0; right < 2; ++right) {
        vFloat a = load(5, at(right, 0, 0)), b = a, c = a, d = a, e = load(5, at(right, 0, 1)), f = e, g = e, h = e;
        sfpi::subvec_transp(a, b, c, d, e, f, g, h);
        store(5, at(right, 0, 0), a), store(5, at(right, 1, 0), b), store(5, at(right, 2, 0), c), store(5, at(right, 3, 0), d);
        store(5, at(right, 0, 1), e), store(5, at(right, 1, 1), f), store(5, at(right, 2, 1), g), store(5, at(right, 3, 1), h);
    }
    scale_one<0>(), scale_one<1>(), scale_one<2>(), scale_one<3>();
    // Tiles 4..7 share zero flags with the scaled streams in tiles 0..3. Clear their rows themselves, not the flags, for the FPU.
#pragma GCC unroll 8
    for (uint32_t g = 0; g < rows/4; ++g)
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k%2);
            store(4, i, 0.f), store(5, i, 0.f), store(6, i, 0.f), store(7, i, 0.f);
        }
    end();
}

// Two vectors, the even and the odd columns of four rows: twice the sigmoid of those of tile 4+s, which is 1+w with the sign of the number (nn_vectors.hpp,
// activate(), but q has degree 5: off by 1e-3 at most), times those of tile s. They are added to the registers 6 and 7.
template<uint32_t s>
inline void add_gated() {
    using vectors::f32, vectors::row;
    constexpr uint32_t u = row(32*(4+s)), m = row(32*s);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, u);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, u+row(1));
    TTI_SFPABS(0, 0, 0, 1);
    TTI_SFPABS(0, 1, 1, 1);
    TTI_SFPLOADI(2, sfpi::SFPLOADI_MOD0_FLOATA, 0x275c);        // .02874755859375
    TTI_SFPMAD(2, 1, 11, 3, 0);
    TTI_SFPMAD(2, 0, 11, 2, 0);
    TTI_SFPMAD(3, 1, 12, 3, 0);
    TTI_SFPMAD(2, 0, 12, 2, 0);
    TTI_SFPMAD(3, 1, 13, 3, 0);
    TTI_SFPMAD(2, 0, 13, 2, 0);
    TTI_SFPMAD(3, 1, 14, 3, 0);
    TTI_SFPMAD(2, 0, 14, 2, 0);
    TTI_SFPMAD(3, 1, 10, 3, 0);
    TTI_SFPMAD(2, 0, 10, 2, 0);
    TTI_SFPARECIP(0, 3, 5, 0);
    TTI_SFPARECIP(0, 2, 4, 0);
    TTI_SFPLOADI(0, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);        // 2
    TTI_SFPMAD(3, 5, 0, 3, 1);                                  // 2-q r
    TTI_SFPMAD(2, 4, 0, 2, 1);
    TTI_SFPMAD(3, 5, 10, 5, 1);                                 // 1-r (2-q r)
    TTI_SFPMAD(2, 4, 10, 4, 1);
    TTI_SFPLOAD(0, f32, ADDR_MOD_7, u);
    TTI_SFPLOAD(1, f32, ADDR_MOD_7, u+row(1));
    TTI_SFPSETSGN(0, 4, 0, 0);                                  // with the sign of u
    TTI_SFPSETSGN(0, 5, 1, 0);
    TTI_SFPLOAD(2, f32, ADDR_MOD_7, m);
    TTI_SFPLOAD(3, f32, ADDR_MOD_7, m+row(1));
    TTI_SFPMAD(0, 2, s ? 6 : vectors::zero, 6, 0);
    TTI_SFPMAD(1, 3, s ? 7 : vectors::zero, 7, 0);
    TTI_SFPMAD(10, 2, 6, 6, 0);
    TTI_SFPMAD(10, 3, 7, 7, 0);
}

// DST tiles 0..3: the streams, normed and scaled, 4..7: the gates before the sigmoid. Tile 0 becomes the sum of their products.
inline void mix() {
    begin();
    vectors::set_constant<11, 0xadd7>();                        // -.09124755859375
    vectors::set_constant<12, 0x3443>();                        // .266357421875
    vectors::set_constant<13, 0x3066>();                        // .137451171875
    vectors::set_constant<14, 0x3829>();                        // .52001953125
    for (uint32_t i = 0; i < 2*groups; ++i) {
        add_gated<0>(), add_gated<1>(), add_gated<2>(), add_gated<3>();
        TTI_SFPSTORE(6, vectors::f32, ADDR_MOD_7, vectors::row(0));
        TTI_SFPSTORE(7, vectors::f32, ADDR_MOD_7, vectors::row(1));
        if constexpr (groups == 1) {
            TTI_SFPSTORE(vectors::zero, vectors::f32, ADDR_MOD_7, vectors::row(2));
            TTI_SFPSTORE(vectors::zero, vectors::f32, ADDR_MOD_7, vectors::row(3));
        }
        sfpi::dst_reg += 2;
        if (rows == 8 && i+1 == groups) {                         // on to the right half, always at vector 8
#pragma GCC unroll 3
            for (uint32_t j = groups; j < 4; ++j) sfpi::dst_reg += 2;
        }
    }
    vectors::restore_constant();
    end();
}

// ---- the root ------------------------------------------------------------------------------------------------------------------------
// DST tile b: the sum of all tiles with messages for the rows 16b.. of the read. They are added up in place of the first message.
template<uint32_t b>
inline void total() {
    vFloat even = load(b, 0), odd = load(b, 1);
#pragma GCC unroll 16
    for (uint32_t v = 1; v < 16; ++v) even += load(b, 2*v), odd += load(b, 2*v+1);
    if constexpr (messages == 1) even *= .5f, odd *= .5f;           // add_up()
    store(b, 0, even), store(b, 1, odd);
}

// x has the numbers of stream `odd` in the even lanes, those of stream odd+2 in the others.
template<uint32_t odd, uint32_t g>
sfpi_inline void quad_of_rows(vFloat x) {
    const vFloat other = turned<1>(x);
    vFloat y = x;
    v_if ((sfpi::vConstTileId & 2) != 0) { y = other; }
    v_endif;
    store(2, of_quad(odd, g), y);
    y = other;
    v_if ((sfpi::vConstTileId & 2) != 0) { y = x; }
    v_endif;
    store(2, of_quad(odd+2, g), y);
}

// x has the rows 4g.. in the lanes 0, 1, 4, 5, and the four after them in the others.
template<uint32_t odd, uint32_t g>
sfpi_inline void quad_of_pair(vFloat x) {
    const vFloat other = turned<2>(x);
    vFloat y = x;
    v_if ((sfpi::vConstTileId & 4) != 0) { y = other; }
    v_endif;
    quad_of_rows<odd, g>(y);
    if constexpr (groups == 1) {
        store(2, of_quad(odd, 1), 0.f), store(2, of_quad(odd+2, 1), 0.f);
        return;
    }
    y = other;
    v_if ((sfpi::vConstTileId & 4) != 0) { y = x; }
    v_endif;
    quad_of_rows<odd, g+1>(y);
}

// DST tile 2 becomes the quad of a message. x: a vector of it.
template<uint32_t odd, uint32_t b>
sfpi_inline void quad(vFloat x) {
    const vFloat other = turned<4>(x);
    vFloat y = x;
    v_if ((sfpi::vConstTileId & 8) != 0) { y = other; }
    v_endif;
    quad_of_pair<odd, 4*b>(y);
    if constexpr (groups > 2) {
        y = other;
        v_if ((sfpi::vConstTileId & 8) != 0) { y = x; }
        v_endif;
        quad_of_pair<odd, 4*b+2>(y);
    }
}

template<uint32_t odd, uint32_t b>
inline void invert_one(float width, float eps) {
    const vFloat x = load(b, odd);
    quad<odd, b>(ckernel::sfpu::_calculate_sqrt_body_<false, true>(x*width+eps));
}

// DST tiles 0..: messages with the sums of the squares. Tile 2 becomes the quad of 1/rms.
inline void invert(float width, float eps) {
    begin();
    total<0>();
    if constexpr (blocks > 1) total<1>();
    invert_one<0, 0>(width, eps), invert_one<1, 0>(width, eps);
    if constexpr (blocks > 1) invert_one<0, 1>(width, eps), invert_one<1, 1>(width, eps);
    end();
}

template<uint32_t odd, uint32_t b>
inline void share_one() { quad<odd, b>(2.f*ckernel::sfpu::_sfpu_sigmoid_<true>(load(b, odd)*(1/lost))); }

// The same with the parts of the products with inject, tile 2 becomes the quad of what the streams take
inline void shares() {
    begin();
    total<0>();
    if constexpr (blocks > 1) total<1>();
    share_one<0, 0>(), share_one<1, 0>();
    if constexpr (blocks > 1) share_one<0, 1>(), share_one<1, 1>();
    end();
}

// ---- a column core -------------------------------------------------------------------------------------------------------------------
// DST tile 0 becomes silu of itself, in the bits that the FPU takes.
inline void activate() {
    begin();
#pragma GCC unroll 8
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat a = load(4, of_quad(0, g))*lost, b = load(4, of_quad(1, g))*lost;
        const vFloat c = load(4, of_quad(2, g))*lost, d = load(4, of_quad(3, g))*lost;
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t i = at(k/2, g, k%2);
            store(0, i, load(0, i)*a+load(1, i)*b+load(2, i)*c+load(3, i)*d);
        }
    }
    curve_init();
#pragma GCC unroll 16
    for (uint32_t n = 0; n < 2*groups; ++n) {
        const uint32_t i = at(n%2, n/2, 0);
        vFloat p, q;
        curve(p, q, load(0, i), load(0, i+1));
        vFloat x = load(0, i);
        store(0, i, x*(sfpi::copysgn(p, x)+sfpi::vConstFloatPrgm2));
        x = load(0, i+1);
        store(0, i+1, x*(sfpi::copysgn(q, x)+sfpi::vConstFloatPrgm2));
    }
    const sfpi::vInt by = half, bits = seven;
#pragma GCC unroll 32
    for (uint32_t n = 0; n < 4*groups; ++n) {
        const uint32_t i = at(n%4/2, n/4, n%2);
        store(0, i, sfpi::as<vFloat>((sfpi::as<sfpi::vInt>(load(0, i))+by) & bits));
    }
    end();
}
}  // namespace
#endif

namespace {
inline void streams_from(uint32_t cb) {
    if constexpr (rows == 8) {
        copy_from(cb_four);
        UNPACK((get_local_cb_interface(cb_four).fifo_rd_ptr = get_local_cb_interface(cb).fifo_rd_ptr));
        copy_tile(cb_four, 0, 3);
    } else {
        copy_from(cb);
        for (uint32_t s = 0; s < streams; ++s) copy_tile(cb, s, s);
    }
}

// These buffers never turn. Start unpacking an earlier page as soon as it has its stamp, without waiting for the last sender.
inline void await(uint32_t cb, uint32_t i, uint32_t bytes, uint32_t number) {
#ifdef TRISC_UNPACK
    const auto at = reinterpret_cast<volatile tt_l1_ptr uint32_t*>((get_local_cb_interface(cb).fifo_rd_ptr << cb_addr_shift)+i*(bytes+64)+bytes);
    do ckernel::invalidate_data_cache();
    while ((at[0]^number) | (at[4]^number) | (at[8]^number) | (at[12]^number));
#endif
}

// The sum of n tiles of a buffer in DST tile 0, or of n tiles after the other in as many of them. n: an even number, or 1. Then it is twice the tile.
template<uint32_t n, uint32_t sums = 1>
inline void add_up(uint32_t cb) {
    static_assert(n == 1 || n%2 == 0);
    reconfig_full_operand(cb, cb);
    add_init(cb, cb, true);
    cb_wait_front(cb, n*sums);
    for (uint32_t t = 0; t < sums; ++t)
        for (uint32_t i = 0; i < n; i += 2) add_tiles(cb, cb, n*t+i, n*t+(i+1)%n, t);
}

// The next products are a tile times a row of `wide` tiles of down or up. With 8 rows they go to the same 16 rows of DST again and again, and the FPU
// waits when it adds to rows that it has written less than six instructions before. With rows of their own for half of the inputs it would not, but then
// the sums would have another order than with 32 rows, and other last bits: what somebody gets must not depend on who else is there.
inline void rows_of(uint32_t x, uint32_t w, uint32_t wide) {
    reconfig_full_operand(w, x);
    matmul_block_init(x, w, 0, wide, 1, 1);
}

// Tile r of x times row r of down or up, added to the `wide` DST tiles from `to` on. number: of this read
inline void add_row(uint32_t number, uint32_t x, uint32_t w, uint32_t r, uint32_t wide, uint32_t to = 0) {
    uint32_t tile = r*wide;
#ifdef TRISC_UNPACK
    const uint32_t p = (w == cb_up ? pages : 0)+tile/page;
    const auto come = table(HERE+p);
    while (*come != number) ckernel::invalidate_data_cache();
#if NN_RING                                             // both buffers are the ring
    const uint32_t first = (get_common_arg_val<uint32_t>(NN_PREFIX+4)-get_common_arg_val<uint32_t>(NN_PREFIX+3))/NN_BLOCK;
    tile = (first+p)%(NN_RING/NN_BLOCK)*page+tile%page;
#endif
#endif
    matmul_block(x, w, r, tile, to, 0, wide, 1, 1);
}
}  // namespace

#if NN_ROLE == 0
// A line core
void kernel_main() {
    nn::mark(0);
#if NN_PREFIX
    compute_kernel_hw_startup(nn::sum::cb_part, nn::sum::cb_line);
    copy_init(nn::sum::cb_part);
    nn::sum::add();
    cb_reserve_back(cb_update, 1);
    cb_push_back(cb_update, 1);
    pack_reconfig_data_format(nn::sum::cb_line, cb_kept);
    pack_init(cb_kept);
    nn::mark(13);
#else
    compute_kernel_hw_startup(cb_state, cb_kept);
#endif
    tile_regs_acquire();
    if constexpr (updates) {
        cb_wait_front(cb_update, 1);
        copy_from(cb_update);
        copy_tile(cb_update, 0, 4);
    }
    if constexpr (NN_UPDATE != 2) {
        cb_wait_front(cb_state, streams+1);
        streams_from(cb_state);
        if constexpr (adds) {
            if constexpr (rows == 8) {            // the same for the quad behind them
                UNPACK((get_local_cb_interface(cb_four).fifo_rd_ptr += 1024 >> cb_addr_shift));
                copy_tile(cb_four, 0, 5);
            } else copy_tile(cb_state, streams, 5);
        }
        if constexpr (adds || rows == 8) MATH((write()));
    } else {
        MATH((set()));
    }
#if NN_READ
    MATH((squares()));
#endif
    tile_regs_commit();
    cb_reserve_back(cb_kept, streams);
    tile_regs_wait();
#if NN_READ
    cb_reserve_back(cb_squares, 1);
    pack_tile<true>(6, cb_squares, 0);
    cb_push_back(cb_squares, 1);
    cb_reserve_back(cb_send, streams);
    for (uint32_t s = 0; s < streams; ++s) pack_tile<true>(s, cb_send, s);
    cb_push_back(cb_send, streams);
#endif
    if constexpr (updates)
        for (uint32_t s = 0; s < streams; ++s) pack_tile<true>(s, cb_kept, s);
    tile_regs_release();
    cb_push_back(cb_kept, streams);
    nn::mark(1);
#if NN_READ
    uint32_t number = 0;
    UNPACK((number = next(2)));
#if NN_RING
    UNPACK((get_local_cb_interface(cb_down).fifo_rd_ptr = get_local_cb_interface(cb_up).fifo_rd_ptr = get_common_arg_val<uint32_t>(NN_PREFIX+3) >> cb_addr_shift));
#endif
    tile_regs_acquire();
    rows_of(cb_received, cb_down, rank);
    for (uint32_t s = 0; s < streams; ++s) {
        await(cb_received, s, 128*rows, number);
        if (!s) nn::mark(11);
        add_row(number, cb_received, cb_down, s, rank);
    }
    pack_reconfig_data_format(cb_kept, cb_part);
    pack_to(cb_part, 0, rank);
    nn::mark(3);

    pack_reconfig_data_format(cb_part, cb_normed);
    if constexpr (injects) {
        tile_regs_acquire();
        cb_wait_front(cb_kept, streams);
        streams_from(cb_kept);
        copy_from(cb_factors);
        cb_wait_front(cb_factors, 1);
        copy_tile(cb_factors, 0, 4);
        MATH((norm()));
        pack_to(cb_normed, 0, streams);
        nn::mark(2);

        cb_wait_front(cb_normed, streams);
        cb_wait_front(cb_inject, 1);
        tile_regs_acquire();
        // With all bits, for the cores have the time
        reconfig_full_operand(cb_inject, cb_normed);
        MATH((llk_math_matmul_init<MathFidelity::HiFi4, MM_THROTTLE>(cb_normed, cb_inject, 0)));
        UNPACK((llk_unpack_AB_matmul_init(cb_normed, cb_inject, 0)));
        for (uint32_t s = 0; s < streams; ++s) {
            UNPACK((llk_unpack_AB_matmul(cb_normed, cb_inject, s, 0)));
            MATH((llk_math_matmul<MathFidelity::HiFi4, MM_THROTTLE>(s)));
        }
        MATH((takes()));
        pack_to(cb_takes);
        nn::mark(5);
    }

    cb_wait_front(cb_scale, 1);
    cb_wait_front(cb_factors, 1);
    tile_regs_acquire();
    streams_from(cb_kept);                    // not normed: that would come through the FPU, with 10 bits
    copy_from(cb_factors);
    copy_tile(cb_factors, 0, 4);
    copy_from(cb_scale);
    copy_tile(cb_scale, 0, 5);
    MATH((scale()));
    nn::mark(6);
    pack_reconfig_data_format(cb_normed, cb_line);
    rows_of(cb_mix, cb_up, streams);
    for (uint32_t j = 0; j < rank; ++j) {
        if (j%batch == 0) cb_wait_front(cb_mix, j+batch);
        if (!j) nn::mark(7);
        add_row(number, cb_mix, cb_up, j, streams, 4);
    }
    nn::mark(8);
    MATH((mix()));
    pack_to(cb_line);
    nn::mark(9);
#endif
}
#elif NN_ROLE == 1
// The root
void kernel_main() {
    compute_kernel_hw_startup(cb_squares_in, cb_squares_in, cb_factors_out);
    rsqrt_tile_init();
    tile_regs_acquire();
    add_up<messages, blocks>(cb_squares_in);
    MATH((invert(get_common_arg_val<float>(NN_PREFIX+1), get_common_arg_val<float>(NN_PREFIX+2))));
    pack_to(cb_factors_out, 2);

    if constexpr (!injects) return;
    sigmoid_tile_init();
    tile_regs_acquire();
    add_up<messages, blocks>(cb_takes_in);
    MATH((shares()));
    pack_to(cb_take_out, 2);
}
#elif NN_ROLE == 2
// A column core
void kernel_main() {
    compute_kernel_hw_startup(cb_teams, cb_column);
    tile_regs_acquire();
    cb_wait_front(cb_factors, 1);
    copy_from(cb_factors);
    copy_tile(cb_factors, 0, 4);
    copy_from(cb_teams);
    uint32_t number = 0;
    UNPACK((number = next(2)));
    for (uint32_t s = 0; s < streams; ++s) {
        await(cb_teams, s, 128*rows, number);
        copy_tile(cb_teams, s, s);
    }
    nn::mark(10);
    MATH((activate()));
    pack_to(cb_column);
}
#else
// One stream and column
void kernel_main() {
    compute_kernel_hw_startup(cb_team, cb_team, cb_sum);
    tile_regs_acquire();
    uint32_t number = 0;
    UNPACK((number = next(2)));
    add_init(cb_team, cb_team, true);
    for (uint32_t i = 0; i < teams; i += 2) {
        await(cb_team, i, 64*rows, number);
        await(cb_team, i+1, 64*rows, number);
        add_tiles(cb_team, cb_team, i, i+1, 0);
    }
    nn::mark(12);
    pack_to(cb_sum);
}
#endif
