#pragma once
// The encoder of images on its own kernels (nn/patches.py): what the compute kernels of its programs share.
//
// The patches stay where they are: every core has a tile of 32 of them, or two, for a whole pass. The weights stream by, the same tiles to all
// cores, in the order in which they are used: two columns of a matrix at a time, input by input, the two tiles of an input side by side. So the
// sums of a product stay in DST from the first input to the last, in FP32, and nothing is added up in L1.
//
// The FPU takes all bits of a weight in BFP8 and seven of the other factor (HiFi2, nn_product.hpp). Or five of a weight in half of the time (LoFi): then
// tools/convert/vision.py has rounded these to five. A number in BFP8 has seven bits, and one in BF16 eight: what they lose on average the matrix makes up
// for (CUT of nn/patches.py).
//
// The last two inputs of a matrix with a bias are 1: their rows of weights are the bias, in two parts. The norms have neither scale nor bias. Both
// are in the matrix that follows them.
//
// With few patches, several groups of cores have all of them, and each computes a part of the columns (nn_patch_args.hpp).
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_unary/exp.h"          // for the SFPU on the thread that packs
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "nn_patch_args.hpp"
#include "nn_patch_sfpu.hpp"
#include "nn_product.hpp"

namespace patch {
inline uint32_t me() { return NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(); }      // the number of the core, as in nn_io.hpp
constexpr uint32_t together = NN_ROWS;              // tiles of patches of a core in a pass at most
constexpr uint32_t bias = NN_BIAS;                  // 1: the matrices have one
constexpr uint32_t chunk = 32;                      // tiles of the stream that are given back at once
constexpr uint32_t width = NN_WIDTH;                // tiles of x
constexpr bool centered = NN_CENTERED;              // the norm takes the mean away
constexpr uint32_t none = 0xffffffff;               // instead of a number of rows: this core has nothing to do

// Buffers of both programs. cb_part: the columns of this core are in a buffer, cb_whole: those of the other groups, too (nn_patch_rows.hpp)
constexpr uint32_t cb_weights = 1, cb_h = 3, cb_moments = 5, cb_part = 6, cb_rows = 7, cb_whole = 8, cb_sums = 10;

// ---- products ----------------------------------------------------------------------------------------------------------------------
// The weights of a pass come in blocks. at: tiles of this pass that were used. front: where the first tile is that is there, in the buffer
//
// cb_pop_front() would stop the unpackers until all that they had to do is done, and then the FPU has nothing to do for a while, behind every chunk. So a
// chunk is given back later. That the unpackers have taken the instructions of a product (its SEMGET, which wait_for_next_context() waits for) does not say
// that they have read its tiles: while the FPU waits for room in DST, the last ones stand in the queue of the unpackers, and a product can be as short as
// an input. With one chunk between them, new weights did come before the old ones were read, now and then, and some rows were wrong. With two, the
// unpackers have taken 32 more tiles behind the last one of a chunk before it goes, more than their queue has. kept: tiles that were used and are not
// given back yet
struct Stream {
    static constexpr uint32_t room = NN_BLOCK*NN_DEPTH, held = 2*chunk;
    uint32_t cb, at = 0, front = 0, kept = 0;

#ifdef TRISC_UNPACK
    inline LocalCBInterface& buffer() const { return get_local_cb_interface(cb); }
    inline bool there(uint32_t tiles) const {
        const uint32_t received = reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb)));
        return static_cast<uint16_t>(received-buffer().tiles_acked) >= kept+tiles;
    }
    // Everything that was used, as soon as the unpackers are through with it
    inline void give() {
        if (!kept) return;
        buffer().tiles_acked += kept;
        kept = 0;
        TT_SETDMAREG(0, buffer().tiles_acked, 0, LO_16(4));
        TTI_STALLWAIT(p_stall::STALL_THCON, p_stall::UNPACK);
        TT_STOREREG(4, reinterpret_cast<uint32_t>(get_cb_tiles_acked_ptr(cb)) >> 2 & 0x3ffff);
    }
#endif
    // So many tiles are there, behind those that were used
    inline void wait(uint32_t tiles) {
#ifdef TRISC_UNPACK
        if (there(tiles)) return;
        give();
        while (!there(tiles));
#endif
    }
    // Before the first product with another chunk: all but the last two go
    inline void turn() {
#ifdef TRISC_UNPACK
        if (kept <= held) return;
        wait_for_next_context(2);
        buffer().tiles_acked += kept-held;
        kept = held;
        reg_write(reinterpret_cast<uint32_t>(get_cb_tiles_acked_ptr(cb)), buffer().tiles_acked);
#endif
    }
    inline void drop() {
#ifdef TRISC_UNPACK
        auto& b = buffer();
        b.fifo_rd_ptr += chunk*b.fifo_page_size;
        if (b.fifo_rd_ptr >= b.fifo_limit) b.fifo_rd_ptr -= b.fifo_size;
        kept += chunk;
#endif
        front = (front+chunk)%room;
    }
    inline void next() {                            // nobody needs it. A core without a row must not keep the others waiting for its places
        wait(chunk);
        drop();
        UNPACK((give()));
        at += chunk;
    }
    inline void end() {                             // of the pass: what fills up its last block
        if (at%chunk) {
            drop();
            at += chunk-at%chunk;
        }
        while (at%NN_BLOCK) next();
        at = 0;
        UNPACK((give()));
    }
    inline void skip(uint32_t tiles) {              // a pass without a row for this core
        while (at < tiles) next();
        end();
    }
};

constexpr uint32_t abreast = 2;                     // columns of a matrix that are in DST at once
constexpr auto fidelity = static_cast<MathFidelity>(NN_PHASES);

// For all products with x until something else uses the unpackers or the FPU. They have the same fidelity
template <MathFidelity F = fidelity>
inline void multiply_init(uint32_t x) { product::begin<F, abreast>(x, cb_weights); }

// DST += rows x 2 tiles of x @ (the next two columns of a matrix). x: a buffer, stride: its tiles from one row to the next. first: of the inputs
template <MathFidelity F = fidelity>
inline void multiply(uint32_t x, uint32_t stride, uint32_t rows, Stream& weights, uint32_t inputs, uint32_t first = 0) {
    for (uint32_t k = 0; k < inputs;) {
        const uint32_t at = weights.at%chunk, left = (chunk-at)/abreast, steps = inputs-k < left ? inputs-k : left;
        if (at == 0) weights.wait(chunk), weights.turn();
        for (uint32_t r = 0; r < rows; ++r) product::add<F, abreast>(x, weights.cb, r*stride+first+k, at, steps, r*abreast);
        k += steps;
        weights.at += abreast*steps;
        if (weights.at%chunk == 0) weights.drop();
    }
}

// The same for one row, with tile x0 of x as the first input. The weights stay for another row, and can go on at the beginning of their buffer.
template <MathFidelity F = fidelity>
inline void multiply_kept(uint32_t x, uint32_t x0, Stream& weights, uint32_t inputs) {
    const uint32_t used = weights.at%chunk, edge = Stream::room-weights.front;
    weights.turn();
    for (uint32_t k = 0, steps; k < inputs; k += steps) {
        const uint32_t tile = used+abreast*k, left = (chunk-tile%chunk)/abreast;
        steps = inputs-k < left ? inputs-k : left;
        weights.wait(tile+abreast*steps);
        product::add<F, abreast>(x, weights.cb, x0+k, tile < edge ? tile : tile-Stream::room, steps);
    }
}

// Something is ready for another thread or processor: a buffer with a page and nothing in it.
inline void mark(uint32_t cb) {
    cb_reserve_back(cb, 1);
    cb_push_back(cb, 1);
}
inline void await(uint32_t cb) {
    cb_wait_front(cb, 1);
    cb_pop_front(cb, 1);
}

// All groups have done their columns of a buffer. Now every core gets all of them.
inline void meet() {
    if constexpr (groups > 1) {
        mark(cb_part);
        await(cb_whole);
    }
}

// Activations: x*Phi(x) = max(x, 0) - g(|x|), and x*sigmoid(x) alike. g(t) = t*max(1+slope*t, 0)^power*(a cubic polynomial of t), with the least
// largest error: 1.8e-4, 1.6e-4 and 9e-4
struct Gelu { static constexpr float slope = -0.232558146f, c[] = {0.495253235f, 0.100193962f, -0.172776073f, 0.034180522f};
              static constexpr uint32_t power = 4; };
struct GeluTanh { static constexpr float slope = -0.232558146f, c[] = {0.495792925f, 0.0969949141f, -0.167710647f, 0.0322915353f};
                  static constexpr uint32_t power = 4; };
struct Silu { static constexpr float slope = -0.0816326514f, c[] = {0.508098364f, 0.0609493218f, -0.0454223901f, 0.00616812659f};
              static constexpr uint32_t power = 8; };
template <uint32_t kind>                            // of nn/patches.py
using Activation = std::conditional_t<kind == 0, Silu, std::conditional_t<kind == 1, Gelu, GeluTanh>>;

#if defined(TRISC_MATH) || defined(TRISC_PACK)
// On the thread that packs, beside the next product. The constants stay in the SFPU until something else sets them, as a norm does.
template <class F>
inline void activation_init() {
    sfpi::vConstFloatPrgm0 = F::slope;
    sfpi::vConstFloatPrgm1 = F::c[3];
    sfpi::vConstFloatPrgm2 = F::c[2];
}

// So many tiles of DST. gated: the gates in the even ones, and the results take their places. scaled: everything times what is two tiles behind it
template <class F, bool gated, bool scaled>
inline void activate(uint32_t tiles) {
    for (uint32_t t = 0; t < tiles; t += 1+gated) {
        _llk_math_eltwise_sfpu_start_(t);
        const vFloat c0 = F::c[0], c1 = F::c[1];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 32; ++i) {
            vFloat x = load(0);
            if constexpr (scaled) x = x*load(64);
            const vFloat t = sfpi::abs(x);
            vFloat u = t*sfpi::vConstFloatPrgm0+vFloat(1.f), p = t*sfpi::vConstFloatPrgm1+sfpi::vConstFloatPrgm2;
            u = sfpi::max(u, vFloat(0.f));
            p = p*t+c1;
            u = u*u;
            p = p*t+c0;
            u = u*u;
            if constexpr (F::power == 8) u = u*u;
            p = p*u;
            vFloat y = sfpi::max(x, vFloat(0.f))-p*t;
            if constexpr (gated) {
                y = y*load(32);
                if constexpr (scaled) y = y*load(64);
            }
            store(0, y);
            sfpi::dst_reg++;
        }
        _llk_math_eltwise_sfpu_done_();
    }
}
#endif

// ---- norms -------------------------------------------------------------------------------------------------------------------------
#ifdef TRISC_MATH
// Both threads have one SFPU, and one set of registers in it. Before this one uses it, the other one has to be done with everything that it got.
inline void alone() {
    tensix_sync();
    while (semaphore_read(semaphore::MATH_PACK)) {}
}

// Every lane gets the sum of its row.
sfpi_inline vFloat across(vFloat x) {
    vFloat y = x;
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 4; ++i) y = sfpi::subvec_shflror1(y);
    x += y;
    y = sfpi::subvec_shflror1(x);
    y = sfpi::subvec_shflror1(y);
    x += y;
    return x+sfpi::subvec_shflror1(x);
}

// DST tile 0: numbers of the rows, 1: the sums of the rows so far, of their squares in the odd columns
inline void clear_sums() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 32
    for (uint32_t i = 0; i < 32; ++i) store(32+i, 0.f);
    _llk_math_eltwise_sfpu_done_();
}
template <bool centered>
inline void add_to_sums() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
        vFloat sum = load(32+at(g, 0)), squares = load(32+at(g, 1));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const vFloat x = load(at(g, k));
            if constexpr (centered) sum += x;
            squares = x*x+squares;
        }
        if constexpr (centered) store(32+at(g, 0), sum);
        store(32+at(g, 1), squares);
    }
    _llk_math_eltwise_sfpu_done_();
}
// DST tile 0: the sums over the columns of another group, tile 1: of those before
inline void add_group() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g)
#pragma GCC unroll 2
        for (uint32_t k = 0; k < 2; ++k) store(32+at(g, k), load(at(g, k))+load(32+at(g, k)));
    _llk_math_eltwise_sfpu_done_();
}
// Then tile 0: what the numbers of every row are multiplied with, and what is added to them then, 0 for an RMS norm. Each is the sum of two numbers
// in BF16, so that the tile has the format of x: those of the sum are in the even columns of the two halves, the others in the odd ones.
template <uint32_t wide, bool centered>
inline void finish_sums(float eps) {
    constexpr float share = 1.f/(32*wide);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
        vFloat mean = 0.f, square = across(load(32+at(g, 1)))*share;
        if constexpr (centered) {
            mean = across(load(32+at(g, 0)))*share;
            square = square-mean*mean;
        }
        const vFloat scale = ckernel::sfpu::_calculate_sqrt_body_<false, true>(square+eps), most = seven_bits(scale);
        store(at(g, 1), most);
        store(at(g, 3), scale-most);
        const vFloat shift = -mean*scale, much = seven_bits(shift);
        store(at(g, 0), much);
        store(at(g, 2), shift-much);
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

#ifdef TRISC_PACK
// DST tiles 0..n-1: numbers of the rows, 3: of finish_sums(). bits: to round them to so many, 0: the packer does it, to those of BF16
template <uint32_t bits, bool centered, uint32_t n>
inline void normalized() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
        const vFloat shift = load(96+at(g, 0))+load(96+at(g, 2)), scale = load(96+at(g, 1))+load(96+at(g, 3));
#pragma GCC unroll 3
        for (uint32_t t = 0; t < n; ++t) {
#pragma GCC unroll 2
            for (uint32_t k = 0; k < 4; k += 2) {           // two at a time: a product takes two clocks
                const uint32_t i = 32*t+at(g, k), j = 32*t+at(g, k+1);
                vFloat a = load(i), b = load(j);
                if constexpr (centered) a = a*scale+shift, b = b*scale+shift;
                else a = a*scale, b = b*scale;
                if constexpr (bits > 0) a = rounded<bits>(a), b = rounded<bits>(b);
                store(i, a);
                store(j, b);
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

// h = norm(x) in the columns [from, to) of this group. A row has `wide` tiles in all columns, and there are `most` rows at most. bits: as for
// normalized(). at_x, at_h: (row, column) -> where the tile is. h has room. before: the buffer that SrcA was set for. Then it is set for x, and the
// packer for h.
template <uint32_t wide, bool centered, uint32_t bits, uint32_t most, class From, class To>
inline void normalize(uint32_t x, From at_x, uint32_t h, To at_h, uint32_t group, uint32_t rows, uint32_t from, uint32_t to, float eps,
                      uint32_t before) {
    reconfig_data_format_srca(before, x);
    copy_init(x);
    MATH((alone()));
    rsqrt_tile_init();
    const uint32_t sums = groups > 1 ? cb_sums : cb_moments;
    pack_reconfig_data_format(sums);
    cb_reserve_back(sums, most*groups);
    for (uint32_t r = 0; r < rows; ++r) {
        tile_regs_acquire();
        MATH((clear_sums()));
        for (uint32_t c = from; c < to; ++c) {
            copy_tile(x, at_x(r, c), 0);
            MATH((add_to_sums<centered>()));
        }
        if constexpr (groups == 1) { MATH((finish_sums<wide, centered>(eps))); }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(groups > 1, sums, r*groups+group);
        tile_regs_release();
    }
    cb_push_back(sums, most*groups);
    cb_wait_front(sums, most*groups);
    if constexpr (groups > 1) {
        meet();
        reconfig_data_format_srca(x, cb_sums);
        copy_init(cb_sums);
        pack_reconfig_data_format(cb_moments);
        cb_reserve_back(cb_moments, most);
        for (uint32_t r = 0; r < rows; ++r) {
            tile_regs_acquire();
            copy_tile(cb_sums, r*groups, 1);
            for (uint32_t g = 1; g < groups; ++g) {
                copy_tile(cb_sums, r*groups+g, 0);
                MATH((add_group()));
            }
            MATH((finish_sums<wide, centered>(eps)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_moments, r);
            tile_regs_release();
        }
        cb_push_back(cb_moments, most);
        cb_wait_front(cb_moments, most);
        cb_pop_front(cb_sums, most*groups);
        reconfig_data_format_srca(cb_sums, x);
        copy_init(x);
    }
    pack_reconfig_data_format(h);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = from; c < to; c += 3) {
            const uint32_t n = to-c < 3 ? to-c : 3;
            tile_regs_acquire();
            for (uint32_t i = 0; i < n; ++i) copy_tile(x, at_x(r, c+i), i);
            copy_tile(cb_moments, r, 3);                    // it has the format of x
            tile_regs_commit();
            tile_regs_wait();
            if (n == 3) { PACK((normalized<bits, centered, 3>())); }
            else if (n == 2) { PACK((normalized<bits, centered, 2>())); }
            else { PACK((normalized<bits, centered, 1>())); }
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t i = 0; i < n; ++i) pack_tile<true>(i, h, at_h(r, c+i));
            tile_regs_release();
        }
    }
    cb_pop_front(cb_moments, most);
}

// The same for whole rows of x in cb_h, which has one tile more in a row, that of the bias.
template <uint32_t bits = 0>
inline void normalize(uint32_t x, uint32_t group, uint32_t rows, uint32_t from, uint32_t to, float eps, uint32_t before) {
    const auto at_x = [](uint32_t r, uint32_t c) { return r*width+c; };
    const auto at_h = [](uint32_t r, uint32_t c) { return r*(width+bias)+c; };
    cb_reserve_back(cb_h, together*(width+bias));
    normalize<width, centered, bits, together>(x, at_x, cb_h, at_h, group, rows, from, to, eps, before);
    cb_push_back(cb_h, together*(width+bias));
    cb_wait_front(cb_h, together*(width+bias));
}

// The SFPU for the thread that packs
inline void sfpu_for_packer() {
    PACK((addr_mod_t{}.set(ADDR_MOD_7)));
    PACK((llk_math_sfpu_init_once()));
}
}  // namespace patch
