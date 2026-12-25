// A layer from behind its attention to before that of the next one (nn/patches.py). x stays in L1 for both parts:
//     NN_BEHIND:  x += a @ out        x += activation(norm(x) @ up) @ down
//     NN_BEFORE:  q, k = turned(norm(x) @ qk)         v = norm(x) @ v
//
// No norm is computed. norm(x) is (x-mean)/s, and a matrix takes the mean away by itself if the mean of each of its columns is 0 (nn/patches.py). So
// x goes into the products as it is, their biases get s as an input, and the thread that packs multiplies what comes out with 1/s.
#include "nn_patch.hpp"

namespace {
using namespace patch;
constexpr uint32_t cb_a = 0, cb_x = 2, cb_u = 4, cb_scale = 5, cb_there = 11, cb_added = 12, cb_same = 13, cb_one = 14, cb_turns = 15, cb_out = 16,
                   cb_turned = 17, cb_done = 18;
constexpr bool behind = NN_BEHIND, before = NN_BEFORE, gated = NN_GATED;
using F = Activation<NN_ACTIVATION>;
constexpr uint32_t heads = NN_HEADS, head = NN_HEAD, inner = NN_INNER;                          // tiles: of all heads, of one, inside of the MLP
constexpr uint32_t inputs = width+bias;                                                         // of a matrix behind a norm, and tiles of a row of x
constexpr uint32_t room = together*NN_ROOM;                                                      // tiles of cb_a and of cb_u
static_assert(together == 1 || abreast*inputs+Stream::held <= Stream::room-NN_BLOCK, "multiply_kept() would wait for weights that have no room");
constexpr auto ROUGH = MathFidelity::LoFi, EXACT = MathFidelity::HiFi3;                         // EXACT: for the squares of x
constexpr MathFidelity of(uint32_t matrix) { return NN_LOFI >> matrix & 1 ? ROUGH : fidelity; }
constexpr auto FRONT = of(0), OUT = of(1), UP = of(2), DOWN = of(3);                            // LOFI of nn/patches.py

// cb_same has tiles with ones on their diagonal and tiles of zeros. A product with them adds its other factor to DST: two tiles to two, both of two
// tiles to each of two, or the sum of a row to all of its columns. ONE is the input of the biases behind a and u.
constexpr uint32_t APART = 0, TOGETHER = 3, SUM = 7, ONE = 8;

#ifdef TRISC_MATH
// DST tile 0: x @ x', with the squares of the rows on its diagonal. 1: the sums of the rows, in all columns. 2: ones on the diagonal. Then tile 1
// has the sums in its even columns, and in the odd ones of the left half numbers that make the squares together, as add_to_sums() leaves them.
inline void collect() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
        const uint32_t even = at(g, g/4*2), odd = even+1;
        vFloat squares = load(even)*load(64+even);
        squares = load(odd)*load(64+odd)+squares;
        store(32+at(g, 1), squares);
    }
    _llk_math_eltwise_sfpu_done_();
}

// Then tile 0 has s in all columns, in two parts that the FPU takes whole, the smaller one in the right half. Tiles 1 and 2: 1/s, two parts as well.
inline void finish(float eps) {
    constexpr float share = 1.f/(32*width);
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < 8; ++g) {
        vFloat square = across(load(32+at(g, 1)))*share;
        if constexpr (centered) {
            const vFloat mean = load(32+at(g, 0))*share;        // it stands in every column
            square = square-mean*mean;
        }
        square = square+eps;
        const vFloat scale = ckernel::sfpu::_calculate_sqrt_body_<false, true>(square), most = seven_bits(scale), rest = scale-most;
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            store(32+at(g, k), most);
            store(64+at(g, k), rest);
        }
        const vFloat s = square*scale, large = seven_bits(s), small = s-large;
#pragma GCC unroll 2
        for (uint32_t k = 0; k < 2; ++k) {
            store(at(g, k), large);
            store(at(g, 2+k), small);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

#ifdef TRISC_PACK
// DST tiles 0 and 1: queries or keys, 2 and 3: the angles that belong to them. The numbers of a pair are neighbours, with the cos of their angle
// in the even column and its sin in the odd one.
inline void turn() {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 2
    for (uint32_t t = 0; t < 2; ++t) {
#pragma GCC unroll 8
        for (uint32_t g = 0; g < 8; ++g) {
#pragma GCC unroll 2
            for (uint32_t k = 0; k < 4; k += 2) {
                const uint32_t even = 32*t+at(g, k), odd = 32*t+at(g, k+1);
                const vFloat a = load(even), b = load(odd), cos = load(64+even), sin = load(64+odd);
                vFloat x = b*sin, y = a*sin;
                x = a*cos-x;
                y = b*cos+y;
                store(even, x);
                store(odd, y);
            }
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

// 1/s of row r in all columns of DST tiles 2 and 3, for what is in tiles 0 and 1
template <MathFidelity F>
inline void scales(uint32_t r) { product::add<F, abreast>(cb_scale, cb_same, 2*r, TOGETHER, 2, 2); }

// A row of x @ the next two columns of a matrix. All rows of a pass need the same weights, so only the last one gives them back.
template <MathFidelity F>
inline void multiply_x(uint32_t r, uint32_t rows, Stream& weights) {
    if (r+1 < rows) multiply_kept<F>(cb_x, r*inputs, weights, inputs);
    else multiply<F>(cb_x, inputs, 1, weights, inputs, r*inputs);
}

// So many tiles of DST, as soon as the SFPU is done with them
inline void pack(uint32_t tiles, uint32_t cb, uint32_t to = 0) {
    PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
    for (uint32_t i = 0; i < tiles; ++i) pack_tile<true>(i, cb, to+i);
    tile_regs_release();
}

// x += what is in cb @ the next matrix, in the columns [first, last). The packer adds in L1. there: the old x comes from GDDR meanwhile
template <bool there, MathFidelity F>
inline void onto_x(uint32_t cb, uint32_t tiles, uint32_t rows, Stream& weights, uint32_t first, uint32_t last) {
    multiply_init<F>(cb);
    pack_reconfig_data_format(cb_x);
    pack_reconfig_l1_acc(1);
    for (uint32_t c = first; c < last; c += 2) {
        if constexpr (there) await(cb_there);
        tile_regs_acquire();
        multiply<F>(cb, tiles, rows, weights, tiles);
        if constexpr (bias) multiply<F>(cb_same, 0, rows, weights, 1, ONE);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t r = 0; r < rows; ++r)
            for (uint32_t i = 0; i < 2; ++i) pack_tile<true>(2*r+i, cb_x, r*inputs+c+i);
        tile_regs_release();
        if constexpr (!there) mark(cb_done);                    // nothing more comes to these
    }
    pack_reconfig_l1_acc(0);
}

// The s of every row of x goes to the tile behind the row, and 1/s to cb_scale. Every group of cores takes the squares of its own columns, and
// meanwhile the others get these.
inline void measure(uint32_t rows, uint32_t group, uint32_t first, uint32_t last, float eps) {
    mark(cb_added);                                             // the packer is done with x
    if constexpr (groups > 1) mark(cb_part);
    await(cb_added);
    MATH((alone()));
    rsqrt_tile_init();
    pack_reconfig_data_format(groups > 1 ? cb_sums : cb_x);
    cb_reserve_back(groups > 1 ? cb_sums : cb_scale, groups > 1 ? together*groups : 2*together);
    const auto keep = [&](uint32_t r) {                         // what finish() has made
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 2; ++i) pack_tile<true>(1+i, cb_scale, 2*r+i);
        if constexpr (bias) pack_tile<true>(0, cb_x, r*inputs+width);
        tile_regs_release();
    };
    for (uint32_t r = 0; r < rows; ++r) {
        const auto all = [=](auto add) {
            for (uint32_t c = first; c < last; c += 16) add(r*inputs+c, last-c < 16 ? last-c : 16);
        };
        tile_regs_acquire();
        reconfig_data_format_srca(cb_weights, cb_x);
        product::begin<EXACT, 1>(cb_x, cb_x, true);
        all([](uint32_t c, uint32_t n) { product::add<EXACT, 1>(cb_x, cb_x, c, c, n); });
        reconfig_data_format_srca(cb_x, cb_weights);
        product::begin<ROUGH, 1>(cb_x, cb_same, false, 0);      // the same tile for every input
        if constexpr (centered) all([](uint32_t c, uint32_t n) { product::add<ROUGH, 1>(cb_x, cb_same, c, SUM, n, 1); });
        product::add<ROUGH, 1>(cb_one, cb_same, 0, APART, 1, 2);
        MATH((collect()));
        if constexpr (groups > 1) {
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(1, cb_sums, r*groups+group);
            tile_regs_release();
        } else {
            MATH((finish(eps)));
            keep(r);
        }
    }
    if constexpr (groups > 1) {
        cb_push_back(cb_sums, together*groups);
        cb_wait_front(cb_sums, together*groups);
        await(cb_whole);                                        // the columns of the others
        meet();
        reconfig_data_format_srca(cb_weights, cb_sums);
        copy_init(cb_sums);
        pack_reconfig_data_format(cb_x);
        cb_reserve_back(cb_scale, 2*together);
        for (uint32_t r = 0; r < rows; ++r) {
            tile_regs_acquire();
            copy_tile(cb_sums, r*groups, 1);
            for (uint32_t g = 1; g < groups; ++g) {
                copy_tile(cb_sums, r*groups+g, 0);
                MATH((add_group()));
            }
            MATH((finish(eps)));
            keep(r);
        }
        cb_pop_front(cb_sums, together*groups);
        reconfig_data_format_srca(cb_sums, cb_weights);
    }
    cb_push_back(cb_scale, 2*together);
    cb_wait_front(cb_scale, 2*together);
}

// cb_turned: the angles of every row times its 1/s, once for the queries and once for the keys
inline void angles(uint32_t rows) {
    cb_wait_front(cb_turns, together*head);
    multiply_init<ROUGH>(cb_turns);                             // two numbers of seven bits times ones
    cb_reserve_back(cb_turned, 2*together*head);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t i = 0; i < head; ++i) {
            tile_regs_acquire();
            product::add<ROUGH, abreast>(cb_turns, cb_same, r*head+i, APART, 1);
            scales<ROUGH>(r);
            tile_regs_commit();
            tile_regs_wait();
            PACK((round_tiles<7, true>(1)));
            PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
            for (uint32_t k = 0; k < 2; ++k) pack_tile<true>(0, cb_turned, (2*r+k)*head+i);
            tile_regs_release();
        }
    }
    cb_push_back(cb_turned, 2*together*head);
    cb_wait_front(cb_turned, 2*together*head);
    cb_pop_front(cb_turns, together*head);
}
}  // namespace

void kernel_main() {
    const uint32_t group = group_of(me()), passes = common(PASSES), tiles = record(group, TILES);
    const uint32_t first = record(group, X), last = record(group, X+1), from = record(group, U), to = record(group, U+1);
    const uint32_t queries = 2*head*(record(group, HEADS+1)-record(group, HEADS));              // and keys: tiles that this group computes
    const float eps = __builtin_bit_cast(float, common(EPSILON));
    compute_kernel_hw_startup<SrcOrder::Reverse>(behind ? cb_a : cb_x, cb_weights, cb_x);
    sfpu_for_packer();
    Stream weights{cb_weights};
    for (uint32_t pass = 0; pass < passes; ++pass) {
        cb_wait_front(cb_rows, 1);
        const uint32_t rows = read_tile_value(cb_rows, 0, 0);
        cb_pop_front(cb_rows, 1);
        if (rows == none) return;
        if (!rows) {
            weights.skip(tiles);
            continue;
        }
        if constexpr (behind) {
            // a and u have the same place in L1, one after the other
            cb_wait_front(cb_a, room);
            onto_x<true, OUT>(cb_a, heads, rows, weights, first, last);
            cb_pop_front(cb_a, room);
            reconfig_data_format_srcb(cb_a, cb_x);
            measure(rows, group, first, last, eps);
            multiply_init<UP>(cb_x);
            pack_reconfig_data_format(cb_u);
            PACK((activation_init<F>()));
            cb_reserve_back(cb_u, room);
            for (uint32_t c = from; c < to; c += gated ? 1 : 2) {
                for (uint32_t r = 0; r < rows; ++r) {
                    tile_regs_acquire();
                    multiply_x<UP>(r, rows, weights);
                    scales<UP>(r);
                    tile_regs_commit();
                    tile_regs_wait();
                    PACK((activate<F, gated, true>(2)));
                    pack(gated ? 1 : 2, cb_u, r*inner+c);
                }
            }
            cb_push_back(cb_u, room);
            cb_wait_front(cb_u, room);
            meet();
            cb_pop_front(cb_scale, 2*together);
            reconfig_data_format_srcb(cb_x, cb_u);
            onto_x<false, DOWN>(cb_u, inner, rows, weights, first, last);
            cb_pop_front(cb_u, room);
            reconfig_data_format_srcb(cb_u, before ? cb_x : cb_a);
        } else {
            for (uint32_t c = first; c < last; c += 2) await(cb_there);
        }
        if constexpr (before) {
            measure(rows, group, first, last, eps);
            if (queries) angles(rows);
            multiply_init<FRONT>(cb_x);
            pack_reconfig_data_format(cb_out);
            const auto give = [&] {                             // two tiles for the kernel that writes
                pack(2, cb_out);
                cb_push_back(cb_out, 2);
            };
            for (uint32_t c = 0; c < queries; c += 2) {
                for (uint32_t r = 0; r < rows; ++r) {
                    tile_regs_acquire();
                    multiply_x<FRONT>(r, rows, weights);
                    product::add<FRONT, abreast>(cb_turned, cb_same, 2*r*head+c%(2*head), APART, 2, 2);
                    tile_regs_commit();
                    cb_reserve_back(cb_out, 2);
                    tile_regs_wait();
                    PACK((turn()));
                    give();
                }
            }
            for (uint32_t c = 0; c < heads && group+1 == groups; c += 2) {
                for (uint32_t r = 0; r < rows; ++r) {
                    tile_regs_acquire();
                    multiply_x<FRONT>(r, rows, weights);
                    scales<FRONT>(r);
                    tile_regs_commit();
                    cb_reserve_back(cb_out, 2);
                    tile_regs_wait();
                    PACK((round_tiles<5, true>(2)));            // as many bits as LoFi sees in the attention
                    give();
                }
            }
            if (queries) cb_pop_front(cb_turned, 2*together*head);
            cb_pop_front(cb_scale, 2*together);
            if constexpr (behind) reconfig_data_format_srcb(cb_x, cb_a);
        }
        weights.end();
        cb_wait_front(cb_x, together*inputs);
        cb_pop_front(cb_x, together*inputs);
    }
}
