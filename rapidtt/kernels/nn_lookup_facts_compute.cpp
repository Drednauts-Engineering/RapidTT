#include "nn_lookup_prepare.hpp"
#include "nn_lookup_facts.hpp"

using namespace lookup;

#ifdef TRISC_MATH
namespace {
// The keys of a block. DST tiles 0..3: its projections for the index, 4: the scale of the norm, that of tile t in the rows 4t..4t+3, and
// its bias 16 rows below. 5 and 6: cos and sin. The keys go to the rows from `place` on.
inline void keys(uint32_t place, float eps) {
    begin();
    if constexpr (every == 4) {
        // Every four rows are a group, and make one key: the mean, normed. All of them have it first. It turns by the first of them.
#pragma GCC unroll 1
        for (uint32_t g = 0; g < groups; ++g) {
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 4*key_tiles; ++i) store(i/4, at(g, i%4), down(load(i/4, at(g, i%4)))*.25f);
            vFloat sum = 0.f;
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 4*key_tiles; ++i) {
                const vFloat x = load(i/4, at(g, i%4));
                sum = x*x+sum;
            }
            const vFloat inverse = inverse_root(across(sum)*(1.f/(32*key_tiles))+eps);
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 4*key_tiles; ++i) store(i/4, at(g, i%4), load(i/4, at(g, i%4))*load(4, at(i/4, i%4))*inverse);
#pragma GCC unroll 1
            for (uint32_t k = 0; k < 4; ++k) {
                store(5, at(g, k), first_row(load(5, at(g, k))));
                store(6, at(g, k), first_row(load(6, at(g, k))));
                const vFloat a = load(0, at(g, k)), b = load(1, at(g, k)), cos = load(5, at(g, k)), sin = load(6, at(g, k));
                store(0, at(g, k), a*cos-b*sin);
                store(1, at(g, k), b*cos+a*sin);
            }
        }
        // The keys of four groups become four rows.
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 4*key_tiles; ++i)
#pragma GCC unroll 1
            for (uint32_t half = 0; half < 2; ++half) {
                vFloat a = load(i/4, at(4*half, i%4)), b = load(i/4, at(4*half+1, i%4));
                vFloat c = load(i/4, at(4*half+2, i%4)), d = load(i/4, at(4*half+3, i%4));
                {
                    vFloat e = 0.f, f = 0.f, g = 0.f, h = 0.f;
                    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
                }
                store(7, 2*(i%4)+half, a);
                if (i%4 == 3 && half) {                     // The rows of all groups of this tile have been read.
#pragma GCC unroll 1
                    for (uint32_t k = 0; k < 8; ++k) {
                        const vFloat x = load(7, k);
                        store(i/4, at(place/4+k%2, k/2), x);
                    }
                }
            }
    } else {
#pragma GCC unroll 1
        for (uint32_t g = 0; g < groups; ++g) {             // less the mean of the numbers, and with a bias
            vFloat sum = 0.f, squares = 0.f;
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 4*key_tiles; ++i) sum += load(i/4, at(g, i%4));
            const vFloat mean = across(sum)*(1.f/(32*key_tiles));
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 4*key_tiles; ++i) {
                const vFloat x = load(i/4, at(g, i%4))-mean;
                store(i/4, at(g, i%4), x);
                squares = x*x+squares;
            }
            const vFloat inverse = inverse_root(across(squares)*(1.f/(32*key_tiles))+eps);
#pragma GCC unroll 1
            for (uint32_t i = 0; i < 4*key_tiles; ++i) {
                vFloat x = load(i/4, at(g, i%4))*inverse;
                // The scales of a tile are in all of its four rows.
                store(i/4, at(g, i%4), x*load(4, at(i/4, i%4))+load(4, at(4+i/4, i%4)));
            }
        }
    }
    end();
}
}  // namespace
#endif

namespace {
// Eight tiles as they are
inline void convert() {
    pack_reconfig_data_format(cb_packed);
    copy_from(cb_raw);
    cb_wait_front(cb_raw, tiles);
    tile_regs_acquire();
    for (uint32_t t = 0; t < tiles; ++t) copy_tile(cb_raw, t, t);
    pack_to(cb_packed, 0, tiles);
    cb_pop_front(cb_raw, tiles);
}
}  // namespace

void kernel_main() {
    const uint32_t me = core();
    const Chunk chunk;
    const uint32_t blocks = (chunk.n+31)/32;
    const float eps = number(NN_COMMONS-1);
    if (me >= blocks*kv && cores-1-me >= blocks) return;
    compute_kernel_hw_startup(cb_raw, cb_packed);
    rsqrt_tile_init();
    for (uint32_t i = me; i < blocks*kv; i += cores) {
#if NN_NORM
        prepare<tiles>(cb_raw, cb_scale, cb_turns, cb_inverse, cb_packed, eps);
#else
        convert();
#endif
        convert();
    }
    for (uint32_t b = cores-1-me; b < blocks; b += cores) {
        pack_reconfig_data_format(cb_key);
        cb_wait_front(cb_part, key_tiles), cb_wait_front(cb_key_scale, 1);
        tile_regs_acquire();
        copy_from(cb_part);
        for (uint32_t t = 0; t < key_tiles; ++t) copy_tile(cb_part, t, t);
        copy_from(cb_key_scale);
        copy_tile(cb_key_scale, 0, 4);
#if NN_NORM
        cb_wait_front(cb_key_turns, 2);
        copy_from(cb_key_turns);
        copy_tile(cb_key_turns, 0, 5), copy_tile(cb_key_turns, 1, 6);
        cb_pop_front(cb_key_turns, 2);
#endif
        MATH((keys(place_of((chunk.start/32+b)), eps)));
        pack_to(cb_key, 0, key_tiles);
        cb_pop_front(cb_part, key_tiles);
    }
}
