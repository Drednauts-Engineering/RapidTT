// What comes behind the layers (nn/patches.py), the rows of tokens from those of their patches:
//     t = the norms of four patches, one behind the other
//     t = activation(t @ join), with each of two or three matrices
//     t = norm(t), with some releases
// A pass has 32 tokens. The first input of every matrix is a tile of ones, for the bias.
#include "nn_patch.hpp"
#include "api/compute/pack_untilize.h"

namespace {
using namespace patch;
constexpr uint32_t cb_x = 0, cb_moves = 2, cb_u = 4, cb_out = 16;                      // and cb_h: t is in cb_h and cb_u in turns
constexpr uint32_t cell = NN_CELL, joins = NN_JOINS;                                    // patches of a token, and matrices
constexpr uint32_t outputs[] = {NN_OUTPUTS0, NN_OUTPUTS1, NN_OUTPUTS2}, kinds[] = {NN_KIND0, NN_KIND1, NN_KIND2};               // tiles; activations
constexpr uint32_t own = widest(width);                                                 // tiles of a row of patches that have room for this group
constexpr uint32_t before(uint32_t i) { return i%2 ? cb_u : cb_h; }                     // the inputs of matrix i
// Tiles that a buffer has, with that of the ones. Of what the last matrix gives a core has only the columns of its group.
constexpr uint32_t room(uint32_t cb) {
    uint32_t most = 0;
    for (uint32_t i = 0; i <= joins+NN_NORMED; ++i) {
        const uint32_t wide = i == 0 ? cell*width : i < joins ? outputs[i-1] : widest(outputs[joins-1]);
        if (before(i) == cb && wide > most) most = wide;
    }
    return 1+most;
}

// The columns of this group of t behind matrix i
template <uint32_t i>
inline void join(uint32_t group, Stream& weights) {
    constexpr uint32_t in = before(i), out = before(i+1), inputs = 1+(i ? outputs[(i+2)%3] : cell*width);
    constexpr bool more = i+1 < joins;
    constexpr bool bent = kinds[i] < 3;
    multiply_init(in);
    pack_reconfig_data_format(out);
    if constexpr (bent) { PACK((activation_init<Activation<kinds[i]>>())); }
    cb_reserve_back(out, room(out));
    const uint32_t from = part(outputs[i], group), to = part(outputs[i], group+1), first = more ? 0 : from;             // first: at tile 1
    for (uint32_t c = from; c < to; c += 2) {
        tile_regs_acquire();
        multiply(in, inputs, 1, weights, inputs);
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (bent) { PACK((activate<Activation<kinds[i]>, false, false>(2))); }
        else if constexpr (!more) { PACK((round_tiles<8>(2))); }
        PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU));
        for (uint32_t j = 0; j < 2; ++j) pack_tile<true>(j, out, 1+c-first+j);
        tile_regs_release();
    }
    cb_push_back(out, room(out));
    cb_wait_front(out, room(out));
    if (more) meet();
    cb_pop_front(in, room(in));
}
}  // namespace

void kernel_main() {
    const uint32_t group = group_of(me()), passes = common(PASSES), tiles = record(group, TILES);
    const uint32_t first = part(width, group), last = part(width, group+1);
    const float eps = __builtin_bit_cast(float, common(EPSILON));
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_moves, cb_h, cb_h);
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
        cb_reserve_back(cb_h, room(cb_h));
        for (uint32_t r = 0; r < cell; ++r) {
            cb_wait_front(cb_x, own);
            normalize<width, centered, 0, 1>(cb_x, [=](uint32_t, uint32_t c) { return c-first; },
                                             cb_h, [=](uint32_t, uint32_t c) { return 1+r*width+c; }, group, 1, first, last, eps, cb_h);
            cb_pop_front(cb_x, own);
        }
        cb_push_back(cb_h, room(cb_h));
        cb_wait_front(cb_h, room(cb_h));
        // Tile r of cb_h has 8 patches 0, 8 patches 1..., cell after cell. Tile j of the four in a column of t has 32 patches j. The rows get there by
        // a product with ones and zeros, column by column in the same place.
        cb_wait_front(cb_moves, cell*cell);                 // they stay. A core without rows never gets them
        product::begin<MathFidelity::HiFi2, 1>(cb_moves, cb_h, false, width);
        for (uint32_t c = first; c < last; ++c) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < cell; ++j) product::add<MathFidelity::HiFi2, 1>(cb_moves, cb_h, j*cell, 1+c, cell, j);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < cell; ++j) pack_tile<true>(j, cb_h, 1+j*width+c);
            tile_regs_release();
        }
        meet();
        reconfig_data_format_srca(cb_h, cb_weights);
        join<0>(group, weights);
        join<1>(group, weights);
        if constexpr (joins > 2) join<2>(group, weights);
        weights.end();
        constexpr uint32_t made = before(joins), y = NN_NORMED ? before(joins+1) : made, wide = outputs[joins-1];
        const uint32_t columns = part(wide, group+1)-part(wide, group);
        if constexpr (NN_NORMED) {
            const auto at = [](uint32_t, uint32_t c) { return 1+c; };
            cb_reserve_back(y, room(y));
            normalize<wide, false, 8, 1>(made, at, y, at, group, 1, 0, columns, __builtin_bit_cast(float, NN_LAST_EPS), cb_weights);
            cb_push_back(y, room(y));
            cb_wait_front(y, room(y));
            cb_pop_front(made, room(made));
        } else {
            reconfig_data_format_srca(cb_weights, y);
            copy_init(y);
        }
        pack_untilize_dest_init<2>(cb_out);
        for (uint32_t c = 0; c < columns; c += 2) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 2; ++j) copy_tile(y, 1+c+j, j);
            tile_regs_commit();
            cb_reserve_back(cb_out, 2);
            tile_regs_wait();
            pack_untilize_dest<2>(cb_out);
            tile_regs_release();
            cb_push_back(cb_out, 2);
        }
        pack_untilize_uninit(cb_out);
        cb_pop_front(y, room(y));
    }
}
