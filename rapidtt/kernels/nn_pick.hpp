#pragma once
// The best words of every row, in a product whose outputs are words (nn/best.py): what a core computes in place of its part of the line.
//
// The sums of a group of columns are in DST. If one word is wanted, the SFPU finds the largest sum of a row, and of equal ones the first.
// The packer writes its key and its word to the place of the row, 64 bytes behind that of the row before. A second tile has the next group,
// and the processor of the packer keeps the better ones in the first. If more words are wanted, the packer writes the keys of all sums, and
// its processor puts the best ones into a list for each row. Either way what the last group has is left to nn_pick_io.hpp, which brings the
// cores together. With NN_BAR, for words that are not much worse than the first one, it only notes the largest key of every eight words (nn_best.hpp).
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "nn_best.hpp"
#include "nn_dense.hpp"
#include "nn_sfpu.hpp"

namespace pick {
constexpr uint32_t rows = NN_TALL ? 32 : 8;
constexpr uint32_t cb_lists = 18;
constexpr uint32_t rest = dense::columns%dense::width ? dense::columns%dense::width : dense::width;     // columns of the last group

// The words of a group of columns: the first one, and how many it has.
struct Words { uint32_t first, count; };
inline Words words(uint32_t at, uint32_t tiles) {
    const uint32_t card = NN_CARDS == 1 ? 0 : *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(0));
    const uint32_t self = NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(), first = 32*(self*dense::each+at);
    const uint32_t before = card*NN_WORDS, left = NN_VOCABULARY > before ? NN_VOCABULARY-before : 0;
    const uint32_t end = left < NN_WORDS ? left : NN_WORDS;             // the columns of this card that have a word
    return {before+first, end <= first ? 0 : end-first < 32*tiles ? end-first : 32*tiles};
}

#ifdef TRISC_MATH
using sfpi::vFloat;
using sfpi::vInt;
using sfpi::vSMag;
constexpr uint32_t sign = 1u << 31, lowest = ~0u;       // among the numbers

// Vector i of DST is i behind this row from now on. A tile has 64 rows, those of its right half behind 16 of the left one.
inline void go_to(uint32_t row) { TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, row); }
constexpr uint32_t vector(uint32_t i) { return NN_TALL || i < 4 ? i : i+4; }                    // those of a tile: as many as rows

sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vInt x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::I32>() = x; }
sfpi_inline vInt column() { return vInt(sfpi::vConstTileId) & 14; }     // of a lane in the vector of the even ones

// Behind the first `left` columns of these tiles there are no words.
inline void cut(uint32_t tiles, uint32_t left) {
    const vInt low = lowest;
    if (left%32) {
        go_to(left/32*64);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t right = vector(i)/8%2, odd = i%2;
            v_if (column() >= static_cast<int32_t>(left%32)-static_cast<int32_t>(16*right+odd)) { store(vector(i), low); }
            v_endif;
        }
    }
    for (uint32_t t = (left+31)/32; t < tiles; ++t) {
        go_to(64*t);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < rows; ++i) store(vector(i), low);
    }
}

sfpi_inline vInt key(vInt x) {
    v_if (x < 0) { x ^= INT32_MAX; }
    v_endif;
    return x;
}

#if NN_K == 1
// Every lane gets the largest of its row.
template <uint32_t by>
sfpi_inline vSMag larger(vSMag x) { return sfpi::max(x, sfpi::as<vSMag>(sfpu_rows::turned<by>(sfpi::as<vFloat>(x)))); }
sfpi_inline vSMag largest(vSMag x) { return larger<1>(larger<2>(larger<4>(x))); }

// Row r of tile 0 gets the keys in its even columns and the words in the odd ones. first: the word of the first column
template <uint32_t tiles>
inline void find(uint32_t first) {
    for (uint32_t r = 0; r < rows; r += 4) {
        go_to(r/16*32+r%16);
        vFloat best = load(0);
        vInt at = 0;
#pragma GCC unroll 32
        for (uint32_t i = 1; i < 4*tiles; ++i) {        // in the order of the words of a lane
            const uint32_t t = i/4, right = i%4/2, odd = i%2;
            const vFloat x = load(32*t+8*right+odd);
            v_if (x > best) {
                best = x;
                at = 32*t+16*right+odd;
            }
            v_endif;
        }
        // Of the lanes that have the largest number the lowest word: with the sign it is the largest.
        const vSMag peak = largest(sfpi::as<vSMag>(best));
        vInt word = at+column()+static_cast<int32_t>(sign | first);
        v_if (sfpi::as<vInt>(best) != sfpi::as<vInt>(peak)) { word = lowest; }
        v_endif;
        word = sfpi::as<vInt>(largest(sfpi::as<vSMag>(word))) & INT32_MAX;
        go_to(r);
        store(0, key(sfpi::as<vInt>(peak)));
        store(1, word);
    }
}

inline void nothing() {
    for (uint32_t r = 0; r < rows; r += 4) {
        go_to(r);
        store(0, least);
        store(1, 0);
    }
}
#endif

template <uint32_t tiles>
inline void choose(Words w) {
    _llk_math_eltwise_sfpu_start_(0);
#if NN_K == 1
    if (w.count) {
        if (w.count < 32*tiles) cut(tiles, w.count);
        find<tiles>(w.first);
    } else {
        nothing();
    }
#else
    if (w.count < 32*tiles) cut(tiles, w.count);
    for (uint32_t t = 0; t < tiles; ++t) {
        go_to(64*t);
#pragma GCC unroll 32
        for (uint32_t i = 0; i < rows; ++i) store(vector(i), key(sfpi::as<vInt>(load(vector(i)))));
    }
#endif
    _llk_math_eltwise_sfpu_done_();
}
#endif

#ifdef TRISC_PACK
// What the packer has written of a group goes to the best so far.
inline void keep(uint32_t at) {
    tensix_sync();
    invalidate_data_cache();
    const auto address = [](uint32_t cb) { return get_local_cb_interface(cb).fifo_wr_ptr << 4; };
    const uint32_t tiles = address(dense::cb_y);
#if NN_BAR
    using Mine = Peaks<rows, dense::columns>;
    const uint32_t peaks = address(cb_peaks), table = get_common_arg_val<uint32_t>(1), live = table ? *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(table) : rows;
    for (uint32_t r = 0; r < live && r < rows; ++r) {
        const auto high = reinterpret_cast<volatile tt_l1_ptr int32_t*>(peaks+Mine::high(r));
        *high = note<rows>(keys(tiles), at, dense::width, r, reinterpret_cast<volatile tt_l1_ptr int32_t*>(peaks)+Mine::of_row*r, at ? *high : least);
        settle(high);
    }
#elif NN_K == 1
    const auto best = reinterpret_cast<volatile tt_l1_ptr int32_t*>(tiles);
    for (uint32_t r = 0; r < 16*rows; r += 16) {
        const int32_t key = best[16*rows+r];
        if (key > best[r]) {                            // of equal ones the earlier stays
            best[r] = key;
            best[r+1] = best[16*rows+r+1];
        }
    }
    settle(best);
#else
    const uint32_t lists = address(cb_lists), first = words(at, dense::width).first;
    for (uint32_t r = 0; r < rows; ++r) {
        Best best;
        if (at) best.load(keys(lists+slot*r));
        else best.clear();
        scan<rows>(best, keys(tiles), dense::width, r, first);
        best.store(lists+slot*r);
    }
#endif
}
#endif

inline void init() { MATH((_llk_math_eltwise_unary_sfpu_init_once_())); }

// DST has the sums of the columns at...
inline void group(uint32_t at) {
    const bool last = at+dense::width >= dense::columns;
    if (last) MATH((choose<rest>(words(at, rest))));
    else MATH((choose<dense::width>(words(at, dense::width))));
    tile_regs_commit();
    if (at == 0) cb_reserve_back(dense::cb_y, NN_K == 1 ? 2 : NN_BAR ? dense::columns : dense::width);
    tile_regs_wait();
    if (NN_K == 1) pack_tile<true>(0, dense::cb_y, at > 0);
    else for (uint32_t t = 0; t < (last ? rest : dense::width); ++t) pack_tile<true>(t, dense::cb_y, (NN_BAR ? at : 0)+t);
    tile_regs_release();
    if (last) cb_push_back(dense::cb_y, NN_BAR ? dense::columns : NN_K > 1 ? rest : at ? 2 : 1);
    else if (NN_K > 1 || at) PACK((keep(at)));
}
}  // namespace pick
