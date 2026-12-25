#include "nn_lookup_math.hpp"
#include "nn_lookup_choose.hpp"

using namespace lookup;

#ifdef TRISC_MATH
namespace {
using sfpi::vInt;

// Bits, and not numbers: as FP32 those without an exponent would become 0.
sfpi_inline vInt load_bits(uint32_t tile, uint32_t i) { return sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::I32>(); }
sfpi_inline void store_bits(uint32_t tile, uint32_t i, vInt x) { sfpi::dst_reg[32*tile+i].mode<sfpi::DataLayout::I32>() = x; }

// The lanes of a vector stand for the 32 columns of a tile, and so for the groups of a page, once four vectors have been turned: a row then
// has what one of the four had, k = 0..3 of at().
sfpi_inline vInt group_of_lane() {
    return (sfpi::vConstTileId & 14)+((sfpi::vConstTileId >> 1) & 16)+((sfpi::vConstTileId >> 4) & 1);
}

// The weights of four heads of a row, from L1: one for each row of a vector
sfpi_inline vFloat weights(volatile tt_l1_ptr uint16_t* from) {
    const auto number = [&](uint32_t j) { return __builtin_bit_cast(float, uint32_t(from[j]) << 16); };
    vFloat a = number(0), b = number(1), c = number(2), d = number(3), e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    return a;
}

// DST tiles 0..3: the products with the keys of four pages, a row for a head. Tile 7 gets the scores: vector 4g+q for row g and page q.
// see: how many of the groups in these pages each row sees, negative if the row is of another scan. r: the first row of the block
inline void score(const int32_t* see, uint32_t address, uint32_t r) {
    constexpr uint32_t vectors = asks/4;
    begin();
    if (shares) {
#pragma GCC unroll 1
        for (uint32_t i = 0; i < iq_rows*vectors; ++i)
            if (see[i/vectors] >= 0)
                store(6, i, weights(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address+32*(r+i/vectors))+i%vectors*4));
    }
#pragma GCC unroll 1
    for (uint32_t i = 0; i < batch*iq_rows; ++i) {
        const uint32_t g = i/batch, q = i%batch;
        if (see[g] < 0) continue;
#pragma GCC unroll 1
        for (uint32_t j = g*vectors; j < (g+1)*vectors; ++j) {
            vFloat a = sfpi::max(load(q, at(j, 0)), 0.f), b = sfpi::max(load(q, at(j, 1)), 0.f);
            vFloat c = sfpi::max(load(q, at(j, 2)), 0.f), d = sfpi::max(load(q, at(j, 3)), 0.f);
            if (shares) {
                const vFloat w = load(6, j);
                a *= w, b *= w, c *= w, d *= w;
            }
            {
                vFloat e = 0.f, f = 0.f, x = 0.f, y = 0.f;
                sfpi::subvec_transp(a, b, c, d, e, f, x, y);
            }
            a = ((a+b)+c)+d;
            if (j%vectors) a += load(7, i);
            store(7, i, a);
        }
        const int32_t n = see[g]-int32_t(32*q);
        if (n < 32) {
            vFloat z = load(7, i);
            v_if (group_of_lane() >= greatest<int32_t>(n, 0)) { z = absent; }
            v_endif;
            store(7, i, z);
        }
    }
    end();
}

inline float mark(uint32_t address, uint32_t r, uint32_t j) {
    return __builtin_bit_cast(float, uint32_t(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address+marks_of(r))[j]));
}

// Tile 6: in vector j the mark j of this row, in vector 16+j the negative of its count so far in each lane.
inline void prepare(uint32_t address, uint32_t r) {
    begin();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
#pragma GCC unroll 1
    for (uint32_t j = 0; j < marks; ++j) {
        store_bits(6, j, sfpi::as<vInt>(vFloat(mark(address, r, j))));  // A mark between 0 and the smallest normal must not become 0.
        store_bits(6, marks+j, 0);
    }
    end();
}

// The four pages of row g of a tile stay in registers for all 16 marks. SFPLE gives -1 or 0, destroying its mark.
inline void count(uint32_t g, uint32_t tiles) {
    constexpr uint32_t fp32 = 3, int32 = 4, m = p_sfpu::LREG4, n = p_sfpu::LREG5, length = 2+3*batch;
    begin();
#pragma GCC unroll 1
    for (uint32_t t = 0; t < tiles; ++t) {
#pragma GCC unroll 4
        for (uint32_t q = 0; q < batch; ++q) TT_SFPLOAD(p_sfpu::LREG0+q, fp32, ADDR_MOD_7, 2*(32*t+4*g+q));
        if (!t) {
            TTI_REPLAY(0, length, 1, 1);
            TTI_SFPLOAD(n, int32, ADDR_MOD_7, 2*(32*6+marks));
#pragma GCC unroll 4
            for (uint32_t q = 0; q < batch; ++q) {
                TTI_SFPLOAD(m, int32, ADDR_MOD_7, 2*32*6);
                TTI_SFPLE(0, p_sfpu::LREG0+q, m, 8);
                TTI_SFPIADD(0, m, n, sfpi::SFPIADD_MOD1_CC_NONE);
            }
            TTI_SFPSTORE(n, int32, ADDR_MOD_6, 2*(32*6+marks));
        } else TTI_REPLAY(0, length, 0, 0);
#pragma GCC unroll 15
        for (uint32_t j = 1; j < marks; ++j) TTI_REPLAY(0, length, 0, 0);
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
    }
    end();
}

// The sums over the lanes. Tile 7 gets those of row g in its row 4g: 16 numbers on the left.
inline void total(uint32_t g) {
    begin();
#pragma GCC unroll 1
    for (uint32_t j = 0; j < marks; ++j) store(6, j, sfpi::convert<vFloat>(-load_bits(6, marks+j), sfpi::RoundMode::Nearest));
#pragma GCC unroll 1
    for (uint32_t v = 0; v < marks; v += 4) {
        {
            vFloat a = load(6, v), b = load(6, v+1), c = load(6, v+2), d = load(6, v+3), e = 0.f, f = 0.f, x = 0.f, y = 0.f;
            sfpi::subvec_transp(a, b, c, d, e, f, x, y);
            store(6, v, ((a+b)+c)+d);                       // its row j%4 is about mark j
        }
        {
            vFloat a = across(load(6, v)), b = a, c = a, d = a, e = 0.f, f = 0.f, x = 0.f, y = 0.f;
            sfpi::subvec_transp(a, b, c, d, e, f, x, y);
            store(6, v, a), store(6, v+1, b), store(6, v+2, c), store(6, v+3, d);
        }
    }
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 1
    for (uint32_t j = 0; j < marks; j += 2) {
        v_if ((sfpi::vConstTileId & 14) == int32_t(j)) {
            even = load(6, j);
            odd = load(6, j+1);
        }
        v_endif;
    }
    store(7, at(g, 0), even);
    store(7, at(g, 1), odd);
    end();
}

// Core r. DST tiles 0 and 1: the counts of n workers, each a half of a row, those of 32 workers below each other. Tile 2 gets their sum.
inline void add_workers(uint32_t n) {
    begin();
    vFloat even = 0.f, odd = 0.f;
#pragma GCC unroll 1
    for (uint32_t i = 0; i < n; i += 4) {
        vFloat a = load(i/64, at(i%32/4, i/32%2*2)), b = load(i/64, at(i%32/4, i/32%2*2+1));
        if (n-i < 4) {
            v_if (sfpi::vConstTileId >= int32_t(16*(n-i))) { a = 0.f, b = 0.f; }
            v_endif;
        }
        even += a, odd += b;
    }
    store(2, 0, even), store(2, 1, odd);
    store(2, 0, down(load(2, 0)));
    store(2, 1, down(load(2, 1)));
    end();
}

// DST tile 0: scores of a batch. Tile 1 gets two words for row g and page q, in its row 4g+q: bit i of the first one says that the score of
// group i is above the marks, the second one says it for those between them.
inline void mask(const Scan& s, uint32_t block, uint32_t address) {
    begin();
    store_bits(2, 0, sfpi::as<vInt>(sfpi::shft(sfpi::vUInt(1), group_of_lane(), sfpi::ShiftMode::Logical)));
#pragma GCC unroll 1
    for (uint32_t g = 0; g < iq_rows; ++g) {
        const uint32_t r = block*iq_rows+g;
        if (!has(s, r)) continue;
        const float lower = mark(address, r, 0), upper = mark(address, r, 1);
#pragma GCC unroll 1
        for (uint32_t q = 0; q < batch; ++q) {
            vInt above = 0, between = 0;
            const vInt bit = load_bits(2, 0);
            const vFloat x = load(0, 4*g+q);
            v_if (x >= upper) { above = bit; }
            v_elseif (x >= lower) { between = bit; }
            v_endif;
            store_bits(2, 8+q, above);
            store_bits(2, 16+q, between);
        }
#pragma GCC unroll 1
        for (uint32_t w = 0; w < 2; ++w) {
            {
                vInt a = load_bits(2, 8+8*w), b = load_bits(2, 9+8*w), c = load_bits(2, 10+8*w), d = load_bits(2, 11+8*w);
                vInt e = 0, f = 0, y = 0, z = 0;
                sfpi::subvec_transp(a, b, c, d, e, f, y, z);
                store_bits(1, at(g, w), a+b+c+d);
            }
            vInt a = load_bits(1, at(g, w)), b = a;
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) b = sfpi::subvec_shflror1(b);
            a = a+b, b = a;
#pragma GCC unroll 2
            for (uint32_t i = 0; i < 2; ++i) b = sfpi::subvec_shflror1(b);
            a = a+b, b = a;
            b = sfpi::subvec_shflror1(b);
            store_bits(1, at(g, w), a+b);
        }
    }
    end();
}
}  // namespace
#endif

namespace {
// The rows from `begin` on for which there is room in this pass
inline void choose(const Rows& rows, const Scans& scans, uint32_t begin, uint32_t me) {
    const bool works = me < scans.workers, adds = scans.has(rows, begin, me);
    if (!works && !adds) return;
    uint32_t all = 0;                                       // tiles of scores
    if (works) {
        reconfig_full_operand(cb_pages, cb_iq);
        matmul_init(cb_iq, cb_pages, true);
        pack_reconfig_data_format(cb_scores);
        [[maybe_unused]] const uint32_t weights = get_tile_address(cb_iq, 0);
        scans.keys(me, [&](const Scan& s, uint32_t from, uint32_t to, uint32_t before, uint32_t after) {
            if (before) cb_reserve_back(cb_scores, before), cb_push_back(cb_scores, before);
            for (uint32_t p = from; p < to; p += batch) {
                cb_wait_front(cb_pages, batch/2*key_tiles), cb_wait_front(cb_pages+1, batch/2*key_tiles);
                each_block(s, [&](uint32_t b) {
                    [[maybe_unused]] int32_t see[iq_rows];
                    for (uint32_t g = 0; g < iq_rows; ++g) {
                        const uint32_t r = b*iq_rows+g;
                        see[g] = !has(s, r) ? -1 : greatest<int32_t>(0, least(Scans::groups(rows, r), 32*to)-int32_t(32*p));
                    }
                    tile_regs_acquire();
                    for (uint32_t q = 0; q < least(batch, to-p); ++q)
                        for (uint32_t t = 0; t < key_tiles; ++t)
                            matmul_tiles(cb_iq, cb_pages+q%2, shares+b*key_tiles+t, q/2*key_tiles+t, q);
                    MATH((score(see, weights, b*iq_rows)));
                    pack_to(cb_scores, 7, 1);
                    ++all;
                });
                cb_pop_front(cb_pages, batch/2*key_tiles), cb_pop_front(cb_pages+1, batch/2*key_tiles);
            }
            if (after) cb_reserve_back(cb_scores, after), cb_push_back(cb_scores, after);
            all += before+after;                            // The first marks wait for the other cards' scores.
        });
        cb_wait_front(cb_scores, all);
    }

    copy_from(cb_scores);                                   // What comes now has all the same form.
    // f(scan, block, first tile, tiles, from one to the next) for the scores of the rows of a block
    const auto each_part = [&](auto f) {
        uint32_t first = 0;
        scans.parts(me, [&](const Scan& s, uint32_t from, uint32_t to) {
            const uint32_t n = (to-from+batch-1)/batch, apart = (s.first+s.count-1)/iq_rows-s.first/iq_rows+1;
            each_block(s, [&](uint32_t b) { f(s, b, first+b-s.first/iq_rows, n, apart); });
            first += n*apart;
        });
    };
    uint32_t address;                                       // of the marks
    while (true) {
        cb_wait_front(cb_marks, 1);
        address = get_tile_address(cb_marks, 0);
        invalidate_l1_cache();
        if (reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address)[0]) break;
        if (works)
            each_part([&](const Scan& s, uint32_t b, uint32_t first, uint32_t n, uint32_t apart) {
                tile_regs_acquire();
                for (uint32_t g = 0; g < iq_rows; ++g) {
                    const uint32_t r = b*iq_rows+g;
                    if (!has(s, r)) continue;
                    MATH((prepare(address, r)));
                    for (uint32_t i = 0; i < n; i += 6) {
                        const uint32_t take = least<uint32_t>(6, n-i);
                        for (uint32_t t = 0; t < take; ++t) copy_tile(cb_scores, first+(i+t)*apart, t);
                        MATH((count(g, take)));
                    }
                    MATH((total(g)));
                }
                pack_to(cb_counts, 7, 1);
            });
        if (adds) {
            cb_wait_front(cb_gather, 2);
            tile_regs_acquire();
            copy_tile(cb_gather, 0, 0), copy_tile(cb_gather, 1, 1);
            MATH((add_workers(scans.workers_of(scans.scan[scans.of[me]]))));
            pack_to(cb_totals, 2, 1);
            cb_pop_front(cb_gather, 2);
        }
        cb_pop_front(cb_marks, 1);
    }
    if (works) {
        // The masks go batch by batch, as the scores stand.
        pack_reconfig_data_format(cb_masks);
        uint32_t i = 0;
        scans.parts(me, [&](const Scan& s, uint32_t from, uint32_t to) {
            for (uint32_t p = from; p < to; p += batch)
                each_block(s, [&](uint32_t b) {
                    tile_regs_acquire();
                    copy_tile(cb_scores, i++, 0);
                    MATH((mask(s, b, address)));
                    pack_to(cb_masks, 1, 1);
                });
        });
        // The next pass finds the buffer as this one has.
        cb_reserve_back(cb_scores, room-all), cb_push_back(cb_scores, room-all);
        cb_wait_front(cb_scores, room), cb_pop_front(cb_scores, room);
    }
    cb_pop_front(cb_marks, 1);
}
}  // namespace

void kernel_main() {
    const Rows rows;
    if (!rows.any_chosen()) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_iq, cb_pages, cb_scores);
    sigmoid_tile_init();
    cb_wait_front(cb_iq, shares+iq_blocks*key_tiles);
    const Division division(rows);
    for (uint32_t begin = division.begin; begin < division.end;) {
        const Scans scans(rows, begin, division);
        if (scans.n) choose(rows, scans, begin, core());
        begin = scans.end;
    }
}
