#include "nn_lookup_prepare.hpp"
#include "nn_lookup_pick.hpp"
#include "nn_lookup_search.hpp"

using namespace lookup;

constexpr uint32_t some_records = 5;                        // tiles of them, beside three others

#if defined(TRISC_MATH) && !NN_NORM
namespace {
// DST tiles 0..n-1: a part of x. Tile 7 gets the sums over its columns and those of the squares, each in 8 parts.
template <uint32_t n> inline void sum_up() {
    // Move DST once per group of four rows. All vector addresses within it are constants.
    vectors::by_rows(0, groups, [](uint32_t) {
        vFloat sum = 0.f, squares = 0.f;
#pragma GCC unroll 24
        for (uint32_t i = 0; i < 4*n; ++i) {
            const vFloat x = load(i/4, at(0, i%4));
            sum += x;
            squares = x*x+squares;
        }
        store(7, at(0, 0), sum), store(7, at(0, 1), squares);
    });
}
// DST tile 0: the sums. It gets 1/deviation of every row, in the first vector.
inline void deviations(float eps) {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        store(0, at(g, 0), across(load(0, at(g, 0)))*(1.f/(32*x_tiles)));
        store(0, at(g, 1), across(load(0, at(g, 1)))*(1.f/(32*x_tiles)));
        const vFloat mean = load(0, at(g, 0));
        store(0, at(g, 0), inverse_root(load(0, at(g, 1))-mean*mean+eps));
    }
    end();
}

// All rows of a vector get its row r.
sfpi_inline vFloat all_rows(vFloat x, uint32_t r) {
    vFloat a = x, b = x, c = x, d = x, e = 0.f, f = 0.f, g = 0.f, h = 0.f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
    if (r == 1) a = b;
    if (r == 2) a = c;
    if (r == 3) a = d;
    return a;
}
// DST tiles 0 and 1: the queries of a head, 2 and 3: what they get behind the norm, a row for a head, 4: deviations()
inline void centre(uint32_t head) {
    begin();
#pragma GCC unroll 1
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t from = at(head/4, i%4);
        store(5, 0, all_rows(load(2+i/4, from), head%4));
#pragma GCC unroll 1
        for (uint32_t g = 0; g < groups; ++g)
            store(i/4, at(g, i%4), load(i/4, at(g, i%4))*load(4, at(g, 0))+load(5, 0));
    }
    end();
}

// DST tile 0: the weights of the heads, head a in the rows 4a.., 4..7: the products of the heads `first`.. with a page. They are added up,
// each with its weight, without those that are less than 0: in tile 1, or if these are the last ones, in tile 0.
template <uint32_t first>
inline void add_weighted() {
    constexpr bool last = first+4 == asks;
    begin();
    search::set_step();
    bool known = false;
#pragma GCC unroll 1
    for (uint32_t k = 0; k < 4; ++k) {
        // Keep all four weights for these columns in registers 4..7. The last pass may now overwrite their part of tile 0.
        search::to_rows(k);
#pragma GCC unroll 4
        for (uint32_t a = 0; a < 4; ++a)
            TTI_SFPLOAD(p_sfpu::LREG4+a, search::fp32, ADDR_MOD_7, search::address(0, at(first+a, 0)));
        search::through<last ? 15 : 18>(known, [] {
            if constexpr (first) TTI_SFPLOAD(p_sfpu::LREG3, search::fp32, ADDR_MOD_7, search::address(1, 0));
            else TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
            // Two products at a time, with one instruction between a max and its use. The sums still go in head order.
#pragma GCC unroll 2
            for (uint32_t a = 0; a < 4; a += 2) {
                TTI_SFPLOAD(p_sfpu::LREG0, search::fp32, ADDR_MOD_7, search::address(4+a, 0));
                TTI_SFPLOAD(p_sfpu::LREG1, search::fp32, ADDR_MOD_7, search::address(5+a, 0));
                TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
                TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);
                TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4+a, p_sfpu::LREG3, p_sfpu::LREG3, 0);
                TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG5+a, p_sfpu::LREG3, p_sfpu::LREG3, 0);
            }
            if constexpr (last) {
                TTI_SFPNOP;                           // between the last multiply-add and its store
            } else {                                  // The next four products start in these tiles.
#pragma GCC unroll 4
                for (uint32_t a = 0; a < 4; ++a)
                    TTI_SFPSTORE(p_sfpu::LCONST_0, search::fp32, ADDR_MOD_7, search::address(4+a, 0));
            }
            TTI_SFPSTORE(p_sfpu::LREG3, search::fp32, ADDR_MOD_6, search::address(last ? 0 : 1, 0));
        });
        search::home();
    }
    end();
}
}  // namespace
#endif

namespace {
// One tile from DST to a place of a buffer that is full in the end
inline void put(uint32_t tile, uint32_t cb, uint32_t place, bool add = false) {
    pack_reconfig_l1_acc(add);
    pack_tile<true>(tile, cb, place);
    pack_reconfig_l1_acc(0);
}

#if NN_NORM
inline void prepare_asks(float eps) {
    rsqrt_tile_init();
    cb_reserve_back(cb_asks, asks*key_tiles);
    for (uint32_t a = 0; a < asks; ++a)
        prepare<key_tiles, asks>(cb_raw, cb_scale, cb_turns, cb_inverse, cb_asks, eps, a+1 < asks, a);
    cb_push_back(cb_asks, asks*key_tiles);
}
#else
// Queries that come from behind a layer norm, whose scale is in their matrix. They are divided by the deviation of the row, and get the
// product of the bias.
inline void prepare_asks(float eps) {
    rsqrt_tile_init();
    pack_reconfig_data_format(cb_x_sums);
    copy_from(cb_x);
    cb_reserve_back(cb_x_sums, 1);
    for (uint32_t c = 0; c < x_tiles; c += x_some) {
        const uint32_t n = least(x_some, x_tiles-c);
        cb_wait_front(cb_x, x_some);
        tile_regs_acquire();
        for (uint32_t t = 0; t < n; ++t) copy_tile(cb_x, t, t);
        MATH((n == x_some ? sum_up<x_some>() : sum_up<x_tiles%x_some>()));
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_l1_acc(c != 0);
        pack_tile<true>(7, cb_x_sums, 0);
        pack_reconfig_l1_acc(0);
        tile_regs_release();
        cb_pop_front(cb_x, x_some);
    }
    cb_push_back(cb_x_sums, 1);
    cb_wait_front(cb_x_sums, 1);
    copy_from(cb_x_sums);
    tile_regs_acquire();
    copy_tile(cb_x_sums, 0, 0);
    cb_pop_front(cb_x_sums, 1);
    MATH((deviations(eps)));
    pack_to(cb_inverse, 0, 1);
    pack_reconfig_data_format(cb_inverse, cb_asks);
    cb_wait_front(cb_raw, asks*key_tiles), cb_wait_front(cb_bias, key_tiles), cb_wait_front(cb_inverse, 1);
    cb_reserve_back(cb_asks, asks*key_tiles);
    for (uint32_t i = 0; i < asks*key_tiles; i += 2) {
        const uint32_t head = i/key_tiles, t = i%key_tiles;
        tile_regs_acquire();
        copy_from(cb_raw);
        copy_tile(cb_raw, i, 0), copy_tile(cb_raw, i+1, 1);
        copy_from(cb_bias);
        copy_tile(cb_bias, t, 2), copy_tile(cb_bias, t+1, 3);
        copy_tile(cb_inverse, 0, 4);
        MATH((centre(head)));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile<true>(0, cb_asks, t*asks+head), pack_tile<true>(1, cb_asks, (t+1)*asks+head);
        tile_regs_release();
    }
    cb_pop_front(cb_raw, asks*key_tiles), cb_pop_front(cb_inverse, 1);
    cb_push_back(cb_asks, asks*key_tiles);
}
#endif

// The scores of the pages of a share, from place `at` of the buffer on, and a record of their sums. seen: the positions that the first row
// of the block sees
inline void score(const Share& share, uint32_t at, uint32_t seen) {
    cb_wait_front(cb_asks, asks*key_tiles);
    pack_reconfig_data_format(cb_scores);
    cb_reserve_back(cb_sums, 1);
    if (!NN_NORM) cb_wait_front(cb_share, 1);
    for (uint32_t p = share.from, n; p < share.to; p += n) {
        // Not all rows see all groups of the last pages.
        const bool whole = every*32*(p+2) <= seen;
        n = NN_NORM && whole ? least<uint32_t>(2, share.to-p) : 1;
        tile_regs_acquire();
#if !NN_NORM
        const uint32_t cb = cb_pages+(at+p-share.from)%2;
        cb_wait_front(cb, key_tiles);
        copy_from(cb_share);
        copy_tile(cb_share, 0, 0);
        for (uint32_t first = 0; first < asks; first += 4) {
            reconfig_full_operand(cb_asks, cb_pages);
            matmul_block_init<true>(cb_pages, cb_asks, true, 4, 1, key_tiles);
            matmul_block_k<true>(cb, cb_asks, 0, first, 4, true, 4, 1, key_tiles, key_tiles, asks);
            static_assert(asks == 4 || asks == 8);
            if (first == 0) MATH((add_weighted<0>()));
            else MATH((add_weighted<4>()));
        }
        cb_pop_front(cb, key_tiles);
        if (!whole) MATH((search::hide(int32_t(seen-every*32*p))));
        MATH((search::add_seen()));
#else
        reconfig_full_operand(cb_asks, cb_pages);
        matmul_block_init<true>(cb_pages, cb_asks, true, asks, 1, key_tiles);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t cb = cb_pages+(at+p-share.from+j)%2;
            cb_wait_front(cb, key_tiles);
            matmul_block_k<true>(cb, cb_asks, 0, 0, 4*j, true, asks, 1, key_tiles, key_tiles, asks);
            cb_pop_front(cb, key_tiles);
        }
        MATH((search::add_heads(n)));
        if (!whole) {
            MATH((search::hide(int32_t(seen-every*32*p))));
            MATH((search::add_seen()));
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        const uint32_t page = p-share.from;
        if (share.spills() && page >= kept) {
            const uint32_t offset = page%together;
            if (!offset) cb_reserve_back(cb_saved, 1);
            for (uint32_t j = 0; j < n; ++j) pack_tile<true>(4*j, cb_scores, kept+offset+j);
            if (offset+n == together || p+n == share.to) cb_push_back(cb_saved, 1);
        } else {
            for (uint32_t j = 0; j < n; ++j) pack_tile<true>(4*j, cb_scores, at+page+j);
        }
        put(7, cb_sums, 0, p != share.from);
        tile_regs_release();
    }
    if (share.spills()) cb_reserve_back(cb_saved, 1);       // all writes have landed before the first record goes out
    cb_pop_front(cb_asks, asks*key_tiles);
    if (!NN_NORM) cb_pop_front(cb_share, 1);
    cb_push_back(cb_sums, 1);

    cb_wait_front(cb_sums, 1);
    copy_from(cb_sums);
    tile_regs_acquire();
    copy_tile(cb_sums, 0, 7);
    cb_pop_front(cb_sums, 1);
    MATH((search::sums_to_record()));
    pack_to(cb_records, 0, 1);
}

// A count and the final flags load the very same scores, including the last, partial batch.
inline void load_scores(const Share& share, uint32_t first, uint32_t t, uint32_t n, uint32_t flag) {
    if (share.spills() && t >= kept) {
        cb_wait_front(flag, 1);
        for (uint32_t j = 0; j < n; ++j) copy_tile(cb_scores, kept+j, j);
        cb_pop_front(flag, 1);
    } else {
        for (uint32_t j = 0; j < n; ++j) copy_tile(cb_scores, first+t+j, j);
    }
}

// The marks around the thresholds of all shares. The records of the sums are on their way.
inline void find_marks(const Chunk& chunk, const Mine& mine) {
    bool open[shares_most];
    for (uint32_t i = 0; i < mine.n; ++i) open[i] = true;
    copy_from(cb_scores);
    pack_reconfig_data_format(cb_records);
    for (uint32_t round = 0;; ++round) {
        for (uint32_t i = 0; round && i < mine.n; ++i) {
            if (!open[i]) continue;
            const uint32_t first = mine.before(i), all = mine.of[i].pages();
            cb_reserve_back(cb_records, 1);
            for (uint32_t t = 0; t < all; t += together) {
                const uint32_t n = least(together, all-t);
                tile_regs_acquire();
                load_scores(mine.of[i], first, t, n, cb_back);
                copy_tile(cb_marks, i, 7);
                MATH((search::count(n)));
                tile_regs_commit();
                tile_regs_wait();
                put(0, cb_records, 0, t);
                tile_regs_release();
            }
            cb_push_back(cb_records, 1);
        }
        bool leads = false;
        for (uint32_t i = 0; i < mine.n; ++i) leads |= open[i] && mine.of[i].leads();
        if (leads) cb_wait_front(cb_landed, landed_most);
        for (uint32_t i = 0; i < mine.n; ++i) {
            if (!open[i] || !mine.of[i].leads()) continue;
            tile_regs_acquire();
            const uint32_t landed = mine.of[i].landed();
            uint32_t j = 0;
            for (; j+some_records < landed; j += some_records) {                            // There is no room for all of them at a time.
                for (uint32_t k = 0; k < some_records; ++k) copy_tile(cb_landed, i+j+k, k);
                MATH((search::add_records(some_records)));
                tile_regs_commit();
                tile_regs_wait();
                put(6, cb_sums, 0, j);
                tile_regs_release();
                tile_regs_acquire();
            }
            for (uint32_t k = j; k < landed; ++k) copy_tile(cb_landed, i+k, k-j);
            MATH((search::add_records(landed-j)));
            if (j) {
                cb_reserve_back(cb_sums, 1), cb_push_back(cb_sums, 1), cb_wait_front(cb_sums, 1);
                copy_tile(cb_sums, 0, 0);
                cb_pop_front(cb_sums, 1);
                MATH((search::add_sums()));
            }
            if (round) copy_tile(cb_marks, i, 5);
            const uint32_t block = mine.of[i].block;
            if (round) MATH((search::narrow(round, mine.of[i].tail(), chunk.rows(block))));
            else MATH((search::guess(chunk.start+32*block+1, chunk.rows(block))));
            pack_to(cb_next, 7, 1);
        }
        if (leads) cb_pop_front(cb_landed, landed_most);
        if (round) cb_pop_front(cb_marks, shares_most);
        cb_wait_front(cb_marks, shares_most);
        const uint32_t marks = get_tile_address(cb_marks, 0);
        invalidate_l1_cache();
        bool any = false;
        for (uint32_t i = 0; i < mine.n; ++i) {
            const uint32_t flag = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(marks)[1024*i+flag_at];
            any |= open[i] = open[i] && flag != __builtin_bit_cast(uint32_t, 1.f);
        }
        if (!any) return;
    }
}
}  // namespace

void kernel_main() {
    const Chunk chunk;
    if (!NN_INDEX || !chunk.picks()) return;
    const float eps = number(NN_COMMONS-1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_pages, cb_asks, cb_scores);
    for (Pass pass(chunk); pass.any(); pass.next()) {
        const Mine mine(pass, core());
        if (!mine.n) continue;
        cb_reserve_back(cb_scores, room);
        for (uint32_t i = 0, at = 0; i < mine.n; at += mine.of[i++].pages()) {
            prepare_asks(eps);
            score(mine.of[i], at, chunk.start+32*mine.of[i].block+1);
        }
        cb_push_back(cb_scores, room);
        cb_wait_front(cb_scores, room);
        find_marks(chunk, mine);

        // Which scores are above the marks
        copy_from(cb_scores);
        pack_reconfig_data_format(cb_words);
        for (uint32_t i = 0, at = 0; i < mine.n; at += mine.of[i++].pages())
            for (uint32_t p = 0, n; p < mine.of[i].pages(); p += n) {
                n = least(together, mine.of[i].pages()-p);
                tile_regs_acquire();
                load_scores(mine.of[i], at, p, n, cb_last);
                copy_tile(cb_marks, i, 7);
                MATH((search::words(n)));
                pack_to(cb_words, 6, 1);
            }
        cb_pop_front(cb_scores, room), cb_pop_front(cb_marks, shares_most);
    }
}
