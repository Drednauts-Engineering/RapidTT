#include "nn_lookup_chunk_io.hpp"
#include "nn_lookup_pick.hpp"
#include "nn_lookup_lists_io.hpp"

// On NoC 0: the projections of the queries, x if they need it, every other page of the keys, the records and the marks. On NoC 1: the
// scales and turns, the other pages and the scores between the last marks. Both write the lists.
using namespace lookup;

namespace {
constexpr uint32_t side = NN_VALUES;

// The weights that the rows of a block have for the heads, as the scores stand: a column for a row. Head a has the rows 4a..4a+3.
inline void take_shares(uint32_t block) {
    const uint32_t room = take_projections(cb_scratch, block, NN_AT_SHARE, 1);
    cb_wait_front(cb_scratch, 1), cb_pop_front(cb_scratch, 1);
    cb_reserve_back(cb_share, 1);
    const uint32_t to = get_write_ptr(cb_share);
    for (uint32_t a = 0; a < asks; ++a)
        for (uint32_t r = 0; r < 32; r += 2) {
            const auto weight = [&](uint32_t r) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(room+half(32, r, 0, 32))[a]; };
            const uint32_t two = weight(r) | uint32_t(weight(r+1)) << 16;
            for (uint32_t i = 0; i < 4; ++i) nn::words(to+half(32, 4*a+i, r/16, 32))[r%16/2] = two;
        }
    nn::settle(to+half(32, 4*asks-1, 1, 32)+28);
    cb_push_back(cb_share, 1);
}

// GDDR is interleaved: consecutive cores at a given page use consecutive banks.
template <bool save> inline void transfer(uint32_t flag, uint32_t p, uint32_t pages) {
    if (save) cb_wait_front(flag, 1);
    else cb_reserve_back(flag, 1);
    const uint32_t start = get_write_ptr(cb_scores)+4096*kept;
    for (uint32_t j = 0; j < least(together, pages-p); ++j) {
        const auto addr = nn::page(get_common_arg_val<uint32_t>(9), 4096, (p-kept+j)*cores+nn::me());
        if (save) noc_async_write(start+4096*j, addr, 4096);
        else noc_async_read(addr, start+4096*j, 4096);
    }
    if (save) noc_async_write_barrier(), cb_pop_front(flag, 1);
    else noc_async_read_barrier(), cb_push_back(flag, 1);
}

// What the scores of a share are made of. at: how many pages the core has had before
inline void supply(const Chunk& chunk, const Share& share, uint32_t at) {
    if (!side) {
        take_projections(cb_raw, share.block, NN_AT_IQ, asks*key_tiles);
        for (uint32_t c = 0; !NN_NORM && c < x_tiles; c += x_some) {
            const uint32_t n = least(x_some, x_tiles-c);
            take(cb_x, get_common_arg_val<uint32_t>(6), x_tiles, share.block, c, n);
            if (n < x_some) cb_reserve_back(cb_x, x_some-n), cb_push_back(cb_x, x_some-n);     // The next x begins where this one did.
        }
    } else if (NN_NORM) {
        take_turns(cb_turns, cb_scratch, chunk, share.block);
    } else {
        take_shares(share.block);
    }
    const auto numbers = nn::words(get_common_arg_val<uint32_t>(2))+chunk.slot*256;
    constexpr uint32_t in_page = groups_in_page/32;         // pages of keys for 4,096 positions
    for (uint32_t p = share.from; p < share.to; ++p, ++at) {
        if (at%2 == side) {
            cb_reserve_back(cb_pages+side, key_tiles);
            noc_async_read_one_packet(nn::page(get_common_arg_val<uint32_t>(4), key_page, numbers[p/in_page]*in_page+p%in_page),
                                      get_write_ptr(cb_pages+side), key_page);
            noc_async_read_barrier();
            cb_push_back(cb_pages+side, key_tiles);
        }
        if (side && share.spills() && at >= kept && ((at+1)%together == 0 || p+1 == share.to))
            transfer<true>(cb_saved, at-at%together, share.pages());
    }
}

// ---- NoC 0 -------------------------------------------------------------------------------------------------------------------------
// The records go to the leaders, and the marks to the teams, until no share needs better ones. of_leader: the place that the leader of the
// first share has for it. records, marks: how far this core has counted the flags
inline void talk(const Mine& mine, uint32_t me, uint32_t of_leader, uint32_t& records, uint32_t& marks) {
    const uint32_t tile = get_tile_size(cb_marks), landed = get_write_ptr(cb_landed), here = get_write_ptr(cb_marks);
    const uint32_t come = get_semaphore(sem_marks);
    bool open[shares_most];
    for (uint32_t i = 0; i < mine.n; ++i) open[i] = true;
    uint32_t round = 0;
    for (bool any = true; any; ++round) {
        uint32_t teams = 0, n = 0;
        for (uint32_t i = 0; i < mine.n; ++i) {
            const Share& share = mine.of[i];
            if (!open[i]) continue;
            cb_wait_front(cb_records, 1);
            const uint32_t place = share.leads() ? i : of_leader;
            noc_async_write(get_read_ptr(cb_records), nn::at(share.first, landed+place*tile+(me-share.first)*record_bytes),
                            record_bytes);
            nn::tell(share.first, get_semaphore(sem_records));
            cb_pop_front(cb_records, 1);
            ++n;
            if (share.leads()) teams += share.cores;
        }
        if (teams) {
            nn::until(nn::words(get_semaphore(sem_records)), records += teams);
            cb_reserve_back(cb_landed, landed_most), cb_push_back(cb_landed, landed_most);
        }
        for (uint32_t i = 0; i < mine.n; ++i) {
            const Share& share = mine.of[i];
            if (!open[i] || !share.leads()) continue;
            cb_wait_front(cb_next, 1);                      // For the others it is that of their first share.
            uint32_t from = get_read_ptr(cb_next);
            if (share.tail()) {
                // Until the marks are final the room for the candidates is free. Keep the first guess there. If the full
                // counts still leave more candidates than fit, start the ordinary search from exactly the same marks.
                static_assert(few_most >= 1024);
                const uint32_t first = get_write_ptr(cb_few)+i*few_most*4;
                if (!round) noc_async_write(from, nn::at(me, first), tile);
                if (round == trials) {
                    invalidate_l1_cache();
                    if (nn::words(from)[flag_at] != nn::bits(1.f)) from = first;
                }
            }
            for (uint32_t c = 0; c < share.cores; ++c) noc_async_write(from, nn::at(me+c, here+(c ? 0 : i)*tile), tile);
            noc_async_write_barrier();
            for (uint32_t c = 0; c < share.cores; ++c) nn::raise(me+c, come);
            cb_pop_front(cb_next, 1);
        }
        nn::until(nn::words(come), marks += n);
        cb_reserve_back(cb_marks, shares_most), cb_push_back(cb_marks, shares_most);
        invalidate_l1_cache();
        any = false;
        for (uint32_t i = 0; i < mine.n; ++i)
            any |= open[i] = open[i] && nn::words(here+i*tile)[flag_at] != nn::bits(1.f);
        if (any && mine.of[0].spills())
            for (uint32_t p = kept; p < mine.of[0].pages(); p += together) transfer<false>(cb_back, p, mine.of[0].pages());
    }
}

// ---- NoC 1 -------------------------------------------------------------------------------------------------------------------------
// A number in FP32 that is whole
inline int32_t whole(uint32_t bits) {
    const uint32_t e = bits >> 23 & 255, m = (bits & 0x7fffff) | 0x800000;
    if (e < 127) return 0;
    const int32_t x = e < 150 ? m >> (150-e) : m << (e-150);
    return bits >> 31 ? -x : x;
}
// FP32 in the order of integers
inline int32_t order(uint32_t bits) { return bits >> 31 ? int32_t(bits ^ 0x7fffffff) : int32_t(bits); }

// What is known of a share when its marks are final
struct Between {
    uint32_t known = 0, numbers = 0;                        // rows that take all scores above the lower mark, and rows without room
    uint16_t first[32] = {};                                // where the scores between the marks begin that the whole team has for a row
    uint16_t all[32] = {}, mine[32] = {};                   // how many these are, and how many of them this core has
};
inline nn::word* marks_of(uint32_t i) { return nn::words(get_write_ptr(cb_marks)+i*4096); }
inline nn::word* few_of(uint32_t i) { return nn::words(get_write_ptr(cb_few)+i*few_most*4); }
inline volatile tt_l1_ptr uint16_t* places_of(uint32_t i) {
    return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_places)+i*few_most*2);
}
// Where page `at` of this core has the words of its rows: the groups that they take, and for Between.numbers those that they may take. Behind them
// is one with the groups that any row takes. The scores have been there.
inline nn::word* taken(uint32_t at) { return nn::words(get_write_ptr(cb_scores)+at*(NN_SPILL ? 512 : 4096)); }
constexpr uint32_t maybe = 32, any = 64;

inline Between between(const Chunk& chunk, uint32_t block, const nn::word* marks) {
    Between rows;
    uint32_t at = 0;
    for (uint32_t r = 0; r < chunk.rows(block); ++r) {
        const int32_t more = whole(marks[quantity(1, 2, r)]), n = more-whole(marks[quantity(1, 3, r)]);
        if (!more) rows.known |= 1u << r;
        else if (at+n > few_most) rows.numbers |= 1u << r;
        else rows.first[r] = at, rows.all[r] = n, at += n;
    }
    return rows;
}

// What the words say: the scores between the marks go to one place, row by row.
inline void collect(const Chunk& chunk, const Mine& mine, Between* rows) {
    for (uint32_t i = 0, at = 0; i < mine.n; at += mine.of[i++].pages()) {
        const Share& share = mine.of[i];
        const uint32_t n = chunk.rows(share.block);
        const auto few = few_of(i);
        const auto places = places_of(i);
        Between& have = rows[i];
        for (uint32_t p = 0; p < share.pages(); ++p) {
            const bool tail = share.spills() && p >= kept;
            if (p%together == 0) {
                if (tail) transfer<false>(cb_last, p, share.pages());
                cb_wait_front(cb_words, 1);
                invalidate_l1_cache();
            }
            if (!p) have = between(chunk, share.block, marks_of(i));
            const uint32_t j = p%together;
            const auto words = nn::words(get_read_ptr(cb_words))+j/4*256+j%4*64, flags = taken(at+p);
            const auto scores = nn::words(get_write_ptr(cb_scores)+4096*(tail ? kept+j : at+p));
            uint32_t sure[32], left[32], all_rows = 0;
            // above, all: the scores that are as large as the upper mark, and as the lower one
            const auto row = [&](uint32_t r, uint32_t above, uint32_t all) {
                if (r >= n) return;
                uint32_t some = all & ~above;
                left[r] = 0;
                if (some && have.known >> r & 1) above = all, some = 0;
                if (some && have.numbers >> r & 1) have.mine[r] += __builtin_popcount(some), left[r] = some, some = 0;
                for (; some; some &= some-1) {
                    const uint32_t g = __builtin_ctz(some), e = have.first[r]+have.mine[r]++;
                    few[e] = scores[g/16*512+r/16*256+g%16*16+r%16];
                    places[e] = 32*p+g;
                }
                sure[r] = above, all_rows |= above;
            };
            for (uint32_t k = 0; k < 4; ++k)
                for (uint32_t l = 0; l < 8; l += 2) {       // A load takes some clocks, but the next ones do not wait for it.
                    const auto from = words+16*k+2*l;
                    const uint32_t r = k/2*16+k%2+2*l, a = from[0], b = from[1], c = from[2], d = from[3];
                    row(r, a, b), row(r+2, c, d);
                }
            for (uint32_t r = 0; r < n; ++r) flags[r] = sure[r];
            for (uint32_t r = 0; have.numbers && r < n; ++r) flags[maybe+r] = left[r];
            flags[any] = all_rows;
            if (j+1 == together || p+1 == share.pages()) cb_pop_front(cb_words, 1);
        }
    }
}

// Some words for the cores behind this one that have a share of the same block, and what those in front of it have said
constexpr uint32_t later_bytes = 64;
inline void tell_later(const Mine& mine, uint32_t me, uint32_t from, uint32_t flag) {
    const Share& share = mine.of[mine.n-1];
    for (uint32_t c = me+1; c < share.first+share.cores; ++c) {
        noc_async_write(from, nn::at(c, get_write_ptr(cb_later)+(me-share.first)*later_bytes), later_bytes);
        nn::tell(c, get_semaphore(flag));
    }
}
template <typename F> inline void hear_earlier(const Mine& mine, uint32_t me, uint32_t flag, uint32_t& heard, F f) {
    const uint32_t n = me-mine.of[0].first;
    if (!mine.of[0].from) return;
    nn::until(nn::words(get_semaphore(flag)), heard += n);
    invalidate_l1_cache();
    for (uint32_t j = 0; j < n; ++j) f(get_write_ptr(cb_later)+j*later_bytes);
}

// The k-th largest of n numbers, k from 1 on. It changes their order.
inline int32_t largest(int32_t* a, int32_t n, int32_t k) {
    int32_t low = 0, high = n-1;
    --k;
    while (low < high) {
        const int32_t x = a[(low+high)/2];
        int32_t i = low, j = high;
        while (i <= j) {
            while (a[i] > x) ++i;
            while (a[j] < x) --j;
            if (i <= j) {
                const int32_t y = a[i];
                a[i++] = a[j], a[j--] = y;
            }
        }
        if (k <= j) high = j;
        else if (k >= i) low = i;
        else return x;
    }
    return a[k];
}

// How far this core has counted the flags of others
struct Heard { uint32_t counts = 0, few = 0, cut = 0, tiles = 0; };

// The scores between the marks go to the leaders, which find the last one that is taken for each row. If scores are equal, those with the
// smaller numbers come first. of_leader: the place that the leader of the first share has for it
inline void take_rest(const Chunk& chunk, const Mine& mine, Between* rows, uint32_t me, uint32_t of_leader, Heard& heard) {
    // Every core has to know how many of a row are in front of its own ones.
    const uint32_t last = mine.n-1, mail = get_write_ptr(cb_later)+records_most*later_bytes, cuts = get_write_ptr(cb_cut);
    if (mine.of[last].to < mine.of[last].all) {
        for (uint32_t r = 0; r < 32; r += 2) nn::words(mail)[r/2] = rows[last].mine[r] | rows[last].mine[r+1] << 16;
        nn::settle(mail+later_bytes-4);
        tell_later(mine, me, mail, sem_counts);
    }
    uint32_t before[32] = {};
    hear_earlier(mine, me, sem_counts, heard.counts, [&](uint32_t from) {
        for (uint32_t r = 0; r < 32; ++r) before[r] += reinterpret_cast<volatile tt_l1_ptr uint16_t*>(from)[r];
    });
    const bool follows = !mine.of[0].leads();
    if (follows) {
        const auto few = few_of(0);
        for (uint32_t r = 0; r < 32; ++r) {                 // They have the place in this core that they get in the other one.
            if (!rows[0].all[r] || !rows[0].mine[r]) continue;
            const uint32_t from = rows[0].first[r], to = from+before[r], n = rows[0].mine[r];
            for (uint32_t e = n; before[r] && e--;) few[to+e] = few[from+e];
            nn::settle(few+to+(before[r] ? 0 : n-1));       // where they were written last: by this loop, or by collect()
            noc_async_write(uint32_t(few+to), nn::at(mine.of[0].first, get_write_ptr(cb_few)+(of_leader*few_most+to)*4), 4*n);
        }
        nn::tell(mine.of[0].first, get_semaphore(sem_few));
    }
    uint32_t others = 0;
    for (uint32_t i = follows; i < mine.n; ++i) others += mine.of[i].cores-1;
    if (others) nn::until(nn::words(get_semaphore(sem_few)), heard.few += others);
    invalidate_l1_cache();
    for (uint32_t i = follows; i < mine.n; ++i) {
        const auto few = few_of(i), cut = nn::words(cuts+i*256), marks = marks_of(i);
        uint32_t last = 0;                                  // the row that has got its words last
        for (uint32_t r = 0; r < chunk.rows(mine.of[i].block); ++r) {
            const int32_t n = rows[i].all[r];
            if (!n) continue;
            int32_t near[128];                              // Most rows have fewer. The others use the room for pages of lists.
            int32_t* const a = n <= 128 ? near : reinterpret_cast<int32_t*>(get_write_ptr(cb_page));
            for (int32_t e = 0; e < n; ++e) a[e] = order(few[rows[i].first[r]+e]);
            const int32_t missing = -whole(marks[quantity(1, 3, r)]), x = largest(a, n, missing);
            int32_t left = missing, e = 0;
            for (int32_t j = 0; j < n; ++j) left -= a[j] > x;
            for (;; ++e)
                if (order(few[rows[i].first[r]+e]) == x && !--left) break;
            cut[2*r] = x, cut[2*r+1] = e, last = r;
        }
        nn::settle(cut+2*last+1);
        for (uint32_t c = 1; c < mine.of[i].cores; ++c) {
            noc_async_write(uint32_t(cut), nn::at(me+c, cuts), 256);
            nn::tell(me+c, get_semaphore(sem_cut));
        }
    }
    if (follows) nn::until(nn::words(get_semaphore(sem_cut)), ++heard.cut);
    invalidate_l1_cache();
    for (uint32_t i = 0, at = 0; i < mine.n; at += mine.of[i++].pages()) {
        const auto few = few_of(i), cut = nn::words(cuts+i*256), marks = marks_of(i);
        const auto places = places_of(i);
        for (uint32_t r = 0; r < chunk.rows(mine.of[i].block); ++r) {
            const auto take = [&](uint32_t place) {
                const auto words = taken(at+place/32);
                words[r] = words[r] | 1u << place%32, words[any] = words[any] | 1u << place%32;
            };
            int32_t e = i ? 0 : before[r];
            if (rows[i].numbers >> r & 1) {
                const int32_t missing = -whole(marks[quantity(1, 3, r)]);
                for (uint32_t p = 0; p < mine.of[i].pages() && e < missing; ++p)
                    for (uint32_t some = taken(at+p)[maybe+r]; some && e < missing; some &= some-1, ++e) take(32*p+__builtin_ctz(some));
                continue;
            }
            if (!rows[i].mine[r]) continue;
            const int32_t x = cut[2*r], end = cut[2*r+1];
            for (uint32_t j = 0; j < rows[i].mine[r]; ++j, ++e) {
                const int32_t y = order(few[rows[i].first[r]+e]);
                if (y > x || (y == x && e <= end)) take(places[rows[i].first[r]+j]);
            }
        }
    }
}

// The lists: each core has a part of them, and has to know how many tiles are in front of it.
inline uint32_t sizes(const Chunk& chunk, const Mine& mine, uint32_t me, uint32_t& heard, nn::word* tiles) {
    for (uint32_t i = 0, at = 0; i < mine.n; at += mine.of[i++].pages()) {
        const Share& share = mine.of[i];
        const uint32_t own = (chunk.start+32*share.block)/every;
        uint32_t groups = 0;
        for (uint32_t p = share.from; p < share.to; ++p) groups += __builtin_popcount(taken(at+p-share.from)[any] & in_front(own, p));
        tiles[i] = (groups+in_tile-1)/in_tile;
    }
    const auto mail = nn::words(get_write_ptr(cb_later)+records_most*later_bytes);
    const Share& last = mine.of[mine.n-1];
    if (last.to < last.all) {
        mail[0] = tiles[mine.n-1];
        nn::settle(mail);
        tell_later(mine, me, uint32_t(mail), sem_tiles);
    }
    uint32_t before = 0;
    hear_earlier(mine, me, sem_tiles, heard, [&](uint32_t from) { before += nn::words(from)[0]; });
    return before;
}

// NoC 0 is done with the marks. It can make the first half of each list in the space of the queries. NoC 1 tells it
// the sizes behind its own ring of four pages. Popping cb_page gives back the space of the scores and queries for the next pass.
inline void write_lists(const Chunk& chunk, const Mine& mine, uint32_t me, uint32_t& heard) {
    const uint32_t lists = get_common_arg_val<uint32_t>(7), lengths = get_common_arg_val<uint32_t>(8);
    const uint32_t page = get_write_ptr(cb_page);
    static_assert(4*list_page+4*(1+shares_most) <= 4*few_most);
    const auto tiles = nn::words(page+4*list_page);
    if (side) {
        cb_reserve_back(cb_page, 1);
        tiles[mine.n] = sizes(chunk, mine, me, heard, tiles);
        nn::settle(tiles+mine.n);
        cb_push_back(cb_page, 1);
    } else {
        cb_wait_front(cb_page, 1);
        invalidate_l1_cache();
    }
    uint32_t before = tiles[mine.n];
    for (uint32_t i = 0, at = 0; i < mine.n; at += mine.of[i++].pages(), before = 0) {
        const Share& share = mine.of[i];
        const uint32_t own = (chunk.start+32*share.block)/every, n = chunk.rows(share.block);
        // Split on a page boundary so neither side has to write single words there. Leave the last (possibly partial) tile on NoC 1.
        const uint32_t half = tiles[i]/2, aligned = (before+half)/chunks*chunks;
        const uint32_t first = aligned > before ? aligned-before : 0;
        if (!side && !first) continue;
        ListPart part(lists, share.block, before+side*first, side ? page : get_write_ptr(cb_asks));
        uint32_t words[32] = {};
        const auto fetch = [&](uint32_t p) {
            const auto from = taken(at+p-share.from);
            for (uint32_t r = 0; r < 32; r += 4) {
                const uint32_t a = from[r], b = from[r+1], c = from[r+2], d = from[r+3];
                words[r] = a, words[r+1] = b, words[r+2] = c, words[r+3] = d;
            }
            for (uint32_t r = n; r < 32; ++r) words[r] = 0;
        };
        // All pages have 32 best bits together: about 8 clocks for each, or 1,000 for a page.
        const bool few = share.all > best/4;
        uint32_t left = first*in_tile;
        for (uint32_t p = share.from; p < share.to && (side || left); ++p) {
            uint32_t all = taken(at+p-share.from)[any] & in_front(own, p);
            if (!all) continue;
            if (left) {
                const uint32_t count = __builtin_popcount(all);
                if (count <= left) {
                    left -= count;
                    if (side) continue;
                } else {                                    // The page of keys that both sides have groups in.
                    uint32_t rest = all;
                    for (uint32_t j = 0; j < left; ++j) rest &= rest-1;
                    all = side ? rest : all ^ rest;
                    left = 0;
                }
            }
            fetch(p), part.add(32*p, all, words, few);
        }
        part.fill(own);
        if (side && share.to == share.all) {
            fetch(share.all-1);
            part.add_own(chunk, share.block, words);
            part.finish(lengths);
        } else {
            part.flush();
        }
    }
    if (!side) {
        noc_async_writes_flushed();
        cb_pop_front(cb_page, 1);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t me = nn::me();
    const Chunk chunk;
    if (Pass::first(chunk) < chunk.blocks) {
        if (side) {
            if (NN_NORM) take_scales(cb_scale, 3);
            else take_scales(cb_bias, 1, key_tiles);
        }
        uint32_t records = 0, marks = 0, passes = 0;
        Heard heard;
        for (Pass pass(chunk); pass.any();) {
            const Mine mine(pass, me);
            for (uint32_t i = 0; i < mine.n; ++i) supply(chunk, mine.of[i], mine.before(i));
            const uint32_t of_leader = !mine.n || mine.of[0].leads() ? 0 : Mine(pass, mine.of[0].first).n-1;
            if (!mine.n) {
            } else if (!side) {
                // The places of cores that a team does not have
                for (uint32_t i = 0; i < mine.n; ++i)
                    if (mine.of[i].leads())
                        for (uint32_t w = mine.of[i].cores*record_bytes/4; w < mine.of[i].landed()*1024; ++w)
                            nn::words(get_write_ptr(cb_landed)+i*4096)[w] = 0;
                talk(mine, me, of_leader, records, marks);
            } else {
                Between rows[shares_most];
                collect(chunk, mine, rows);
                take_rest(chunk, mine, rows, me, of_leader, heard);
            }
            if (mine.n) write_lists(chunk, mine, me, heard.tiles);
            pass.next();
            if (!pass.any()) break;
            ++passes;                                       // All cores have to be there before any of them goes on.
            if (side) {
                cb_reserve_back(cb_page, 1);                // both sides of the lists are out
                nn::tell(0, get_semaphore(sem_done));
                if (!me) {
                    nn::until(nn::words(get_semaphore(sem_done)), passes*cores);
                    for (uint32_t c = 0; c < cores; ++c) nn::raise(c, get_semaphore(sem_go));
                }
            }
            nn::until(nn::words(get_semaphore(sem_go)), passes);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
