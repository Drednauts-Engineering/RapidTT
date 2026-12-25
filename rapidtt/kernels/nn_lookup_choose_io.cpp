#include "nn_tell.hpp"
#include "mcast.hpp"  // one: core 0 sends the marks, once in a round, and at the end the places
#include "nn_lookup_choose.hpp"
#if NN_ACROSS
#include "nn_lookup_choose_across.hpp"
#if NN_SIDE
void send_lists();
#endif
#endif

// On both NoCs: every other page of the keys. On NoC 0 then what the cores have to tell each other.

namespace choose {
using namespace lookup;
constexpr uint32_t side = NN_SIDE;
constexpr uint32_t table = NN_ACROSS ? 12 : 1;             // after the arguments of a sum
constexpr uint32_t rounds = 64;                             // more than a pass has
constexpr uint32_t finished = 1 << 16;                      // sem_decided counts the rows that have their last marks in units of that, too

inline void write(uint32_t from, uint64_t to, uint32_t bytes) { noc_async_write_one_packet(from, to, bytes); }

// The pages side, side+2.. of the parts of this worker, two for a batch. place: of the next batch in the buffer
inline void read_keys(const Rows& rows, const Scans& scans, uint32_t me, uint32_t& place) {
    constexpr uint32_t mine = batch/2, tiles = mine*key_tiles, pages = groups_in_page/32;      // of a batch, and in 4,096 positions
    const uint32_t buffer = get_write_ptr(cb_pages+side)-place*mine*key_page;
    scans.keys(me, [&](const Scan& s, uint32_t from, uint32_t to, uint32_t, uint32_t) {
        const auto numbers = nn::words(get_common_arg_val<uint32_t>(table))+rows.slot(s.first)*256;
        for (uint32_t p = from; p < to;) {
            uint32_t n = 0;                                 // some batches on their way together
            for (; n < batches/2 && p < to; ++n, p += batch, place = (place+1)%batches) {
                cb_reserve_back(cb_pages+side, (n+1)*tiles);
                for (uint32_t i = 0, q = p+side; i < mine && q < to; ++i, q += 2) {
                    const uint64_t at = nn::page(get_common_arg_val<uint32_t>(table+1), key_page, numbers[q/pages]*pages+q%pages);
                    noc_async_read_one_packet(at, buffer+(place*mine+i)*key_page, key_page);
                }
            }
            noc_async_read_barrier();
            // Two batches can straddle the end after a short part. A push wraps only if it ends exactly there.
            for (uint32_t i = 0; i < n; ++i) cb_push_back(cb_pages+side, tiles);
        }
    });
}

// FP32 as an integer that grows with it, and back
inline int32_t order(uint32_t x) { return x >> 31 ? -int32_t(x & 0x7fffffff) : int32_t(x); }
inline uint32_t number(int32_t x) { return x < 0 ? uint32_t(-x) | 0x80000000 : uint32_t(x); }
// A count, which is in FP32
inline uint32_t whole(uint32_t x) { return x < 0x3f800000 ? 0 : ((x & 0x7fffff) | 0x800000) >> (150-(x >> 23)); }

// Marks between two scores, the lower one among them
inline void spread(nn::word* to, uint32_t lower, uint32_t upper) {
    const uint32_t a = order(lower), width = order(upper)-a;
    for (uint32_t j = 0; j < marks; ++j) to[j] = number(int32_t(a+width/marks*j+width%marks*j/marks));
}

// Send what core 0 has in cb_next to the same place of all cores, and then the flag.
inline void tell(uint32_t to, uint32_t bytes, uint32_t semaphore, uint32_t value) {
    mcast::write(get_write_ptr(cb_next), nn::over(0, cores-1, to), bytes, cores-1);
    noc_async_write(get_write_ptr(cb_next), nn::at(0, to), bytes);
    nn::tell_all(0, cores-1, get_semaphore(semaphore), value, cores-1);
}

// What core 0 has been told so far, in all passes
struct Told { uint32_t decided = 0, finished = 0, placed = 0, free = 0, shared = 0; };

// Rounds of marks until all rows have their last ones, in the page of marks. Rounds have numbers that grow from pass to pass.
inline void find(const Rows& rows, const Scans& scans, uint32_t begin, uint32_t pass, uint32_t me, Told& told) {
    constexpr uint32_t bytes = marks_of(most);
    const bool works = me < scans.workers, adds = scans.has(rows, begin, me);
    const uint32_t next = get_write_ptr(cb_next), gathered = get_write_ptr(cb_gather), page_of_marks = get_write_ptr(cb_marks);
    const uint32_t senders = adds ? scans.workers_of(scans.scan[scans.of[me]]) : 0;

    // The first marks are powers of two, and what is below or above them all.
    cb_reserve_back(cb_marks, 1);
    nn::words(page_of_marks)[0] = 0;
    for (uint32_t r = begin; r < scans.end; ++r)
        for (uint32_t j = 0; j < marks; ++j) nn::words(page_of_marks+marks_of(r))[j] = j ? (127-4+j) << 23 : nn::bits(lowest);
    nn::settle(page_of_marks+marks_of(scans.end)-4);
    uint32_t lower = nn::bits(lowest), upper = 0x7f800000;
    bool done = false;
    for (uint32_t round = 1;; ++round) {
        cb_reserve_back(cb_marks, 1);
        cb_push_back(cb_marks, 1);
        if (nn::words(page_of_marks)[0]) return;
        if (works) {
            scans.parts(me, [&](const Scan& s, uint32_t, uint32_t) {
                const uint32_t i = me-scans.first_worker(s);
                each_block(s, [&](uint32_t b) {
                    cb_wait_front(cb_counts, 1);
                    const uint32_t from = get_read_ptr(cb_counts), to = gathered+i/64*4096+half(32, i%32, i/32%2, 64);
                    for (uint32_t g = 0; g < iq_rows; ++g)
                        if (has(s, b*iq_rows+g)) write(from+half(32, 4*g, 0, 64), nn::at(b*iq_rows+g, to), 64);
                    noc_async_write_barrier();              // A flag can overtake what was sent before it.
                    for (uint32_t r = b*iq_rows; r < (b+1)*iq_rows; ++r)
                        if (has(s, r)) nn::raise(r, get_semaphore(sem_counts));
                    cb_pop_front(cb_counts, 1);
                });
            });
        }
#if NN_ACROSS && !NN_SIDE
        const uint32_t sum = scans.division.pages ? across::next() : 0;
#endif
        if (adds) {
            nn::until(nn::words(get_semaphore(sem_counts)), round*senders);
            cb_reserve_back(cb_gather, 2);
            cb_push_back(cb_gather, 2);
            cb_wait_front(cb_totals, 1);
            invalidate_l1_cache();
            const auto totals = nn::words(get_read_ptr(cb_totals)), mine = nn::words(get_write_ptr(cb_scratch));
#if NN_ACROSS && !NN_SIDE
            if (scans.division.pages) across::counts(sum, get_read_ptr(cb_totals), ++told.shared, false);
#endif
            const auto count = [&](uint32_t j) {
                uint32_t n = whole(totals[j]);
#if NN_ACROSS && !NN_SIDE
                if (scans.division.pages)
                    for (uint32_t c = 0; c < NN_CARDS; ++c)
                        if (c != scans.division.card) n += whole(across::of(sum, c)[j]);
#endif
                return n;
            };
            if (!done) {
                uint32_t j = marks-1;
                while (j && count(j) < best) --j;
                const auto now = nn::words(page_of_marks+marks_of(me));
                if (j < marks-1) upper = now[j+1];
                lower = now[j];
                if (count(j) == best) upper = lower;
                done = uint32_t(order(upper))-uint32_t(order(lower)) <= close;
            }
            cb_pop_front(cb_totals, 1);
            if (done) mine[0] = lower, mine[1] = upper;
            else spread(mine, lower, upper);
            nn::settle(mine+(done ? 1 : marks-1));
            write(get_write_ptr(cb_scratch), nn::at(0, next+marks_of(me)), 64);
            nn::tell(0, get_semaphore(sem_decided), done ? finished+1 : 1);
        }
        if (me == 0) {
            told.decided += scans.rows;
            uint32_t all;
            do {
                invalidate_l1_cache();
                all = *nn::words(get_semaphore(sem_decided));
            } while (all%finished != told.decided);
            nn::words(next)[0] = all/finished-told.finished == scans.rows;
            nn::settle(next);
            told.finished = all/finished;
            tell(page_of_marks, bytes, sem_round, pass*rounds+round);
        } else {
            nn::until(nn::words(get_semaphore(sem_round)), pass*rounds+round);
        }
        invalidate_l1_cache();
    }
}

// The groups, when the marks are there
inline void list(const Rows& rows, const Scans& scans, uint32_t begin, uint32_t pass, uint32_t me, Told& told) {
    const bool works = me < scans.workers;
    const uint32_t next = get_write_ptr(cb_next), gathered = get_write_ptr(cb_gather), places = get_write_ptr(cb_places);
    const uint32_t masks = get_write_ptr(cb_scratch), numbers = masks+NN_MASKS, choice = get_common_arg_val<uint32_t>(3);
    // f(scan, row, pages, its words): two for each page, the groups above the marks, and those between them
    const auto each_row = [&](auto f) {
        uint32_t at = masks;
        scans.parts(me, [&](const Scan& s, uint32_t from, uint32_t to) {
            for (uint32_t r = s.first; r < uint32_t(s.first+s.count); ++r, at += 8*(to-from)) f(s, r, from, to, nn::words(at));
        });
    };
    if (works) {
        uint32_t used = 0;                                  // words
        scans.parts(me, [&](const Scan& s, uint32_t from, uint32_t to) {
            const uint32_t pages = to-from;
            for (uint32_t p = 0; p < pages; p += batch)
                each_block(s, [&](uint32_t b) {
                    cb_wait_front(cb_masks, 1);
                    invalidate_l1_cache();
                    const uint32_t tile = get_read_ptr(cb_masks);
                    for (uint32_t g = 0; g < iq_rows; ++g) {
                        const uint32_t r = b*iq_rows+g;
                        if (!has(s, r)) continue;
                        const auto to_ = nn::words(masks)+used+2*((r-s.first)*pages+p);
                        for (uint32_t q = 0; q < batch && p+q < pages; ++q) {
                            const auto from_ = nn::words(tile+half(32, 4*g+q, 0, 64));
                            to_[2*q] = from_[0], to_[2*q+1] = from_[1];
                        }
                    }
                    cb_pop_front(cb_masks, 1);
                });
            used += 2*s.count*pages;
        });
        uint32_t sent = numbers;
        each_row([&](const Scan& s, uint32_t r, uint32_t from, uint32_t to, nn::word* words) {
            uint32_t above = 0, between = 0;
            for (uint32_t i = 0; i < to-from; ++i) above += __builtin_popcount(words[2*i]), between += __builtin_popcount(words[2*i+1]);
            nn::words(sent)[0] = above, nn::words(sent)[1] = between;
            nn::settle(sent+4);
            write(sent, nn::at(r, gathered+16*(me-scans.first_worker(s))), 8);
            sent += 16;
        });
        noc_async_write_barrier();
        each_row([&](const Scan&, uint32_t r, uint32_t, uint32_t, nn::word*) { nn::raise(r, get_semaphore(sem_sizes)); });
    }
#if NN_ACROSS && !NN_SIDE
    const uint32_t sum = scans.division.pages ? across::next() : 0;
#endif
    if (scans.has(rows, begin, me)) {
        const uint32_t senders = scans.workers_of(scans.scan[scans.of[me]]);
        nn::until(nn::words(get_semaphore(sem_sizes)), senders);
        invalidate_l1_cache();
        const auto sizes = nn::words(gathered), out = nn::words(numbers);
        uint32_t left = best, start = 0;
        for (uint32_t i = 0; i < senders; ++i) left -= sizes[4*i];
#if NN_ACROSS && !NN_SIDE
        if (scans.division.pages) {
            out[0] = best-left;
            uint32_t between = 0;
            for (uint32_t i = 0; i < senders; ++i) between += sizes[4*i+1];
            out[1] = between;
            nn::settle(out+1);
            across::counts(sum, numbers, ++told.shared, true);
            across::ranges(sum, scans.division.card, numbers, next, start, left);
        }
#endif
        for (uint32_t i = 0; i < senders; ++i) {
            const uint32_t some = least(left, uint32_t(sizes[4*i+1]));
            out[i] = start | some << 16;
            start += sizes[4*i]+some, left -= some;
        }
        nn::settle(out+senders-1);
        write(numbers, nn::at(0, next+places_of(me)), 4*senders);
        nn::tell(0, get_semaphore(sem_placed));
    }
    if (me == 0) {
        nn::until(nn::words(get_semaphore(sem_placed)), told.placed += scans.rows);
        nn::until(nn::words(get_semaphore(sem_free)), told.free);
        invalidate_l1_cache();
        tell(places, places_of(rows.n)+(scans.division.pages ? 64 : 0), sem_places, pass+1);
        told.free += scans.workers;
    } else {
        nn::until(nn::words(get_semaphore(sem_places)), pass+1);
    }
    invalidate_l1_cache();
    if (works) {
        each_row([&](const Scan& s, uint32_t r, uint32_t from, uint32_t to, nn::word* words) {
            const uint32_t place = nn::words(places+places_of(r))[me-scans.first_worker(s)], start = choice+4+4*(place & 0xffff);
            const uint32_t from_ = numbers+start%16;        // the NoC wants both ends to be at the same place within 16 bytes
            uint32_t left = place >> 16, n = 0;
            for (uint32_t i = 0; i < to-from; ++i) {
                uint32_t mask = words[2*i], more = words[2*i+1];
                for (; more && left; more &= more-1, --left) mask |= more & -more;
                for (; mask; mask &= mask-1) nn::words(from_)[n++] = 32*(from+i)+__builtin_ctz(mask);
            }
            if (n) nn::settle(from_+4*(n-1)), write(from_, nn::at(r, start), 4*n);
            noc_async_writes_flushed();
        });
        if (scans.end < rows.n) nn::raise(0, get_semaphore(sem_free));      // The next places can come.
    }
}
}  // namespace choose

void kernel_main() {
    using namespace choose;
    using namespace lookup;
    const uint32_t me = nn::me();
    const Rows rows;
    if (side && me < most) nn::words(get_common_arg_val<uint32_t>(3))[0] = me < rows.n && chosen(rows.position(me)) ? best : 0;
    if (!rows.any_chosen()) return;
    if (!side) cb_push_back(cb_iq, shares+iq_blocks*key_tiles);
    uint32_t place = 0;
    [[maybe_unused]] Told told;
    const Division division(rows);
    for (uint32_t begin = division.begin, pass = 0; begin < division.end; ++pass) {
        const Scans scans(rows, begin, division);
        if (!scans.n) break;
        if (me < scans.workers) read_keys(rows, scans, me, place);
#if NN_QUARTERS
        if (division.quarters) across::scores(division, me);
#endif
        if (!side) {
            if (me < scans.workers || scans.has(rows, begin, me)) find(rows, scans, begin, pass, me, told);
            list(rows, scans, begin, pass, me, told);
        }
        begin = scans.end;
    }
#if NN_ACROSS
    if (division.across) {
#if NN_SIDE
        if (division.pages) across::send_counts(me);
        nn::until(nn::words(get_semaphore(across::ready)), across::go);
        send_lists();
#else
        across::lists(rows, division, me, told.shared);
#endif
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

#if NN_ACROSS && NN_SIDE
#define kernel_main send_lists
#include "nn_sum_send.cpp"
#undef kernel_main
#endif
