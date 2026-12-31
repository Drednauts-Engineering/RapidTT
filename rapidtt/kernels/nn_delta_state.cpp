#include "nn_delta_io.hpp"
#include "nn_ring.hpp"
#include "nn_room.hpp"

// A step of a value head, on NoC 0: all that a slot keeps, from GDDR and back. On NoC 1 what comes from the banks shares the two columns of the
// grid that have them, and with a hundred cores that is four times slower. This kernel also adds up the decays, and tells the compute kernel
// what to do. With NN_TOLD the memory that brings weights stands still until the states have come (nn_ring.hpp).
using namespace delta;

namespace {
// Transactions, each for the runs that the core has room for
constexpr uint32_t of_rows = 1, of_state = of_rows+ahead, of_window = of_state+ahead, of_head = of_window+ahead, of_errors = of_head+ahead;
// Even with all the padding, a face of the errors takes at most a read and two reads of zeros.
static_assert(of_errors+ahead <= 16 && MEM_ZEROS_SIZE >= 512 && nn::counted(3*key+12*value));
static_assert(nn::counted(4*key+32) && nn::counted(state));

// What the slot keeps for this head
struct Page {
    const uint32_t matrix, page;
    uint64_t at(uint32_t offset) const { return nn::page(matrix, page_bytes, page, offset); }

    // Ask for n of the kept rows, from row j = 32 b on. What is not there becomes zero in the errors, for a weight of zero does not take away what
    // is not a number. The compute kernel takes care of the keys.
    void ask(uint32_t j, uint32_t n, uint32_t to, uint32_t errors = 0) const {
        const uint64_t from = at(kept_at(j));
        if (n == 32 || rows != 32 || updates != 1) {
            if (n > 16) noc_async_read(from, to, 4096*key);
            else for (uint32_t t = 0; t < key; ++t) noc_async_read(from+4096*t, to+4096*t, 2048);
        } else {
            // The two bottom faces of a tile often have only a few useful rows.
            const uint32_t first = n > 16 ? 2048 : 0, part = 64*(n-(first ? 16 : 0));
            for (uint32_t t = 0; t < key; ++t) {
                const uint32_t offset = 4096*t;
                if (first) noc_async_read(from+offset, to+offset, first);
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t start = offset+first+1024*half;
                    noc_async_read(from+start, to+start, part);
                }
            }
        }
        if (together && errors) return;
        if (errors) noc_async_read_set_trid(errors);
        errors_of(from, n, to);
    }
    static void errors_of(uint64_t from, uint32_t n, uint32_t to) {
        if (n == 32) {
            noc_async_read(from+4096*key, to+4096*key, 4096*value);
            return;
        }
        for (uint32_t t = key; t < kept_tiles; ++t)
            for (uint32_t face = 0; face < 4; ++face) {
                const uint32_t top = face/2*16, some = n <= top ? 0 : n-top < 16 ? n-top : 16, offset = 4096*t+1024*face;
                if (some) noc_async_read(from+offset, to+offset, 64*some);
                zero(to+offset+64*some, 64*(16-some));
            }
    }
    static void zero(uint32_t to, uint32_t bytes) {
        for (uint32_t some; bytes; to += some, bytes -= some) {
            some = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), to, some);
        }
    }
};

// Small rows 0..n-1 of a pass, from tiles in which they are the rows row_of(j), become the rows g.. of those at to(g). 64 bytes for 16 columns
template<bool posted, class To>
inline void file(uint32_t from, uint32_t tiles, uint32_t n, uint32_t g, To to) {
    for (uint32_t j = 0; j < n;) {
        const uint64_t there = to(g+j);
        noc_async_write_one_packet_set_state<posted>(there, 64);
        do {
            for (uint32_t t = 0; t < tiles; ++t)
                for (uint32_t half = 0; half < 2; ++half)
                    noc_async_write_one_packet_with_state<posted>(from+4096*t+within(row_of(j), half, 64),
                                                          static_cast<uint32_t>(there)+4096*t+within((g+j)%32, half, 64));
        } while (++j < n && (g+j)%32);
    }
}

// The tile of the decays: what it says of the window, n rows with the decays c (fixed point) since S.
inline void window_decays(nn::word* to, const uint32_t* c, uint32_t n) {
    const uint32_t last = n ? c[n-1] : 0;
#pragma GCC unroll 4
    for (uint32_t i = 0; n && i < 32; ++i) {
        const uint32_t x = i < n ? floating(last-c[i]) : never;
#pragma GCC unroll 4
        for (uint32_t l = 0; l < 4; ++l) to[c_window+i/16*256+16*l+i%16] = x;
    }
#pragma GCC unroll 16
    for (uint32_t i = 0, x = floating(last); i < 64; ++i) to[c_last+i] = x;
}

// What it says of m tokens. sums: the decay of every small row since the window
inline void pass_decays(nn::word* to, uint32_t m, uint32_t* sums) {
    cb_wait_front(cb_factors, 1);
    invalidate_l1_cache();
    for (uint32_t row = 0, sum = 0; row < (m*span+3)/4*4; ++row) {
        const uint32_t t = row/span, u = row%span, j = t*updates+u;
        uint32_t x = 0, b = 0;
        if (t < m && u < updates) {
            const auto from = rate(get_read_ptr(cb_factors), j);
            sums[j] = sum += fixed(from[0]);
            b = from[1];
        } else if (t < m && is_query(row)) {
            b = nn::bits(1.f);
        }
        if (t < m) x = floating(sum);
#pragma GCC unroll 8
        for (uint32_t i = 0; i < 16; i += 2) to[16*row+i] = x, to[16*row+i+1] = b;
#pragma GCC unroll 4
        for (uint32_t l = 0; l < 4; ++l) to[c_columns+16*l+row] = x, to[b_columns+16*l+row] = is_query(row) ? 0 : b;
    }
    cb_pop_front(cb_factors, 1);
}

inline void send_decays(nn::word* tile, uint32_t in_window) {
    tile[how_many] = in_window;
    nn::settle(&tile[how_many]);
    cb_push_back(cb_decay, 1);
}

inline void hand_over(uint32_t cb, uint32_t pages) {
    cb_reserve_back(cb, pages);
    cb_push_back(cb, pages);
}
inline void take(uint32_t cb) {
    cb_wait_front(cb, 1);
    cb_pop_front(cb, 1);
}

// The second lane does only the fold. Both sides have the same buffers, at the beginning of a run.
inline void help(uint32_t head, uint32_t states, nn::word* decays) {
    const uint32_t flag = get_semaphore(0), owner = peer(0), window = get_write_ptr(cb_kept);
    nn::until(nn::words(flag), 1);
    const uint32_t n = *nn::words(flag)-1;
    if (!n) return;
    stamp(14);
    noc_async_read(nn::at(owner, head), head, head_bytes);
    noc_async_read_barrier();
    invalidate_l1_cache();
    noc_async_read(nn::at(owner, window), window, 4096*kept_tiles);
    noc_async_read(nn::at(owner, states), states, 4096*state);
    tell(job_fold, nn::words(head)[0] ? 0 : is_empty, 0, 0);
    uint32_t c[32];
    for (uint32_t i = 0; i < n; ++i) c[i] = nn::words(head)[16+i];
    cb_reserve_back(cb_decay, 1);
    window_decays(decays, c, n);
    send_decays(decays, n);
    noc_async_read_barrier();
    stamp(15);
    hand_over(cb_kept, kept_tiles), hand_over(cb_state_exact, state);
    take(cb_folded);
    stamp(16);
    noc_async_write(states, nn::at(owner, states), 4096*state);
    nn::tell(owner, flag);                                     // all of S is back before it can be used or written to GDDR
    stamp(17);
}
}  // namespace

void kernel_main() {
    [[maybe_unused]] const uint32_t start = nn::clock();
    const uint32_t conv = get_common_arg_val<uint32_t>(3), matrix = get_common_arg_val<uint32_t>(4), weights = get_common_arg_val<uint32_t>(5);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(1), stamp(1);
    invalidate_l1_cache();
    const uint32_t raw = get_write_ptr(cb_raw), states = get_write_ptr(cb_state_exact), heads_at = get_write_ptr(cb_head);
    const uint32_t keys = get_read_ptr(cb_keys), errors = get_read_ptr(cb_errors);
    const auto decays = nn::words(get_write_ptr(cb_decay));
    const auto page_of = [&](const Runs& r) { return Page{matrix, r.slot()*heads+my_head()}; };
    const auto ring_row = [&](const Runs& r, uint32_t at) { return nn::page(conv, ring*raw_bytes, page_of(r).page, at%ring*raw_bytes); };
    const auto raw_row = [&](uint32_t k, uint32_t i) { return raw+(k%ahead*raw_pages+i*wide)*piece_bytes; };
    const auto head_of = [&](uint32_t k) { return heads_at+k%ahead*head_bytes; };

    // S is needed last. Do not send it ahead of the first window. Of later runs it can come during the preceding one.
    const auto state_of = [&](const Runs& r, uint32_t k) {
        noc_async_read_set_trid(of_state+k%ahead);
        noc_async_read(page_of(r).at(state_at), states+k%ahead*4096*state, 4096*(state-half_state));
    };
    Runs asked(table), now(table);
    uint32_t next = 0;
    const auto ask = [&] {
        if (!asked.next()) return;
        const uint32_t k = next++, p = asked.position();
        if (p) {
            noc_async_read_set_trid(of_head+k%ahead);
            noc_async_read(page_of(asked).at(0), head_of(k), head_bytes);
        }
        noc_async_read_set_trid(of_rows+k%ahead);
        for (uint32_t i = 0; i < taps-1; ++i) {
            const uint32_t there = p+i >= taps-1 ? raw_bytes : 0;
            if (there) noc_async_read(ring_row(asked, p+i-(taps-1)), raw_row(k, i), raw_bytes);
            Page::zero(raw_row(k, i)+there, wide*piece_bytes-there);                    // z, too: 0 times anything is not 0
        }
        if (!k) {
            const uint64_t from = nn::page(weights, NN_WEIGHTS, my_head(), steps_at);
            const uint32_t to = get_write_ptr(cb_taps);
            // One token uses only the first half of each tap tile. A core with a second run might need the other half for it.
            if (rows > 1 && updates == 1 && wide == 16 && asked.tokens == 1 && table[1] <= lanes) {
#pragma GCC unroll 4
                for (uint32_t t = 0; t < taps; ++t) noc_async_read(from+t*2048, to+t*2048, 1024);
                noc_async_read(from+8192, to+8192, 128*value);
            } else noc_async_read(from, to, steps_bytes);
        }
        if (together) {
            static_assert(nn::counted(4*key+4*(taps-1)+1));
            const uint32_t line = get_common_arg_val<uint32_t>(0), dest = raw_row(k, taps-1);
            first_rows<1>(line, source(my_head(), 0, 0), key, dest);
            first_rows<1>(line, source(my_head(), 0, key), key, dest+key*piece_bytes);
        } else if (asked.five()) {
            static_assert(nn::counted(4*8*key+4*(taps-1)+1));
            const uint32_t line = get_common_arg_val<uint32_t>(0), dest = raw_row(k, taps-1);
            first_rows_n(asked.tokens, line, source(my_head(), 0, 0), key, dest);
            first_rows_n(asked.tokens, line, source(my_head(), 0, key), key, dest+key*piece_bytes);
        } else if (asked.four()) {
            static_assert(nn::counted(8*key*updates+4*(taps-1)+1));
            const uint32_t line = get_common_arg_val<uint32_t>(0), dest = raw_row(k, taps-1);
            for (uint32_t u = 0; u < updates; ++u)
                first_rows<4>(line, source(my_head(), u, key), key, dest+(u*record+key)*piece_bytes);
        }
        if (p && k) state_of(asked, k);
    };

    // Then what the head of its page says. S has everything before position `base`, and with 0 it is nothing. The `old` small rows since then
    // were accepted. If they and the new ones are too many for the window, S takes them first, and begins again at p.
    struct Found { uint32_t base, old, window; bool full; };
    const auto look = [&](const Runs& r, uint32_t k) {
        noc_async_read_barrier_with_trid(of_head+k%ahead);
        stamp(11);
        invalidate_l1_cache();
        const uint32_t p = r.position(), base = p ? nn::words(head_of(k))[0] : 0, old = (p-base)*updates, small = r.tokens*updates;
        const Found it{base, old, get_write_ptr(cb_kept), old && old+small > 32};
        noc_async_read_set_trid(of_window+k%ahead);
        if (old) page_of(r).ask(0, old < 32 ? old : 32, it.window, of_errors+k%ahead);
        else if (r.tokens > tokens_of_pass) for (uint32_t v = 0; v < value; ++v) Page::zero(it.window+4096*(key+v), 4096);
        if (p && !k) state_of(r, k);
        return it;
    };
    ask();
    stamp(2);

    Runs after(table);
    if (!after.next() && NN_TOLD) {                             // no run is for this core
        while (nn::clock()-start < NN_READING*table[1]) {}
        nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);
    }
    const bool pair = NN_HELPER && table[1] == 1 && (updates == 1 ? table[0] >= 5 && table[0] <= 8 : table[0] == 4), beside = sharing_keys(table);
    if (pair && my_lane() == 1) help(heads_at, states, decays);
    if (beside && my_lane() == key_lane) tell(job_keys, table[0], 0, 0);
    Found found{};
    for (uint32_t k = 0; now.next(); ++k) {
        const uint32_t p = now.position(), m = now.tokens;
        const Page page = page_of(now);
        const auto kept = nn::words(head_of(k));
        const bool more = after.next();                         // whether a run comes behind this one: `after` is there
        tell(beside ? job_without_keys : job_pass, m < tokens_of_pass ? m : tokens_of_pass, 0, 0);
        const auto send_rows = [&] {
            noc_async_read_barrier_with_trid(of_rows+k%ahead);
            stamp(3);
            if (!k) cb_push_back(cb_taps, 5);
            take(cb_here);
            hand_over(cb_raw, raw_pages);
            stamp(4);
        };
        if constexpr (together) send_rows();
        if (!k) {
            found = look(now, k);
            if (ahead > 1 && more) ask();
        }
        if constexpr (!together) send_rows();
        const uint32_t base = found.base, old = found.old;
        const bool full = found.full;
        uint32_t window = found.window;
        bool nothing = !base;
        const bool away = pair && full && old <= 32;
        if (pair && !away) nn::raise(peer(1), get_semaphore(0));
        for (uint32_t b = 0; full && !away && 32*b < old; ++b) tell(job_fold, !b && nothing ? is_empty : 0, 0, 0);
        tell(job_finish, (nothing && !full ? is_empty : 0) | (m <= tokens_of_pass ? is_last : 0), 0, 0);
        uint32_t c[32], count = full ? 0 : old, filed = count, before = 0;          // the window; the rows in the page; the decay that S in L1 has more
        for (uint32_t i = 0; i < count; ++i) c[i] = kept[16+i];

        for (uint32_t done = 0; done < m; done += tokens_of_pass) {
            const uint32_t some = m-done < tokens_of_pass ? m-done : tokens_of_pass, mine = some*updates;
            const bool last = done+some >= m, over = done && count+mine > 32;
            if (done) {
                tell(job_pass, some, done, 0);
                if (over) tell(job_fold, nothing ? is_empty : 0, 0, 0);
                nothing = nothing && !over;
                tell(job_finish, (nothing ? is_empty : 0) | (last ? is_last : 0), 0, 0);
            }
            const uint32_t seen = over ? 0 : count;             // rows of the window for this pass
            uint32_t sums[32];
            cb_reserve_back(cb_decay, 1);
            window_decays(decays, c, seen);
            pass_decays(decays, rows == 1 ? 1 : some, sums);
            send_decays(decays, seen);
            if (!done) noc_async_read_barrier_with_trid(of_window+k%ahead);
            // The products with the keys can start before the errors arrive. Only the product with S needs both.
            if (seen) hand_over(cb_kept, done ? kept_tiles : key);
            stamp(5);
            // One row can get its keys and start the products without even issuing the reads for the errors.
            if constexpr (together) if (old) {
                noc_async_read_set_trid(of_errors);
                Page::errors_of(page.at(kept_at(0)), old, window);
            }

            if (away) {                                       // one pass; S is not needed locally until the product after the solves
                noc_async_read_barrier_with_trid(of_errors);
                noc_async_read_barrier_with_trid(of_state);
                take(cb_half);
                nn::raise(peer(1), get_semaphore(0), old+1);
                stamp(14);
            }
            take(cb_filed);
            file<true>(keys, key, mine, filed, [&](uint32_t g) { return page.at(kept_at(g)); });
            stamp(6);
            const auto fold = [&](const uint32_t* its, uint32_t rows_there) {
                cb_reserve_back(cb_decay, 1);
                window_decays(decays, its, rows_there);
                send_decays(decays, rows_there);
                hand_over(cb_kept, kept_tiles);
                take(cb_folded);
            };
            if (!done) {
                for (uint32_t i = 0; i < m; ++i) {              // the query of a token stands at each of its small rows
                    const uint32_t from = raw_row(k, taps-1+i);
                    const uint64_t to = ring_row(now, p+i);
                    if constexpr (updates == 1) {
                        noc_async_write<NOC_MAX_BURST_SIZE+1, true, true>(from, to, raw_bytes);
                    } else {
                        for (uint32_t u = 0; u < updates; ++u) {
                            const uint32_t at = u*record*piece_bytes, q = key*piece_bytes;
                            noc_async_write<NOC_MAX_BURST_SIZE+1, true, true>(from+(updates-1)*record*piece_bytes, to+at, q);
                            noc_async_write<NOC_MAX_BURST_SIZE+1, true, true>(from+at+q, to+at+q, record*piece_bytes-q);
                        }
                    }
                }
                if (away) {
                    nn::until(nn::words(get_semaphore(0)), 1);
                    stamp(15);
                } else {
                    noc_async_read_barrier_with_trid(of_errors+k%ahead);
                    if (seen) hand_over(cb_kept, value);
                    stamp(12);
                    noc_async_read_barrier_with_trid(of_state+k%ahead);
                    stamp(13);
                    take(cb_half);
                }
                if constexpr (NN_TOLD) if (!more) nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);
                hand_over(cb_state, state), hand_over(cb_state_exact, state);
                stamp(7);
                for (uint32_t b = 0, since = 0; full && !away && b < old; b += 32) {
                    const uint32_t there = old-b < 32 ? old-b : 32;
                    if (b) {
                        noc_async_read_set_trid(of_window+k%ahead);
                        page.ask(b, there, window = get_write_ptr(cb_kept));
                        noc_async_read_barrier_with_trid(of_window+k%ahead);
                    }
                    uint32_t its[32];
                    for (uint32_t i = 0; i < there; ++i) its[i] = kept[16+b+i]-since;
                    since = kept[16+b+there-1];
                    fold(its, there);
                }
                if (full) {
                    noc_async_write<NOC_MAX_BURST_SIZE+1, true, true>(states+k%ahead*4096*state, page.at(state_at), 4096*state);
                    nothing = false;
                    stamp(8);
                }
            }
            if (over) {                                         // S in the page stays as it is: these rows can be taken back
                fold(c, count);
                before += c[count-1], count = 0;
            }
            Found then{};
            if (last && more) then = look(after, k+1);          // nothing goes to cb_kept any more for this run

            cb_wait_front(cb_errors, value);
            stamp(9);
            file<true>(errors, value, mine, filed, [&](uint32_t g) { return page.at(kept_at(g)+4096*key); });
            const uint32_t since = count ? c[count-1] : 0;
            for (uint32_t j = 0; j < mine; ++j) kept[16+filed+j] = before+since+sums[j];
            if (last) {
                kept[1] = filed+mine, kept[0] = full ? p : base;
                nn::settle(&kept[0]);
                // A burst of DRAM write acks alongside long reads can stall Blackhole. Both pages have the same
                // bank and VC. The ack of the header covers this run's earlier posted writes to both of them.
                noc_async_posted_writes_flushed();
                noc_async_write(head_of(k), page.at(0), head_bytes);
                found = then;
            } else {                                            // for the next pass these rows belong to the window
                if (const uint32_t to = get_write_ptr(cb_kept); to != window) {
                    noc_async_read_set_trid(of_window+k%ahead);
                    for (uint32_t t = 0; t < kept_tiles; ++t) noc_async_read(get_noc_addr(window+4096*t), to+4096*t, 4096);
                    noc_async_read_barrier_with_trid(of_window+k%ahead);
                    window = to;
                }
                file<false>(keys, key, mine, count, [&](uint32_t) { return get_noc_addr(window); });
                file<false>(errors, value, mine, count, [&](uint32_t) { return get_noc_addr(window+4096*key); });
                noc_async_write_barrier();
                for (uint32_t j = 0; j < mine; ++j) c[count+j] = since+sums[j];
                count += mine;
            }
            filed += mine;
            if (last) noc_async_writes_flushed();
            else noc_async_posted_writes_flushed();
            cb_pop_front(cb_errors, value);
        }
        if (more) {                                             // the place of this run is free: for the one after the next
            cb_reserve_back(cb_raw, ahead*raw_pages), cb_reserve_back(cb_state_exact, ahead*state), cb_reserve_back(cb_state, ahead*state);
            hand_over(cb_again, 1);
            ask();
        }
    }
    tell(job_end, 0, 0, 0);
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    if constexpr (NN_TOLD || NN_HELPER) noc_async_atomic_barrier();
    stamp(10);
}
