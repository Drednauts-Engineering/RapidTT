#include "nn_lookup_records.hpp"
#include "mcast.hpp"  // one: core 0 sends the queries, once
#include "nn_lookup_write.hpp"

// On NoC 0
using namespace lookup;

namespace {
inline void write(uint32_t from, uint64_t to, uint32_t bytes) { noc_async_write_one_packet(from, to, bytes); }

// Both halves of row r of a tile of the line, to the places `left` and `right` of another core
inline void row(uint32_t tile, uint32_t r, uint64_t left, uint64_t right) {
    write(tile+half(line_rows, r, 0, 32), left, 32);
    write(tile+half(line_rows, r, 1, 32), right, 32);
}

// The tiles that this core has of a line
inline void take(uint32_t cb, uint32_t me, uint32_t each, uint32_t tiles) {
    if (me*each < tiles) cb_push_back(cb, each);
}

// What this core has of the projections goes to those that need it. A flag can overtake what was sent before it. So all of this comes
// twice: first the rows, and behind a barrier the flags. apart: of the line of the index
template <bool flags, bool apart = false> inline void share_out(const Rows& rows, uint32_t me, bool ask) {
    constexpr uint32_t each = apart ? NN_APART_EACH : NN_EACH, width = apart ? NN_APART : NN_WIDTH;     // each: tiles on a core of the line
    constexpr bool index = apart || !NN_APART;              // whether the line has what the index gets
    const uint32_t line = get_read_ptr(apart ? cb_apart : cb_line), size = get_tile_size(cb_line);
    const uint32_t raw = get_write_ptr(cb_raw), fresh = get_write_ptr(cb_fresh);
    for (uint32_t c = me*each, tile = line; c < least<uint32_t>((me+1)*each, width); ++c, tile += size) {
        // Huge in front of them:
        const uint32_t q = c-NN_AT_Q, k = c-NN_AT_KV, i = c-NN_AT_IK, a = c-NN_AT_IQ, s = c-NN_AT_SHARE;
        if (!apart && queries && q < heads*wide*tiles && q%(wide*tiles) < tiles) {
            const uint32_t head = q/(wide*tiles), t = q%(wide*tiles);
            for (uint32_t b = 0; b*share < rows.n; ++b) {
                if (flags) {
                    nn::raise(b*kv+head/fans, get_semaphore(sem_raw));
                    continue;
                }
                const uint64_t to = nn::at(b*kv+head/fans, raw+t*get_tile_size(cb_raw));
                for (uint32_t r = b*share; r < least((b+1)*share, rows.n); ++r) {
                    const uint32_t place = r%share*span+head%fans;
                    row(tile, r, to+half(tall, place, 0, 32), to+half(tall, place, 1, 32));
                }
            }
        } else if (!apart && facts && k < stored*2*tiles) {
            const uint32_t v = k/(2*tiles), t = k%tiles;
            rows.quads([&](uint32_t quad, uint32_t r, uint32_t end) {
                if (pull(rows, r, end)) return;
                const uint32_t core = cores-1-(quad*stored+v);
                if (flags) return nn::raise(core, get_semaphore(sem_fresh));
                const uint64_t to = nn::at(core, fresh+k/tiles%2*2048);
                for (; r < end; ++r) row(tile, r, to+32*place(t, 0, rows.position(r)%4), to+32*place(t, 1, rows.position(r)%4));
            });
        } else if (index && facts && i < key_tiles) {
            rows.quads([&](uint32_t quad, uint32_t r, uint32_t end) {
                if (pull(rows, r, end)) return;
                if (flags) return nn::raise(first_key+quad, get_semaphore(sem_part));
                const uint64_t to = nn::at(first_key+quad, get_write_ptr(cb_part));
                for (; r < end; ++r) {
                    const uint32_t place = 4*i+rows.position(r)%4;
                    row(tile, r, to+half(32, place, 0, 32), to+half(32, place, 1, 32));
                }
            });
        } else if (index && ask && a < asks*key_tiles) {
            for (uint32_t b = 0; b*iq_rows < rows.n; ++b) {
                if (flags) {
                    nn::raise(first_iq+b, get_semaphore(sem_iq_raw));
                    continue;
                }
                const uint64_t to = nn::at(first_iq+b, get_write_ptr(cb_iq_raw)+a%key_tiles*get_tile_size(cb_iq_raw));
                for (uint32_t r = b*iq_rows; r < least((b+1)*iq_rows, rows.n); ++r) {
                    const uint32_t place = r%iq_rows*asks+a/key_tiles;
                    row(tile, r, to+half(iq_tall, place, 0, 32), to+half(iq_tall, place, 1, 32));
                }
            }
        } else if (index && ask && shares && !s) {
            if (flags) nn::raise(0, get_semaphore(sem_iq));
            else for (uint32_t r = 0; r < rows.n; ++r)
                write(tile+half(line_rows, r, 0, 32), nn::at(0, get_common_arg_val<uint32_t>(7)+32*r), 32);
        }
    }
}

// The sums that this core has made of its part of x, to the blocks that divide by the deviation
inline void send_sums(const Rows& rows, uint32_t me) {
    cb_wait_front(cb_sums, 1);
    const uint32_t from = get_read_ptr(cb_sums), to = get_write_ptr(cb_all_sums), pair = me%8*8;
    for (uint32_t r = 0; r < rows.n; ++r) {
        const uint32_t i = r%iq_rows, place = i/4*4096+half(32, i%4*8+me/16, me/8%2, 64)+pair;
        write(from+half(line_rows, r, 0, 64)+pair, nn::at(first_iq+r/iq_rows, to+place), 8);
    }
    noc_async_write_barrier();
    for (uint32_t b = 0; b*iq_rows < rows.n; ++b) nn::raise(first_iq+b, get_semaphore(sem_iq_raw));
}

// A block of queries, of n tiles: from the cores of the line to core 0, through the norm if there is one. sums: tiles that came with them
template <bool norm, uint32_t sums = 0>
inline void gather(uint32_t semaphore, uint32_t count, uint32_t raw, uint32_t normed, uint32_t n, uint64_t to, uint32_t there, bool alone = false) {
    nn::until(nn::words(get_semaphore(semaphore)), count);
    uint32_t from = get_write_ptr(raw);
    if constexpr (norm) {
        cb_push_back(raw, n);
        if (sums) cb_push_back(cb_all_sums, sums);
        cb_wait_front(normed, n);
        from = get_read_ptr(normed);
    }
    const uint32_t bytes = n*get_tile_size(raw);
    noc_async_write(from, to, bytes);
    // With just one block it is already on core 0. Broadcast from here without waiting for our own copy and flag.
    if (alone) mcast::write(from, nn::over(0, cores-1, uint32_t(to)), bytes, cores-1);
    else nn::tell(0, get_semaphore(there));
}

// All of them, when core 0 has got so many parts, from there to all cores
inline void send(uint32_t semaphore, uint32_t parts, uint32_t queries, uint32_t bytes) {
    nn::until(nn::words(get_semaphore(semaphore)), parts);
    mcast::write(queries, nn::over(0, cores-1, queries), bytes, cores-1);
}

// Rows of the step next to each other in a quad: a page of all four positions, or what is new in it if there are older ones, or pages of
// their own. K and V of a record are in the same bank. Send K and the small pieces of V without replies, then ask for one
// reply on V for each bank (docs/engine.md, 5). The source tiles stay here to the end of the kernel.
template<bool last>
inline void keep(uint32_t buffer, uint32_t tile, uint32_t page_number, uint32_t position, uint32_t n, uint32_t v) {
    const uint32_t first = position%4;
    if constexpr (every == 4) {
        const uint64_t to = record_in(buffer, page_number, position/4, v);
        if (!first) return noc_async_write_one_packet<true, !last>(tile, to, record);
        for (uint32_t part = 0; part < 2; ++part) {
            const uint32_t step = part ? 16 : 1, begin = 64*part+step*first;
            noc_async_write_one_packet_set_state<true>(to, step*n);
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t offset = begin+step*4*i;
                noc_async_write_one_packet_with_state<true>(tile+offset, uint32_t(to)+offset);
            }
        }
        if (last) write(tile+first, to+first, n);
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            const uint64_t to = record_in(buffer, page_number, position+i, v);
            noc_async_write_one_packet<true, true>(tile+16*(first+i), to, 16);
            noc_async_write_one_packet<true, !last>(tile+64+256*(first+i), to+64, 256);
        }
    }
}

// What the rows r..end-1 leave for the key of their group, which may come in a later step
inline void keep_part(const Rows& rows, uint32_t r, uint32_t end) {
    const uint32_t from = get_write_ptr(cb_part), room = from+1024;         // the lower half of the tile is free
    for (; r < end; ++r) {
        const uint32_t position = rows.position(r), turn = room+position%4*16;
        const uint64_t to = nn::page(get_common_arg_val<uint32_t>(6), ring_page, rows.slot(r)*ring+position%ring);
        for (uint32_t h = 0; h < 2*key_tiles; ++h) noc_async_write_one_packet<true, true>(from+half(32, h/2*4+position%4, h%2, 32), to+32*h, 32);
        for (uint32_t i = 0; i < 3; ++i) nn::words(turn)[i] = rows.turn(r);
        nn::settle(turn+8);
        write(turn, to+32*2*key_tiles, 12);
    }
}

// The keys of n groups next to each other. Here they stand where they stand in the page.
inline void keep_keys(uint32_t page_number, uint32_t group, uint32_t n) {
    const uint32_t from = get_read_ptr(cb_key);
    const uint64_t to = nn::page(get_common_arg_val<uint32_t>(5), key_page, (page_number*groups_in_page+group%groups_in_page)/32);
    for (uint32_t h = 0; h < 2*key_tiles; ++h) {
        const uint32_t exponents = h/2*1088+half(32, group%32, h%2, 1), numbers = h/2*1088+64+half(32, group%32, h%2, 16);
        noc_async_write_one_packet<true, true>(from+exponents, to+exponents, n);
        if (h+1 == 2*key_tiles) write(from+numbers, to+numbers, 16*n);
        else noc_async_write_one_packet<true, true>(from+numbers, to+numbers, 16*n);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t me = nn::me();
    const Rows rows;
    if (!rows.n) return;
    const bool ask = NN_INDEX && rows.any_chosen();
    if (NN_CENTRED && ask) take(cb_x, me, x_each, x_tiles);
    take(cb_line, me, NN_EACH, NN_WIDTH);
    if (NN_APART) take(cb_apart, me, NN_APART_EACH, NN_APART);
    share_out<false>(rows, me, ask);
    if (NN_APART) share_out<false, true>(rows, me, ask);
    noc_async_write_barrier();
    share_out<true>(rows, me, ask);
    if (NN_APART) share_out<true, true>(rows, me, ask);

    if (queries) {
        const uint32_t q = get_common_arg_val<uint32_t>(4), iq = get_common_arg_val<uint32_t>(7), b = me-first_iq;
        const uint32_t bytes = tiles*get_tile_size(cb_raw), iq_tile = 2*32*iq_tall;
        const uint32_t used = (rows.n+share-1)/share*kv, iq_used = (rows.n+iq_rows-1)/iq_rows;
        if (NN_CENTRED && ask && me < x_cores) send_sums(rows, me);
        if (me < used) gather<NN_NORM>(sem_raw, fans*tiles, cb_raw, cb_queries, tiles, nn::at(0, q+me*bytes), sem_queries, used == 1);
        if (ask && b < iq_used)
            gather<true, NN_CENTRED*sum_tiles>(sem_iq_raw, asks*key_tiles+NN_CENTRED*x_cores, cb_iq_raw, cb_iq, key_tiles,
                                               nn::at(0, iq+(shares+b*key_tiles)*iq_tile), sem_iq);
        if (me == 0) {
            if (used > 1) send(sem_queries, used, q, used*bytes);
            if (ask) send(sem_iq, shares+iq_used, iq, (shares+iq_used*key_tiles)*iq_tile);
        }
    }

    const uint32_t mine = cores-1-me;
    if (facts) rows.quads([&](uint32_t quad, uint32_t r, uint32_t end) {
        const uint32_t position = rows.position(r);
        const uint32_t number = nn::words(get_common_arg_val<uint32_t>(1))[rows.slot(r)*256+position/page];
        if (quad == mine/stored) {
            nn::until(nn::words(get_semaphore(sem_fresh)), 2*tiles);
            cb_push_back(cb_fresh, 2);
            cb_wait_front(cb_packed, 2);
            const uint32_t tile = get_read_ptr(cb_packed);
            keep<false>(get_common_arg_val<uint32_t>(2), tile, number, position, end-r, mine%stored);
            keep<true>(get_common_arg_val<uint32_t>(3), tile+1088, number, position, end-r, mine%stored);
        }
        if (quad == me-first_key) {
            nn::until(nn::words(get_semaphore(sem_part)), key_tiles);
            if (every > 1) keep_part(rows, r, end);
            if (whole(rows.position(end-1))) {
                cb_wait_front(cb_key, key_tiles);
                keep_keys(number, position/every, every > 1 ? 1 : end-r);
            }
        }
    });
    if (facts) noc_async_posted_writes_flushed();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
