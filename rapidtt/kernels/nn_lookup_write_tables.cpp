#include "nn_lookup_turns.hpp"
#include "nn_lookup_write.hpp"

// On NoC 1, from GDDR: the scales of the norms, and cos and sin for the rows of a core. For the key of a group also what older steps have
// left of it.
using namespace lookup;

namespace {
inline void read(uint32_t argument, uint32_t size, uint32_t page_number, uint32_t to) {
    noc_async_read(nn::page(get_common_arg_val<uint32_t>(argument), size, page_number), to, size);
}
// which: 0 for the keys of the index, 1 for queries, 2 for K, 3 for the queries for the index, or 1 to 4 for what these get behind their
// layer norm. There is a copy in every bank.
inline void read_scale(uint32_t which, uint32_t cb, uint32_t tile = 0) {
    read(1, get_tile_size(cb), which*nn::banks+nn::me()%nn::banks, get_write_ptr(cb)+tile*get_tile_size(cb));
}

// From the sharded projection line to the same places as share_out() on NoC 0. The receiving core need not have a shard.
template <bool index> inline void collect(uint32_t r, uint32_t position, uint32_t v) {
    constexpr uint32_t each = index && NN_APART ? NN_APART_EACH : NN_EACH;
    const uint32_t line = get_common_arg_val<uint32_t>(index ? 5 : 4), to = get_write_ptr(index ? cb_part : cb_fresh);
    const uint32_t first = index ? NN_AT_IK : NN_AT_KV+2*tiles*v;
    for (uint32_t i = 0; i < (index ? key_tiles : 2*tiles); ++i) {
        const uint32_t c = first+i, tile = line+c%each*line_rows*64;
        const uint64_t from = nn::at(c/each, tile);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t at = index ? half(32, 4*i+position%4, h, 32) : i/tiles*2048+32*place(i%tiles, h, position%4);
            noc_async_read_one_packet(from+half(line_rows, r, h, 32), to+at, 32);
        }
    }
}

// A half of a row in BF16
inline void copy(uint32_t from, uint32_t to) {
    const auto a = nn::words(from), b = nn::words(to);
    const uint32_t w = a[0], x = a[1], y = a[2], z = a[3], p = a[4], q = a[5], r = a[6], s = a[7];
    b[0] = w, b[1] = x, b[2] = y, b[3] = z, b[4] = p, b[5] = q, b[6] = r, b[7] = s;
}

// n turns for a tile, whose lower half is free: cos in one of the rows 0..7, and sin eight rows below. of(i): a Turn, row(i): the row
template <typename Of, typename Row> inline void send_turns(uint32_t cb, uint32_t n, Of of, Row row) {
    const uint32_t tile = get_write_ptr(cb);
    place_turns(get_common_arg_val<uint32_t>(2), n, tile+1024, of,
                [&](uint32_t i, uint32_t h) { return tile+half(32, h/2*8+row(i), h%2, 32); });
    cb_push_back(cb, 1);
}

// at(r): the row of the turns of row r of the step
template <typename At>
inline void fetch(const Rows& rows, uint32_t which, uint32_t scale, uint32_t turns, uint32_t r, uint32_t end, At at) {
    read_scale(which, scale);
    send_turns(turns, end-r, [&](uint32_t i) { return turn_of(rows.turn(r+i)); }, [&](uint32_t i) { return at(r+i); });
    cb_push_back(scale, 1);
}

// The key of a group: its older positions go beside those of this step. It turns by the first one.
inline void fetch_group(const Rows& rows, uint32_t r) {
    read_scale(0, cb_key_scale);
    if constexpr (every > 1) {
        const uint32_t position = rows.position(r), older = position%every, tile = get_write_ptr(cb_key_turns), room = tile+1024;
        // A step has only text. Ask for the first turn with the older rows, into the free rows 4..7. Check it: the group may start in an image.
        const uint32_t expected = greatest(rows.turn(r), older)-older;
        read(2, angle, expected, tile+128);
        for (uint32_t i = 0; i < older; ++i) read(3, ring_page, rows.slot(r)*ring+(position-older+i)%ring, room+i*ring_page);
        noc_async_read_barrier();
        for (uint32_t i = 0; i < older; ++i)
            for (uint32_t h = 0; h < 2*key_tiles; ++h) copy(room+i*ring_page+32*h, get_write_ptr(cb_part)+half(32, h/2*4+i, h%2, 32));
        const auto kept = nn::words(room+32*2*key_tiles);
        const Turn first = older ? Turn{kept[0], kept[1], kept[2]} : turn_of(rows.turn(r));
        if (first.time == expected && first.row == expected && first.column == expected) {
            for (uint32_t h = 0; h < 4; ++h) copy(tile+128+32*h, tile+half(32, h/2*8, h%2, 32));
            nn::settle(tile+half(32, 8, 1, 32)+28);
            cb_push_back(cb_key_turns, 1);
        } else send_turns(cb_key_turns, 1, [&](uint32_t) { return first; }, [](uint32_t) { return 0; });
    }
    noc_async_read_barrier();
    cb_push_back(cb_key_scale, 1);
    nn::until(nn::words(get_semaphore(sem_part)), key_tiles);
    cb_push_back(cb_part, 1);
}
}  // namespace

void kernel_main() {
    const uint32_t me = nn::me(), mine = cores-1-me;
    const Rows rows;
    if (!rows.n) return;
#if NN_NORM
    if (queries && me < blocks*kv && me/kv*share < rows.n)
        fetch(rows, 1, cb_scale, cb_turns, me/kv*share, least((me/kv+1)*share, rows.n), [](uint32_t r) { return r%share; });
    const uint32_t b = me-first_iq;
    if (queries && b < iq_blocks && b*iq_rows < rows.n && NN_INDEX && rows.any_chosen())
        fetch(rows, 3, cb_iq_scale, cb_iq_turns, b*iq_rows, least((b+1)*iq_rows, rows.n), [](uint32_t r) { return r%iq_rows; });
#endif
#if NN_CENTRED
    const uint32_t b = me-first_iq;
    if (queries && b < iq_blocks && b*iq_rows < rows.n && NN_INDEX && rows.any_chosen()) {
        for (uint32_t t = 0; t < key_tiles; ++t) read_scale(1+t, cb_iq_scale, t);
        noc_async_read_barrier();
        cb_push_back(cb_iq_scale, key_tiles);
    }
#endif
    if (facts) rows.quads([&](uint32_t quad, uint32_t r, uint32_t end) {
#if NN_NORM
        // The read barrier in fetch() covers the row too. For either kind of writer signal the local mover only after the reads.
        if (quad == mine/stored) {
            if (pull(rows, r, end)) collect<false>(r, rows.position(r), mine%stored);
            fetch(rows, 2, cb_scale, cb_turns, r, end, [&](uint32_t i) { return rows.position(i)%4; });
            if (pull(rows, r, end)) *nn::words(get_semaphore(sem_fresh)) = 2*tiles;
        }
        if (quad == me-first_key && pull(rows, r, end)) {
            collect<true>(r, rows.position(r), 0);
            noc_async_read_barrier();
            *nn::words(get_semaphore(sem_part)) = key_tiles;
        }
#endif
        if (quad == me-first_key && whole(rows.position(end-1))) fetch_group(rows, r);
    });
}
