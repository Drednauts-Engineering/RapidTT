#pragma once
#include "nn_io.hpp"
#include "nn_attn.hpp"
// What both movers of the attention do: read the cache, and send results to the line.
//
// Common arguments: the table of the rows, the window (0: none), the table of the pages and how many of them a slot has, the cache of the keys and
// that of the values, the line of the projections, that of the results, the angles, the factors of the norms, whether the rows turn.
namespace attn {
constexpr uint32_t tile_bytes = 2048, row_bytes = 32;       // of a tile in BF16, of a row of one of its faces
constexpr uint32_t height = NN_TILE, line_bytes = height*64;        // rows of a tile of the lines, bytes of such a tile
constexpr uint32_t batch_tiles = 8*batch, batch_bytes = batch_tiles*past::bytes;

inline uint32_t argument(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// Where the left half of a row is in a tile of so many rows. The right one is a face further.
template <uint32_t rows>
constexpr uint32_t spot(uint32_t row) { return rows == 32 ? row/16*1024+row%16*row_bytes : row*row_bytes; }
template <uint32_t rows>
constexpr uint32_t face = rows == 32 ? 512 : rows*row_bytes;

// n rows of a tile column go to another core: from place i of the tiles at a on to place j of those at b. Rows that stay together in a face of both
// take one packet.
template <uint32_t rows_a, uint32_t rows_b>
inline void send_rows(uint32_t a, uint32_t i, uint64_t b, uint32_t j, uint32_t n) {
    constexpr uint32_t of_a = rows_a == 32 ? 16 : rows_a, of_b = rows_b == 32 ? 16 : rows_b;
    while (n) {
        uint32_t m = n;
        if (const uint32_t rest = of_a-i%of_a; rest < m) m = rest;
        if (const uint32_t rest = of_b-j%of_b; rest < m) m = rest;
        const uint32_t from = a+spot<rows_a>(i);
        const uint64_t to = b+spot<rows_b>(j);
        noc_async_write_one_packet(from, to, m*row_bytes);
        noc_async_write_one_packet(from+face<rows_a>, to+face<rows_b>, m*row_bytes);
        i += m, j += m, n -= m;
    }
}

// An address in the L1 of core i of the slab of a run whose slab has `wide` columns
inline uint64_t seat_at(uint32_t run, uint32_t wide, uint32_t i, uint32_t address) {
    uint32_t y = 0;
    while (i >= wide) i -= wide, ++y;                       // sooner done than a division
    const auto c = get_virtual_coord_from_worker_logical_coord(run*wide+i, y);
    return get_noc_addr(c.x, c.y, address);
}

// The old rows that a strip of members scores, in batches: first all of its first KV head. A batch has the keys by columns, `batch` tiles in each,
// then the values by rows, and number j is in place j%room, on every member. The lowest member of the strip is its reader. It brings some of them
// over each NoC, and sends all of them to the others over NoC 1, in their order. When every member is through with a batch, its place is free.
class Old {
    const Run run;
    const Part me;
    const Cache cache;
    const uint32_t slab, wide, strip, here, base;
    const uint32_t each, batches;                           // of a KV head, and of all
    uint32_t next = 0;                                      // the batch that this processor reads next, or is reading
    bool reading = false;
    uint32_t read = 0;                                      // batches that this processor has read
    uint32_t come = 0, gone = 0, other = 0;                 // for NoC 1: batches that all have got, that this member is through with; read over NoC 0

    static nn::word* flag(uint32_t semaphore) { return nn::words(get_semaphore(semaphore)); }
    static bool up_to(uint32_t semaphore, uint32_t value) { return static_cast<int32_t>(*flag(semaphore)-value) >= 0; }
    // Over NoC 1? That has less room: 3 of 8 come over it, also if every member has only one.
    bool over_1(uint32_t j) const { return 0x49 >> (j+me.member)%8 & 1; }
    void skip() {
        while (next < batches && over_1(next) != (noc_index == 1)) ++next;
    }
    bool reader() const { return here == me.lower; }

    void begin(uint32_t j) {
        const uint32_t keys = argument(4), values = argument(5), head = me.head+j/each, row = me.from+j%each*batch;
        const uint32_t to = base+j%room*batch_bytes;
        for (uint32_t b = 0; b < batch && row+b < me.to; ++b) {
            const uint32_t page = cache.tile(run.slot, head, row+b);
            for (uint32_t c = 0; c < 4; ++c) {
                noc_async_read(nn::page(keys, past::bytes, page+c), to+(c*batch+b)*past::bytes, past::bytes);
                noc_async_read(nn::page(values, past::bytes, page+c), to+(4*batch+4*b+c)*past::bytes, past::bytes);
            }
        }
        reading = true;
    }
    void bring() {
        if (reading && ncrisc_noc_reads_flushed(noc_index)) {
            reading = false;
            ++read, ++next;
            skip();
            if (noc_index == 0) {
                *flag(sem_read) = read;
                nn::settle(flag(sem_read));
            }
        }
        if (!reading && next < batches && (next < room || up_to(sem_free+next%room, next/room*strip))) begin(next);
    }
    // Is batch `come` there, for the reader?
    bool complete() const { return over_1(come) ? come < next : up_to(sem_read, other+1); }

public:
    Old(const Run& run, const Plan& p, const Part& me, uint32_t slab, uint32_t here, uint32_t window) :
        run(run), me(me), cache(argument(2), argument(3), window, kv), slab(slab), wide(p.wide), strip(p.strip), here(here), base(get_write_ptr(cb_old)),
        each(up(me.to-me.from, batch)), batches(p.every*each) {
        if (reader()) skip();
        else next = batches;
    }
    bool busy() const { return noc_index == 0 ? next < batches : come < batches || gone+room < batches; }
    // Goes on, as far as that does not mean to wait. What NoC 1 has to do for a strip is in `cast`: only its kernel has multicasts.
    template <class Cast>
    void poll(Cast&& cast) {
        if (reader()) bring();
        if (noc_index == 0) return;
        if (come < batches && (reader() ? complete() : up_to(sem_there, come+1))) {
            if (reader()) {
                other += !over_1(come);
                if (strip > 1) cast(core_of(slab, wide, me.upper), core_of(slab, wide, me.lower), base+come%room*batch_bytes, come+1);
            }
            cb_push_back(cb_old, batch_tiles);
            ++come;
        }
        if (gone < come && cb_pages_reservable_at_back(cb_old, (room-(come-gone)+1)*batch_tiles)) {
            if (gone+room < batches) nn::raise(core_of(slab, wide, me.lower), get_semaphore(sem_free+gone%room));
            ++gone;
        }
    }
};

// Of every result that this end has, half of the heads go to the line. The ends of the runs do not all begin with the same head: a core of the line
// cannot take in more than one of them can send. Where they go is found before the first one is there.
inline void deliver(const Run& run, const Homes& homes, const Ends& ends, uint32_t core) {
    const uint32_t line = argument(7), mine = ends.of(core), from = get_read_ptr(cb_out);
    struct {
        uint64_t to;
        uint32_t from, place, result;
    } gives[gives_most];
    uint32_t count = 0;
    for (uint32_t i = 0; i < mine; ++i) {
        const uint32_t r = ends.piece(core, i), n = ends.stacked(r), s = n%homes.tall, first = n/homes.tall*share+homes.stack.head(s), all = homes.stack.heads(s);
        for (uint32_t j = noc_index; j < all; j += 2) {
            const uint32_t h = (j+run.first)%all, column = 4*(first+h)+ends.column(r);
            for (uint32_t c = 0; c < ends.columns; ++c)
                gives[count++] = {nn::at((column+c)/NN_EACH_OUT, line+(column+c)%NN_EACH_OUT*line_bytes), from+(i*ends.columns+c)*tile_bytes,
                                  homes.stack.place(h), i};
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        const auto& g = gives[i];
        cb_wait_front(cb_out, ends.columns*(g.result+1));   // both movers read them, so nobody takes them away
        send_rows<32, height>(g.from, g.place, g.to, run.first, run.rows);
    }
}
}  // namespace attn
