#include "nn_lookup_look.hpp"
#if NN_TOLD
#include "nn_ring.hpp"
#endif

// On NoC 0: K of the pieces of this core, and what the core makes of a piece to those that add it up. At the end the rows of the output,
// and this to GDDR if it is that of a chunk. On NoC 1: V, and the gates. Then the parts from other cores, and the sums over them to the
// line.
//
// With NN_TOLD the memory that fills rings with weights stands still while K and V come, and goes on in those of a core when this has all of its pieces (nn_ring.hpp).
using namespace lookup;

namespace {
constexpr bool values = NN_VALUES;
constexpr uint32_t cb = values ? cb_values : cb_keys;

inline void write(uint32_t from, uint32_t to) { noc_async_write_one_packet_with_state(from, to); }

// The quads of a piece become the rows of tiles.
inline void read(const Rows& rows, const Plan& plan, const Piece& piece) {
    const List& list = plan.list[piece.list];
    const uint32_t row = plan.copies > 1 ? rows.n-1 : list.first+list.count-1, position = rows.position(row);
    const auto numbers = nn::words(get_common_arg_val<uint32_t>(1))+rows.slot(row)*256;
    // The heads of several cards can have the same KV head: this card has the queries for `kv` of them, from this one on.
    const uint32_t first_v = NN_CARDS > 1 ? *nn::words(get_common_arg_val<uint32_t>(5))*stored/NN_CARDS : 0;
    cb_reserve_back(cb_scratch+values, 1);
    const uint32_t room = get_write_ptr(cb_scratch+values);
    constexpr uint32_t some = 4/every;                      // records of a quad
    const uint32_t begin = piece.from*some, n = piece.records(position);

    // What the index chose is on core `row`: how many, and their numbers.
    const nn::word* choice = nullptr;
    if (chosen(position) && begin < budget/every) {
        const uint32_t from = get_common_arg_val<uint32_t>(3)+4+4*begin;
        const uint32_t at = room+record*n+from%64;
        noc_async_read(nn::at(row, from), at, 4*least(n, budget/every-begin));
        noc_async_read_barrier();
        choice = nn::words(at);
    }
    nn::mark(8);
    if (plan.copies > 1 && nn::me()%plan.copies) {
        if constexpr (values && NN_GATE) noc_async_read_barrier();   // no read of the gates left when sort takes the command buffers
        nn::until(nn::words(get_semaphore(sem_records+values)), 1);
    } else {
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t group = !chosen(position) ? begin+i : begin+i < budget/every ? choice[i] : (position+1)/every;
            const auto at = record_at(get_common_arg_val<uint32_t>(2), numbers, group, first_v+piece.v);
            noc_async_read_one_packet(at, room+record*i, record);
        }
        nn::mark(9);
        noc_async_read_barrier();
        if (plan.copies > 1) {
            // Just one piece per core, so all have the same address of scratch and need no flag for its return.
            for (uint32_t i = 1; i < plan.copies; ++i) noc_async_write(room, nn::at(nn::me()+i, room), record*n);
            noc_async_write_barrier();
            for (uint32_t i = 1; i < plan.copies; ++i) nn::raise(nn::me()+i, get_semaphore(sem_records+values));
        }
    }
    nn::mark(10);
    cb_push_back(cb_scratch+values, 1);
    sort<true, tiles, 1, true>(n, room, get_write_ptr(cb));
}

// f(i) for all sums that get parts of a piece, for those of the block of queries b: i as in Plan::parts_of()
template <typename F> inline void each_sum(const List& list, const Piece& piece, uint32_t b, F f) {
    for (uint32_t r = greatest<uint32_t>(list.first, b*share); r < least<uint32_t>(list.first+list.count, (b+1)*share); ++r)
        for (uint32_t t = 0; t < tiles; ++t) f((r*kv+piece.v)*tiles+t);
}

// The parts of a piece, to the cores that add them up. The flags come when all parts of this core have arrived: say_so().
inline void send(const Plan& plan, const Piece& piece) {
    const List& list = plan.list[piece.list];
    const uint32_t there = get_write_ptr(cb_parts), end = list.first+list.count, size = get_tile_size(cb_sums);
    const uint32_t place = piece.part%stack*span;
    for (uint32_t b = list.first/share; b*share < end; ++b) {
        cb_wait_front(cb_tops, 1), cb_wait_front(cb_sums, tiles);
        const uint32_t tops = get_read_ptr(cb_tops), sums = get_read_ptr(cb_sums);
        each_sum(list, piece, b, [&](uint32_t i) {
            const uint32_t row = i/(kv*tiles)%share*span, t = i%tiles;
            const uint32_t to = there+i/cores*room*4096, sum = to+piece.part/stack*4096, top = to+(deep+piece.part/stack/2)*4096;
            noc_async_write_one_packet_set_state(nn::at(i%cores, to), 64*least<uint32_t>(16, span));
            for (uint32_t h = 0; h < span; h += 16) {       // More rows are not beside each other in a tile.
                write(sums+t*size+half(tall, row+h, 0, 64), sum+half(32, place+h, 0, 64));
                write(sums+t*size+half(tall, row+h, 1, 64), sum+half(32, place+h, 1, 64));
                write(tops+half(tall, row+h, 0, 64), top+half(32, place+h, piece.part/stack%2, 64));
            }
        });
        noc_async_writes_flushed();
        cb_pop_front(cb_tops, 1), cb_pop_front(cb_sums, tiles);
    }
}
inline void say_so(const Plan& plan, const Piece& piece) {
    const List& list = plan.list[piece.list];
    for (uint32_t b = list.first/share; b*share < uint32_t(list.first+list.count); ++b)
        each_sum(list, piece, b, [&](uint32_t i) { nn::raise(i%cores, get_semaphore(sem_parts)); });
}

// The sums over the parts for a row and its heads, to the line, or the flags behind them
template <bool flags> inline void send_total(uint32_t i) {
    const uint32_t r = i/(kv*tiles), v = i/tiles%kv, there = get_write_ptr(cb_rows), size = get_tile_size(cb_rows);
    if (!flags) cb_wait_front(cb_total, 1);
    const uint32_t from = get_read_ptr(cb_total);
    for (uint32_t h = 0; h < fans; ++h) {
        const uint32_t c = (v*fans+h)*tiles+i%tiles;
        if (flags) {
            nn::raise(c/each, get_semaphore(sem_rows));
            continue;
        }
        const uint32_t to = there+c%each*size;
        noc_async_write_one_packet_set_state(nn::at(c/each, to), 64);
        for (uint32_t right = 0; right < 2; ++right) write(from+half(tall, h, right, 64), to+half(line_rows, r, right, 64));
    }
    if (flags) return;
    noc_async_writes_flushed();
    cb_pop_front(cb_total, 1);
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const uint32_t me = nn::me();
    const Rows rows;
    if (!rows.n) return;
    const Plan plan(rows, me);
    nn::mark(1);
#if NN_VALUES && NN_GATE
    const uint32_t line = get_common_arg_val<uint32_t>(4), size = get_tile_size(cb_gates);
    for (uint32_t c = me*each; c < least((me+1)*each, columns); ++c) {
        const uint32_t from = NN_AT_Q+c/tiles*wide*tiles+tiles+c%tiles;
        noc_async_read(nn::at(from/NN_EACH, line+from%NN_EACH*size), get_write_ptr(cb_gates)+c%each*size, size);
    }
#endif
    if (!values) cb_push_back(cb_queries, blocks*kv*tiles);
#if NN_TOLD
    const uint32_t start = nn::clock();
#endif

    const uint32_t first = plan.begin(me), last = plan.begin(me+1);
    for (uint32_t i = first; i < last; ++i) {
        cb_reserve_back(cb, chunks*tiles);
        read(rows, plan, plan.piece(i));
        cb_push_back(cb, chunks*tiles);
#if NN_TOLD
        if (i+1 == last) nn::ring::resume(me, NN_TOLD, NN_COMMONS-3*NN_TOLD);
#endif
        nn::mark(2);
        if (!values && i > first) send(plan, plan.piece(i-1));
    }
#if NN_TOLD
    if (first == last) {                                    // about as long as the others need: nobody asks them
        uint32_t quads = 0;
        for (uint32_t l = 0; l < plan.lists; ++l) quads += plan.list[l].quads;
        while (nn::clock()-start < 1500+quads*kv*(2*4/every*record)/355) {}
        nn::ring::resume(me, NN_TOLD, NN_COMMONS-3*NN_TOLD);
    }
#endif
    if (!values && last > first) {
        send(plan, plan.piece(last-1));
        nn::mark(3);
        noc_async_write_barrier();                          // A flag can overtake what was sent before it.
        for (uint32_t i = first; i < last; ++i) say_so(plan, plan.piece(i));
        nn::mark(4);
    }

    if (values) {
#if NN_GATE
        noc_async_read_barrier();
        cb_push_back(cb_gates, each);
#endif
        const uint32_t all = rows.n*kv*tiles;
        uint32_t wanted = 0;
        for (uint32_t i = me; i < all; i += cores) wanted += plan.parts_of(i);
        nn::until(nn::words(get_semaphore(sem_parts)), wanted);
        cb_push_back(cb_parts, pairs*room);
        if (me < all) nn::mark(5);
        for (uint32_t i = me; i < all; i += cores) send_total<false>(i);
        noc_async_write_barrier();
        for (uint32_t i = me; i < all; i += cores) send_total<true>(i);
        if (me < all) nn::mark(6);
    } else if (me*each < columns) {
        const uint32_t n = least(each, columns-me*each);
        nn::until(nn::words(get_semaphore(sem_rows)), rows.n*n);
        cb_push_back(cb_rows, each);
        nn::mark(7);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
