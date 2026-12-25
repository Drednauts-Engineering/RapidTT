#include "nn_attn_io.hpp"
#include "nn_tell.hpp"
#include "mcast.hpp"  // apart: the casters of a run that is alone, each to rows of cores of its own, or the lead of every run to its slab

// Attention of a step, on NoC 0: everything that goes from core to core, and the new rows of the cache. A core with columns of the projections
// sends them to the leads, the homes and the ends. The rest is what a core does in its slab.
using namespace attn;

namespace {
inline nn::word* flag(uint32_t semaphore) { return nn::words(get_semaphore(semaphore)); }

// Not all cores begin with the same run: a lead cannot take in more than one of them can send.
void send(const Table& table, uint32_t first, uint32_t count) {
    const uint32_t runs = table.runs(), wide = across/runs, line = argument(6);
    const uint32_t q = get_write_ptr(cb_q), k = get_write_ptr(cb_k), v = get_write_ptr(cb_v), gate = get_write_ptr(cb_gate);
    // The columns that this core has, of queries, of gates, and of keys or values
    struct Column {
        uint32_t from, to, head, column;                    // here, in the buffer of a home for its first stacked row of tiles, or in that of the lead
    } queries[NN_EACH_IN], gates[NN_EACH_IN], natural[NN_EACH_IN];
    uint32_t n_q = 0, n_gate = 0, n_natural = 0;
    for (uint32_t t = 0; t < count; ++t) {
        const uint32_t column = first+t, from = line+t*line_bytes;
        const uint32_t to_q = column-NN_AT_Q, to_gate = column-NN_AT_GATE, to_k = column-NN_AT_K, to_v = column-NN_AT_V;
        if (to_q < 4*heads) queries[n_q++] = {from, q+to_q%4*tile_bytes, to_q/4, 0};
        else if (gated && to_gate < 4*heads) gates[n_gate++] = {from, gate, to_gate/4, to_gate%4};
        else if (to_k < 4*kv) natural[n_natural++] = {from, k+to_k*tile_bytes, 0, 0};
        else if (to_v < 4*kv) natural[n_natural++] = {from, v+to_v*tile_bytes, 0, 0};
    }
    // Whom to tell, when everything is there: four words for each, the place of its flag and how many tile columns it has got
    const auto news = nn::words(get_write_ptr(cb_line));
    uint32_t told = 0;
    auto note = [&](uint64_t at, uint32_t semaphore, uint32_t columns) {
        const uint64_t flag = (at & ~uint64_t(0xffffffff)) | get_semaphore(semaphore);
        news[4*told] = flag, news[4*told+1] = flag >> 32, news[4*told+2] = columns;
        ++told;
    };
    uint32_t i = nn::me()%runs;
    Run run = table.run(i);
    for (uint32_t n = 0; n < runs; ++n, i = i+1 < runs ? i+1 : 0, run = table.next(run)) {
        const Homes homes(run.rows, wide*down);
        if (n_natural) {
            const uint64_t lead = seat_at(i, wide, 0, 0);
            for (uint32_t t = 0; t < n_natural; ++t) send_rows<height, 32>(natural[t].from, run.first, lead+natural[t].to, 0, run.rows);
            note(lead, sem_come, n_natural);
        }
        // To the home of the queries, and to the end that has these gates: number `piece` among what is dealt out, its tile there
        auto stacked = [&](const Column* columns, uint32_t count, uint32_t semaphore, const Deal& deal, uint32_t tiles, auto&& piece) {
            uint64_t to = 0;
            uint32_t of = ~0u, sent = 0;                    // the piece whose core that is
            for (uint32_t t = 0; t < count; ++t, ++sent) {
                const uint32_t h = columns[t].head%share, p = piece(columns[t].head/share*homes.tall+homes.stack.tile(h), columns[t].column);
                if (p != of) {
                    if (sent) note(to, semaphore, sent);
                    to = seat_at(i, wide, deal.core(p), tiles*tile_bytes*deal.place(p)), of = p, sent = 0;
                }
                send_rows<height, 32>(columns[t].from, run.first, to+columns[t].to+columns[t].column%tiles*tile_bytes, homes.stack.place(h), run.rows);
            }
            if (sent) note(to, semaphore, sent);
        };
        stacked(queries, n_q, sem_q, homes, 4, [](uint32_t n, uint32_t) { return n; });
        if (n_gate) {
            const Ends ends(homes, wide*down);
            stacked(gates, n_gate, sem_gate, ends, ends.columns, [&](uint32_t n, uint32_t column) { return ends.result(n, column); });
        }
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < told; ++i) noc_semaphore_inc(uint64_t(news[4*i+1]) << 32 | news[4*i], news[4*i+2]);
}

// Where things go. Each of these is found while there is nothing else to do, for a processor takes .1 us for the address of a core.
//
// The rows of cores to which a caster sends the queries of its groups
struct Casts {
    uint64_t to[down];                                      // without an address in L1. `pieces` for each group
    uint32_t pieces, cores;                                 // of a group, of a piece
    void find(const Plan& p, uint32_t slab, uint32_t first, uint32_t groups) {
        // Strips of one member stand below each other without a gap.
        pieces = p.strip > 1 ? p.rows() : 1, cores = (p.strip > 1 ? 1 : p.rows())*p.wide;
        for (uint32_t g = 0, i = 0; g < groups; ++g)
            for (uint32_t k = 0; k < pieces; ++k, ++i) {
                const uint32_t at = p.core(first+g, k*p.wide);
                to[i] = nn::over(core_of(slab, p.wide, at), core_of(slab, p.wide, at+cores-1), 0);
            }
    }
};
// What a member has found goes to a member before it, or every piece of a stacked row of tiles to its end.
struct Gives {
    uint64_t to[4*numbers_most];
    void find(const Homes& homes, const Ends& ends, const Plan& p, const Part& me, uint32_t slab) {
        const uint32_t numbers = p.numbers();
        if (me.member >= p.first) {
            const uint32_t row = me.member/p.first-1, places = get_write_ptr(cb_more)+row%me.fan*numbers*part_tiles*tile_bytes;
            to[0] = seat_at(slab, p.wide, p.core(me.group, row/me.fan*p.first+me.member%p.first), places);
            return;
        }
        const uint32_t parts = get_write_ptr(cb_parts), size = (ends.columns+1)*tile_bytes;
        for (uint32_t i = 0, k = 0; i < numbers; ++i)
            for (uint32_t c = 0; c < 4; c += ends.columns) {
                const uint32_t r = ends.result((me.head+i/p.each)*p.tall+me.row+i%p.each, c);
                to[k++] = seat_at(slab, p.wide, ends.core(r), parts+(ends.place(r)*p.first+me.member)*size);
            }
    }
};

// What a core does for others while the old rows come and are scored. Each of these things waits for a flag or for the processors that compute, and
// none keeps another one waiting.
void serve(const Run& run, const Homes& homes, const Ends& ends, const Plan& p, const Part& me, uint32_t slab, uint32_t core, uint32_t window, Gives& gives) {
    const uint32_t wide = p.wide, numbers = p.numbers(), query = get_write_ptr(cb_query), query_bytes = 4*tile_bytes;
    const bool straight = p.straight();

    // The lead gives the new rows to the last member of every group.
    bool natural = !core, given = !core;
    // A home has some stacked rows of tiles. Their queries come, are normed and turned, and go to the caster.
    const uint32_t mine = homes.of(core);
    uint32_t columns = 0, turned = 0;                       // tile columns that come here, stacked rows of tiles that are on their way
    for (uint32_t i = 0; i < mine; ++i) columns += 4*homes.stack.heads(homes.piece(core, i)%homes.tall);
    bool q = mine;
    // A caster has one group, or all. It is the lead or a home.
    const uint32_t groups = p.alone ? core && core <= p.groups() : core ? 0 : p.groups();
    bool casting = groups && !straight, unknown = groups;
    Casts casts;
    // The queries of a group go to all rows of cores that have members of it.
    auto cast = [&](uint32_t g, uint32_t from) {
        const uint32_t flag = get_semaphore(sem_query);
        for (uint32_t i = 0; i < casts.pieces; ++i) mcast::write(from, casts.to[g*casts.pieces+i] | query, numbers*query_bytes, casts.cores);
        noc_async_write_barrier();
        *nn::words(flag) = 1;
        nn::settle(nn::words(flag));
        for (uint32_t i = 0; i < casts.pieces; ++i) mcast::flag(flag, casts.to[g*casts.pieces+i] | flag, casts.cores);
    };
    // An end has the gates of its results.
    const uint32_t results = ends.of(core);
    uint32_t gates = 0;
    for (uint32_t i = 0; i < results; ++i) gates += ends.columns*homes.stack.heads(ends.stacked(ends.piece(core, i))%homes.tall);
    bool gate = gated && results;
    // A member
    bool asked = me.works, newest = me.works && me.newest;
    Old old(run, p, me, slab, core, window);
    const bool reads = me.works && core == me.lower;

    while (natural || given || q || turned < mine || casting || gate || asked || newest || (reads && old.busy())) {
        invalidate_l1_cache();
        if (natural && *flag(sem_come) == 8*kv) {
            cb_push_back(cb_k, 4*kv);
            cb_push_back(cb_v, 4*kv);
            natural = false;
            nn::mark(2);
        }
        if (q && *flag(sem_q) == columns) {
            cb_push_back(cb_q, 4*home_most);
            q = false;
        }
        if (unknown && !natural && !q) {
            casts.find(p, slab, p.alone ? core-1 : 0, groups);
            unknown = false;
        }
        if (given && !natural && cb_pages_available_at_front(cb_new, 8*kv)) {
            const uint32_t from = get_read_ptr(cb_new), bytes = 8*p.every*past::bytes;
            auto each = [&](auto f) {
                for (uint32_t g = 0; g < p.groups(); ++g) f(seat_at(slab, wide, p.core(g, p.members-1), 0), from+g/p.strip*bytes);
            };
            each([&](uint64_t to, uint32_t at) { noc_async_write(at, to+from, bytes); });
            noc_async_write_barrier();
            each([&](uint64_t to, uint32_t) { noc_semaphore_inc(to+get_semaphore(sem_new), 1); });
            given = false;
            nn::mark(3);
        }
        if (turned < mine && cb_pages_available_at_front(cb_turned, 4)) {
            const uint32_t from = get_read_ptr(cb_turned);
            if (straight) cast(0, from);
            else {
                const uint32_t n = homes.piece(core, turned), group = p.group(n/homes.tall, n%homes.tall);
                const uint32_t to = query+((p.alone ? 0 : group*numbers)+p.number(n/homes.tall, n%homes.tall))*query_bytes;
                const uint64_t caster = seat_at(slab, wide, p.caster(group), 0);
                noc_async_write(from, caster+to, query_bytes);
                noc_async_write_barrier();
                noc_semaphore_inc(caster+get_semaphore(sem_turned), 1);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_turned, 4);
            if (++turned == mine) nn::mark(5);
        }
        if (casting && !unknown && *flag(sem_turned) == groups*numbers) {       // the queries can be here before the keys and values
            nn::mark(4);
            for (uint32_t g = 0; g < groups; ++g) cast(g, query+g*numbers*query_bytes);
            casting = false;
        }
        if (gate && *flag(sem_gate) == gates) {
            cb_push_back(cb_gate, gates_most);
            gate = false;
        }
        if (newest && *flag(sem_new)) {
            cb_push_back(cb_new, 8*kv);
            newest = false;
        }
        if (asked && *flag(sem_query)) {
            cb_push_back(cb_query, 4*numbers);
            asked = false;
            nn::mark(6);
            gives.find(homes, ends, p, me, slab);           // before the first part is there
        }
        if (reads) old.poll([](auto...) {});
    }
}

// The way of what a member has found
void pass(const Homes& homes, const Ends& ends, const Plan& p, const Part& me, const Gives& gives) {
    const uint32_t numbers = p.numbers(), part_bytes = part_tiles*tile_bytes;
    if (me.more) {
        nn::until(flag(sem_more), me.more);
        noc_async_read_barrier();                           // the zeros
        cb_push_back(cb_more, numbers_most*part_tiles+1);
    }
    auto raise = [](uint64_t at, uint32_t semaphore) { noc_semaphore_inc((at & ~uint64_t(0xffffffff)) | get_semaphore(semaphore), 1); };
    if (me.member >= p.first) {
        for (uint32_t i = 0; i < numbers; ++i) {
            cb_wait_front(cb_part, part_tiles);
            noc_async_write(get_read_ptr(cb_part), gives.to[0]+i*part_bytes, part_bytes);
            noc_async_writes_flushed();
            cb_pop_front(cb_part, part_tiles);
        }
        noc_async_write_barrier();
        raise(gives.to[0], sem_more);
        return;
    }
    const uint32_t some = ends.columns, pieces = 4 >> ends.log;
    for (uint32_t i = 0; i < numbers; ++i) {
        cb_wait_front(cb_part, part_tiles);
        const uint32_t from = get_read_ptr(cb_part);
        const bool half = homes.stack.groups(me.row+i%p.each) <= 4;     // nothing stands in the lower faces
        auto give = [&](uint32_t tile, uint64_t to, uint32_t n) {
            if (!half) noc_async_write(from+tile*tile_bytes, to, n*tile_bytes);
            else for (uint32_t t = 0; t < n; ++t) noc_async_write_one_packet(from+(tile+t)*tile_bytes, to+t*tile_bytes, tile_bytes/2);
        };
        for (uint32_t k = 0; k < pieces; ++k) {
            const uint64_t to = gives.to[i*pieces+k];
            give(k*some, to, some);
            give(4, to+some*tile_bytes, 1);                 // the weights
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_part, part_tiles);
    }
    noc_async_write_barrier();
    for (uint32_t k = 0; k < numbers*pieces; ++k) raise(gives.to[k], sem_parts);
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const Table table(argument(0), most);
    const uint32_t window = argument(1), first = nn::me()*NN_EACH_IN;
    invalidate_l1_cache();
    const uint32_t runs = table.runs();
    const Seat seat(nn::me(), runs);
    if (first < NN_COLUMNS) send(table, first, NN_COLUMNS-first < NN_EACH_IN ? NN_COLUMNS-first : NN_EACH_IN);
    nn::mark(1);
    if (seat.run < runs) {
        // Zeros that are added to an odd number of parts
        for (uint32_t at = 0; at < tile_bytes; at += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(cb_parts)+parts_most*tile_bytes+at, MEM_ZEROS_SIZE);
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), get_write_ptr(cb_more)+numbers_most*part_tiles*tile_bytes+at, MEM_ZEROS_SIZE);
        }
        const Run run = table.run(seat.run);
        const uint32_t wide = across/runs;
        const Homes homes(run.rows, wide*down);
        const Ends ends(homes, wide*down);
        const Plan plan(run, runs, window, ends);
        const Part me(plan, seat.core);
        Gives gives;
        serve(run, homes, ends, plan, me, seat.run, seat.core, window, gives);
        if (!seat.core && !block) {
            invalidate_l1_cache();
            past::put(run, 0, Cache(argument(2), argument(3), window, kv), argument(4), argument(5), 0, kv, get_read_ptr(cb_new), get_write_ptr(cb_line), 32);
        }
        if (me.works) {
            pass(homes, ends, plan, me, gives);
            nn::mark(7);
        }
        if (const uint32_t results = ends.of(seat.core)) {
            nn::until(flag(sem_parts), results*plan.first);
            noc_async_read_barrier();                       // the zeros
            cb_push_back(cb_parts, parts_most+1);
            nn::mark(8);
            deliver(run, homes, ends, seat.core);
        }
    }
    noc_async_read_barrier();                               // zeros that nobody has needed must not land in what the next program has there
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(9);
}
