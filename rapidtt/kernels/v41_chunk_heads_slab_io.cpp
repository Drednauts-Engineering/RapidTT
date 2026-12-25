// The data movers of the consumers in chunk_heads_slab.py: what v41_chunk_heads_slab_compute.cpp needs and leaves for HEADS_PARTS parts of 16 heads. The window and the tiles of records
// come once for all of them. The queries are those of Q_b, in pages of HEADS_RAW bytes, one for each query.
//
// A block has consecutive rows of one sequence, all of them with a selection (v41_chunk_records_compact.cpp). So nothing is checked here: the window of a round goes on
// behind that of the one before it, half of it is there already, and no record is hidden.
#include "v41_chunk_heads_slab.hpp"

namespace {
constexpr uint32_t ROOM = 16384;                        // for the results of a part: 8 of the 16 tiles of a head
constexpr uint32_t SENT = SEMAPHORE_OUT2+64;                 // who has sent them, 64 data movers in every turn: a count for the even turns and one for the odd ones
// Behind the arguments for the first part there are more for each of the others: its number, then its queries and its results in every round.
inline uint32_t more(uint32_t part) { return RECORDS_META+1+(1+2*HEADS_ROUNDS)*(part-1); }
inline uint32_t number(uint32_t part) { return graph_arg(part ? more(part) : 9); }
inline uint32_t queries(uint32_t part, uint32_t round) { return part ? more(part)+1+2*round : rnd_arg_q(round); }
inline uint32_t results(uint32_t part, uint32_t round) { return part ? more(part)+2+2*round : rnd_arg_out(round); }
inline volatile tt_l1_ptr uint32_t& word(uint32_t address) { return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); }
inline void fence() { asm volatile("fence" ::: "memory"); }

struct Consumer {
    uint32_t i = graph_first(), query = query_of(i), box = graph_arg(6), room = get_write_ptr(11), flags = get_write_ptr(10), records = get_write_ptr(18), rest = get_write_ptr(19);
    uint32_t gate = 0;
    uint64_t others[32];

    // The 16 heads of a query, 512 numbers each, are the first ones of its page.
    void ask_queries(uint32_t round, uint32_t part) {
        const uint64_t from = graph_mem(queries(part, round), HEADS_RAW).get_noc_addr(query);
        cb_reserve_back(6, 256);
        const uint32_t to = get_write_ptr(6);
        for (uint32_t at = 0; at < 32768; at += 16384) noc_async_read_one_packet(from+at, to+at, 16384);
        noc_async_read_barrier();
        cb_push_back(6, 256);
    }

    // What turns them, as turn() wants it: 32 phases twice, for the last tile but one, the others twice, for the last one, and the ratio 64 times.
    void ask_turn(uint32_t round) {
        const uint64_t from = graph_mem(rnd_arg_coeff(round), 512).get_noc_addr(query);
        cb_reserve_back(27, 1);
        const uint32_t to = get_write_ptr(27);
        for (uint32_t k = 0; k < 4; ++k) noc_async_read_one_packet(from+k/2*128, to+k*128, 128);
        noc_async_read_one_packet(from+256, to+512, 256);
        noc_async_read_barrier();
        cb_push_back(27, 1);
    }

    // A tile of 16 heads for each part, with the same number in every column.
    void ask_sinks() {
        const auto from = graph_mem(4, 256);
        for (uint32_t part = 0; part < HEADS_PARTS; ++part) noc_async_read_one_packet(from.get_noc_addr(0, number(part)*64), room+part*64, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_reserve_back(4, HEADS_PARTS);
        auto* to = reinterpret_cast<uint32_t*>(get_write_ptr(4));
        const auto* sinks = reinterpret_cast<const uint32_t*>(room);
        for (uint32_t head = 0; head < 16*HEADS_PARTS; ++head)
            for (uint32_t k = 0; k < 16; ++k) to[head/16*512+head%16*16+k] = to[head/16*512+256+head%16*16+k] = sinks[head];
        fence();
        cb_push_back(4, HEADS_PARTS);
    }

    // The same phases for every head: a line of 16 numbers for the left and for the right half of two tiles.
    void ask_phases(uint32_t round) {
        const auto from = graph_mem(rnd_arg_coeff(round), 512);
        cb_reserve_back(5, 2);
        const uint32_t to = get_write_ptr(5);
        for (uint32_t face = 0; face < 4; ++face) noc_async_read_one_packet(from.get_noc_addr(query, 64*face), to+1024*face, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t face = 0; face < 4; ++face) {
            auto* rows = reinterpret_cast<uint32_t*>(to+1024*face);
            uint32_t line[16];
            for (uint32_t w = 0; w < 16; ++w) line[w] = rows[w];
            for (uint32_t row = 1; row < 16; ++row)
                for (uint32_t w = 0; w < 16; ++w) rows[row*16+w] = line[w];
        }
        fence();
        cb_push_back(5, 2);
    }

    // The other data mover may begin with a window that goes there.
    void open_window(uint32_t to) {
        word(flags+64) = to;
        for (uint32_t at : {68, 72, 128, 320, 324, 328}) word(flags+at) = 0;
        fence();
        word(box+19*16) = ++gate;
        fence();
    }

    // The groups of a round, one after the other: two or four at a time take as long, for all that a column wants comes over one link.
    void fetch_records(uint32_t round) {
        constexpr uint32_t bytes = 16*2048;
        const uint32_t tiles = get_read_ptr(16), jobs = HALF*queries_in(query/3);
        for (uint32_t t = 0; t < 16; ++t) {
            gather_wait_ge(box+16*(t+1), round+1);
            const uint32_t producer = producer_of(query, t), slot = (round*jobs+job_of(query, t)) % slots;
            cb_reserve_back(18, 16);
            noc_async_read(at(producer, tiles+slot*bytes), get_write_ptr(18), bytes);
            noc_async_read_barrier();
            noc_semaphore_inc(at(producer, box+16*(1+slot)), 1);
            cb_push_back(18, 16);
        }
        noc_async_atomic_barrier();
    }

    // Tiles have 16 heads of a query, the results 32 queries of a head. So each consumer collects one half of a head, and writes it into the memory. This data
    // mover has every other tile. Whoever has collected has seen everybody else send in this turn, so all of them are through with the turn before. But they
    // may still have to send to others in this one. So one can be a turn ahead of what another waits for, and counts for the other room there.
    void send_results(uint32_t round, uint32_t part) {
        constexpr uint32_t cb = GRAPH_SIDE ? 17 : 20;
        const uint32_t turn = HEADS_PARTS*round+part, to = room+turn%2*ROOM, sent = room+SENT+turn%2*64, from = get_read_ptr(cb), row = query/16*1024+query%16*32;
        for (uint32_t side = 0; side < 2; ++side) {
            cb_wait_front(cb, 4*side+4);
            for (uint32_t n = 0; n < 16; ++n) {
                const uint32_t head = (n+i) % 16;
                noc_async_write_one_packet_set_state(others[16*side+head], 32);
                for (uint32_t tile = 0; tile < 4; ++tile) {
                    const uint32_t source = from+(4*side+tile)*1024+head*32, place = to+(2*tile+1-GRAPH_SIDE)*2048+row;
                    noc_async_write_one_packet_with_state(source, place);
                    noc_async_write_one_packet_with_state(source+512, place+512);
                }
            }
            noc_async_write_barrier();
            for (uint32_t n = 0; n < 16; ++n) noc_semaphore_inc(others[16*side+(n+i)%16]+sent, 1);
        }
        cb_pop_front(cb, 8);
        const uint32_t side = i/16, head = i%16;
        gather_wait_ge(sent, 64*(turn/2+1));
        const auto out = graph_mem(results(part, round), 2048);
        for (uint32_t n = 0; n < 4; ++n) {
            const uint32_t k = (i+4*GRAPH_SIDE+n) % 8;
            noc_async_write_one_packet(to+k*2048, out.get_noc_addr(16*head+8*side+k), 2048);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
};
}

void kernel_main() {
    Consumer me;
    const uint32_t scratch = me.flags+256*GRAPH_SIDE;
    noc_async_read_one_packet(graph_mem(RECORDS_META, 64).get_noc_addr(0), scratch, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t go = word(scratch);
#if !GRAPH_SIDE
    cb_reserve_back(8, 1);
    word(get_write_ptr(8)) = go;
    fence();
    cb_push_back(8, 1);
#endif
    if (!go) return;
    for (uint32_t c = 0; c < 32; ++c) me.others[c] = at(c, 0);
#if !GRAPH_SIDE
    cb_reserve_back(3, 64);
    const uint32_t window = get_write_ptr(3);
    me.open_window(window);
    me.ask_sinks();
    me.ask_turn(0);
    for (uint32_t part = 0; part < HEADS_PARTS; ++part) me.ask_queries(0, part);
    gather_window_ncrisc(false, 0, window, me.i, me.room, me.flags, me.records, me.rest);
#else
    noc_async_read_one_packet(graph_mem(rnd_arg_ctrl(0), 1024).get_noc_addr(0), scratch, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t start = word(scratch);
    [[maybe_unused]] const uint32_t slot = word(scratch+4);
    word(me.room+SENT) = word(me.room+SENT+64) = 0;     // before anybody can have a window, and results
    fence();
    auto gather = [&](uint32_t round) {
        gather_wait_ge(me.box+19*16, ++me.gate);
        gather_window_brisc(!round, round, round & 1, round, start+64*round,
#if HEADS_MULTI_SLOT
                               slot,
#endif
                               me.i, me.box, me.room, me.flags, me.records, me.rest);
    };
    gather(0);
#endif
    for (uint32_t round = 0; round < HEADS_ROUNDS; ++round) {
        const bool more_rounds = round+1 < HEADS_ROUNDS;
#if !GRAPH_SIDE
        me.ask_phases(round);
        if (more_rounds) {
            cb_reserve_back(3, 64);                     // the first group of this round is through with the window
            me.ask_turn(round+1);
            me.ask_queries(round+1, 0);
            cb_push_back(3, 32);
            me.open_window(window);
            gather_window_ncrisc(true, (round+1) & 1, window, me.i, me.room, me.flags, me.records, me.rest);
            for (uint32_t part = 1; part < HEADS_EARLY; ++part) me.ask_queries(round+1, part);
        }
#else
        me.fetch_records(round);
        if (more_rounds) gather(round+1);
#endif
        for (uint32_t part = 0; part < HEADS_PARTS; ++part) me.send_results(round, part);
#if !GRAPH_SIDE
        // CB6 has no room for these before the next round has begun, and it does not begin before the results have left.
        for (uint32_t part = HEADS_EARLY; more_rounds && part < HEADS_PARTS; ++part) me.ask_queries(round+1, part);
#endif
    }
#if GRAPH_SIDE
    for (uint32_t t = 0; t < 16; ++t) word(me.box+16*(t+1)) = 0;
    word(me.box+19*16) = 0;
    fence();
#endif
}
