// The producers of chunk_heads_slab.py: they bring the records that the queries have chosen, and lay them out as tiles for the consumers (v41_chunk_heads_slab_io.cpp).
//
// A job is a group of 32 records of one query, 16 tiles for one consumer. The queries of a producer choose many of the same records. So he keeps the last
// HEADS_KEEP ones that he has brought in CB21, and copies those that come again. All rounds have the same jobs.
//
// Nobody has written down what a query takes that sees 512 records or fewer: it takes them all. In a block of the slab (chunk_records.ways) that is only the row 1,024 of
// a text, in a layer with a record for every other row.
//
// Up to HEADS_ROOM jobs are on their way at a time, so that nobody waits for the memory before he asks it for more. They end in their order, and so what one job has
// kept is there when a later one copies it. Nobody waits for the end of a round either: the mailbox counts.
//   box+16*(1+t), in a consumer    his groups t that are ready, of all rounds
//   box+16*(1+s), in a producer    how often the consumers have fetched from slot s of CB16
//   ASKED, BROUGHT                 jobs of which the second data mover knows his part of the records, and those of which he has them
#include "v41_chunk_heads_slab.hpp"

namespace {
constexpr uint32_t ASKED = 17*16, BROUGHT = 18*16, ROOM = HEADS_ROOM, KEEP = HEADS_KEEP, RECORD = 1024, NUMBERS = 15;    // the last one is a transaction ID
constexpr uint32_t ID = 4096, LIST = 8192;              // in CB11, behind the numbers of one round and of two: what the second data mover has to bring for a job
static_assert(ROOM < NUMBERS && KEEP >= 32 && (KEEP & (KEEP-1)) == 0);

inline volatile tt_l1_ptr uint32_t& word(uint32_t address) { return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); }
inline void fence() { asm volatile("fence" ::: "memory"); }
// The records that this data mover has asked for. The NoC counts a request only when it has left the buffer of commands.
inline bool arrived(uint32_t job) { return noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+job%ROOM); }

struct Producer {
    uint32_t core = graph_first(), box = graph_arg(6), room = get_write_ptr(11), rows = get_write_ptr(7);
    // The first core of the producers, beside the third row of the consumers, has nothing to do.
    uint32_t column = (core+COLUMNS-1)%COLUMNS, group = core > COLUMNS ? HALF : 0, queries = queries_in(column), jobs = core ? HALF*queries : 0, all = HEADS_ROUNDS*jobs;
    uint32_t start = 0;                                 // the row of the first query of this plane
    uint64_t banks[8];

    Producer() {
        const auto records = graph_mem(rnd_arg_rec(0), RECORD);         // the slab. That of all rounds
        for (uint32_t b = 0; b < 8; ++b) banks[b] = records.get_noc_addr(b);
    }
    bool takes_all(uint32_t round, uint32_t w) const { return (start+64*round+query_at(w)+1)/graph_arg(8) <= 512; }
    uint32_t query_at(uint32_t w) const { return 3*column+w%queries; }  // of job w of a round
    uint32_t group_at(uint32_t w) const { return group+w/queries; }
    uint32_t row(uint32_t job, uint32_t k) const { return rows+(job%ROOM*32+k)*RECORD; }
    uint32_t list(uint32_t job) const { return room+LIST+job%ROOM*128; }
    void bring(uint32_t record, uint32_t to) const { noc_async_read_one_packet(banks[record%8]+record/8*RECORD, to, RECORD); }
};

#if !GRAPH_SIDE
struct Job { uint32_t first; uint8_t fresh, hits, place[32]; uint16_t hit[32]; };

// The numbers of the records of all jobs of a round.
void ask_numbers(const Producer& me, uint32_t round) {
    const auto chosen = graph_mem(rnd_arg_sel(round), 2048);
    noc_async_read_set_trid(NUMBERS);
    for (uint32_t w = 0; w < me.jobs; ++w)
        noc_async_read_one_packet(chosen.get_noc_addr(me.query_at(w), 128*me.group_at(w)), me.room+round%2*ID+128*w, 128);
}

void bring_records(const Producer& me) {
    Job way[ROOM];
    uint32_t seen[512];                                 // at the last bits of the number of a record: how many had been kept before it, and its number
    for (uint32_t k = 0; k < 512; ++k) seen[k] = 0xffff0000;
    uint32_t kept = 0;
    uint32_t copied = me.all;                           // the first job whose copies into CB21 may be on their way still
    const uint32_t keep = get_write_ptr(21);
    noc_async_write_one_packet_set_state(get_noc_addr(0), RECORD);
    ask_numbers(me, 0);
    for (uint32_t asked = 0, done = 0; done < me.all;) {
        if (asked < me.all && asked-done < ROOM && cb_pages_reservable_at_back(7, 16*(asked-done+1))) {
            const uint32_t round = asked/me.jobs, w = asked%me.jobs;
            if (!w) {
                noc_async_read_barrier_with_trid(NUMBERS);
                if (round+1 < HEADS_ROUNDS) ask_numbers(me, round+1);
            }
            if (asked >= copied+ROOM) {                 // they come from the rows that this job gets
                noc_async_write_barrier();
                copied = me.all;
            }
            Job& job = way[asked%ROOM];
            auto* numbers = reinterpret_cast<uint32_t*>(me.room+round%2*ID+128*w);
            if (me.takes_all(round, w)) for (uint32_t k = 0; k < 32; ++k) numbers[k] = 32*me.group_at(w)+k;
            uint16_t number[32];
            uint32_t fresh = 0, hits = 0;
            for (uint32_t k = 0; k < 32; ++k) {
                const uint32_t record = numbers[k], known = seen[record%512];
                if ((known & 0xffff) == record && kept-(known >> 16) <= KEEP) {
                    job.hit[hits++] = (known >> 16)%KEEP << 5 | k;
                } else {
                    number[fresh] = record;
                    job.place[fresh++] = k;
                }
            }
            job.first = kept; job.fresh = fresh; job.hits = hits;
            for (uint32_t k = 0; k < fresh; ++k) seen[number[k]%512] = kept++ << 16 | number[k];
            const uint32_t half = fresh/2, list = me.list(asked);
            word(list) = half;
            for (uint32_t k = 0; k < half; ++k) word(list+4*(k+1)) = number[k] | uint32_t(job.place[k]) << 16;
            fence();
            word(me.box+ASKED) = asked+1;
            fence();
            noc_async_read_set_trid(1+asked%ROOM);
            for (uint32_t k = half; k < fresh; ++k) me.bring(number[k], me.row(asked, job.place[k]));
            ++asked;
        }
        if (done == asked || !arrived(done)) continue;
        invalidate_l1_cache();
        if (word(me.box+BROUGHT) <= done) continue;
        const Job& job = way[done%ROOM];
        if (job.hits) {
            if (copied != me.all) noc_async_write_barrier();
            copied = me.all;
            for (uint32_t k = 0; k < job.hits; ++k)
                noc_async_write_one_packet_with_state(keep+(job.hit[k] >> 5)*RECORD, me.row(done, job.hit[k] & 31));
            noc_async_write_barrier();
        }
        cb_push_back(7, 16);
        for (uint32_t k = 0; k < job.fresh; ++k) noc_async_write_one_packet_with_state(me.row(done, job.place[k]), keep+(job.first+k)%KEEP*RECORD);
        if (job.fresh && copied == me.all) copied = done;
        ++done;
    }
    noc_async_write_barrier();
    noc_async_read_set_trid(0);
    word(me.box+BROUGHT) = 0;                           // for the next program
    fence();
}
#else
void hand_out(const Producer& me) {
    for (uint32_t asked = 0, there = 0, told = 0, freed = 0; freed < me.all;) {
        invalidate_l1_cache();
        if (there < asked && arrived(there)) {
            word(me.box+BROUGHT) = ++there;
            fence();
        }
        if (told < me.all && cb_pages_available_at_front(16, 16*(told-freed+1))) {
            const uint32_t w = told%me.jobs;
            noc_semaphore_inc(at(consumer_of(me.query_at(w)), me.box+16*(1+me.group_at(w))), 1);
            ++told;
        }
        if (freed < told && word(me.box+16*(1+freed%slots)) > freed/slots) {
            cb_pop_front(16, 16);
            ++freed;
        }
        if (asked < me.all && word(me.box+ASKED) > asked) {
            const uint32_t list = me.list(asked), half = word(list);
            noc_async_read_set_trid(1+asked%ROOM);
            for (uint32_t k = 0; k < half; ++k) {
                const uint32_t one = word(list+4*(k+1));
                me.bring(one & 0xffff, me.row(asked, one >> 16));
            }
            if (++asked == me.all) word(me.box+ASKED) = 0;
        }
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
    for (uint32_t s = 0; s < slots; ++s) word(me.box+16*(1+s)) = 0;
    fence();
}
#endif
}

void kernel_main() {
    Producer me;
    const uint32_t scratch = get_write_ptr(10)+GRAPH_SIDE*256;
    noc_async_read_one_packet(graph_mem(RECORDS_META, 64).get_noc_addr(0), scratch, 64);
    noc_async_read_one_packet(graph_mem(rnd_arg_ctrl(0), 1024).get_noc_addr(0), scratch+64, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    me.start = word(scratch+64);
    const bool go = me.jobs && word(scratch);
#if !GRAPH_SIDE
    cb_reserve_back(9, 1);
    word(get_write_ptr(9)) = go ? me.all : 0;
    fence();
    cb_push_back(9, 1);
    if (go) bring_records(me);
#else
    if (go) hand_out(me);
#endif
}
