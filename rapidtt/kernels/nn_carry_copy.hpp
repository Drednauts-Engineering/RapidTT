#pragma once
// How a core that carries copies from the RAM of the host to GDDR. Its kernel has other things to do as well, so nothing here waits: step() takes
// each load one step further, if it can, and comes back.
//
// There is a list of jobs that grows. They have numbers, one after the other. Each has some pieces: the RAM gives all that it has if it is asked
// for 13.8 KB or more at a time (docs/measure.md). The pieces of all jobs stand in one line, and each of the USED cores has every USED-th of them. A
// load is `together` of the pieces of this core, or fewer at the end of the list, that have one number in the NoC, a transaction id. With this
// number they are read from the RAM, and sent to GDDR when all of them are here. When GDDR has answered the load is over: whoever is told so now finds
// them there (docs/engine.md, 5). The loads end in the order in which they began.
//
// With `fenced` GDDR answers only for the last one of the pieces that a load has for a bank: they go the same way in the same channel, so by then the others are there. Many
// answers for writes that meet long reads of others on this NoC have made the memory stand still for good, and with it the card (docs/engine.md, 5).
//
// The kernel has the list, a class with
//   least, burst                       pieces that a job has at least, and the most bytes that one can have: a multiple of 64
//   uint32_t pieces(job)               how many this one has, as long as it is not done
//   void read(job, piece, to)          asks for a piece with weight_read<carry::Channel>()
//   void write(job, piece, from, id)   sends it with carry::send(from, to, bytes, id)
// or, if it is fenced:
//   uint32_t bank(job, piece)          where it goes, or a number from Jobs::banks on: nobody wants it any more
//   void write<answer>(job, piece, from, id)       sends it with carry::send<answer>(from, to, bytes, id)
// All on NoC 0: weight_read() works on no other one, and many writes to GDDR on NoC 1 have got stuck.
//
// window: so many pieces are on their way to this core at most, if that is less than all of its loads. The link needs a few to be full, and what others want from the RAM waits behind them
// (nn_experts_rows.hpp).
#include "nn_io.hpp"

namespace carry {
// The NoC has four channels for reads and writes, each with queues of its own. TT-Metal asks for everything on channel 1. When many cores read
// GDDR their requests wait at its doors, and whatever comes behind them on the same channel waits as well: copies on channel 1 fell from 49 to
// 11 GB/s beside a program that reads 485 GB/s, and more loads or cores did not help. On another one they keep 48 (tests/test_v41_expert_fetch.py:
// Speed). The links between the cards use 2.
constexpr uint32_t CHANNEL = 3;

struct Channel {                                        // for weight_read()
    static void begin() {
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                              NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(CHANNEL));
    }
    static void end() { noc_read_init_state<read_cmd_buf>(noc_index); }
};

// answer: whether the other end says that it has it
template <bool answer = true>
inline void send(uint32_t from, uint64_t to, uint32_t bytes, uint32_t id) {
    noc_async_write_one_packet_with_trid</*update_counter=*/true, /*posted=*/!answer>(from, to, bytes, id, write_cmd_buf, noc_index, CHANNEL);
}

template <class Jobs, uint32_t USED, uint32_t together, uint32_t loads, bool fenced = false, uint32_t window = together*loads>
class Copies {
    static_assert(Jobs::least >= USED, "every core has a piece of every job");
    static_assert(loads < 16, "a load has a number from 1 to 15. All others have 0");
    struct Load { uint32_t job, piece, count, end; } load[loads];       // end: the jobs before this one are done with it
    const Jobs& jobs;
    const uint32_t buffer;
    uint32_t begun = 0, sent = 0, ended = 0;            // loads: asked for, on the way to GDDR, there
    uint32_t job, piece;                                // what this core reads next
    bool open = false;                                  // some pieces of the next load are on their way, and it gets more

    static uint32_t id(uint32_t n) { return 1+n%loads; }
    uint32_t room(uint32_t n) const { return buffer+n%loads*together*Jobs::burst; }
    // Nothing of a load is on its way, neither to this core nor from it.
    static bool quiet(uint32_t n) { return ncrisc_noc_read_with_transaction_id_flushed(noc_index, id(n)); }

    void next(uint32_t& job, uint32_t& piece) const {
        const uint32_t all = jobs.pieces(job);
        if ((piece += USED) >= all) piece -= all, ++job;
    }

    // Pieces that have not arrived. One is a packet
    uint32_t coming() const {
        uint32_t n = 0;
        for (uint32_t k = sent; k != begun+open; ++k) n += NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(id(k)));
        return n;
    }

    void read(uint32_t there) {
        Load& l = load[begun%loads];
        if (!open) l.job = job, l.piece = piece, l.count = 0, open = true;
        noc_async_read_set_trid(id(begun));
        while (job != there && l.count < together && (window == together*loads || coming() < window)) {
            jobs.read(job, piece, room(begun)+l.count++*Jobs::burst);
            next(job, piece);
            rests = false;
        }
        noc_async_read_set_trid(0);
        if (job == there || l.count == together) close();
    }
    void close() { load[begun++%loads].end = job, open = false; }

    void write() {
        const Load& l = load[sent%loads];
        if constexpr (fenced) {
            uint8_t last[Jobs::banks] = {};             // of the pieces for a bank, counted from 1 on
            for (uint32_t k = 0, j = l.job, r = l.piece; k < l.count; ++k, next(j, r))
                if (const uint32_t bank = jobs.bank(j, r); bank < Jobs::banks) last[bank] = k+1;
            for (uint32_t k = 0, j = l.job, r = l.piece; k < l.count; ++k, next(j, r)) {
                const uint32_t bank = jobs.bank(j, r), from = room(sent)+k*Jobs::burst;
                if (bank >= Jobs::banks) continue;
                if (last[bank] == k+1) jobs.template write<true>(j, r, from, id(sent));
                else jobs.template write<false>(j, r, from, id(sent));
            }
        } else {
            for (uint32_t k = 0, j = l.job, r = l.piece; k < l.count; ++k, next(j, r)) jobs.write(j, r, room(sent)+k*Jobs::burst, id(sent));
        }
        noc_async_write_set_trid(0);                    // and waits until the NoC has the last one, so quiet() knows of it
        ++sent;
    }

  public:
    uint32_t done;                                      // all jobs before this one have their pieces of this core in GDDR
    bool rests = true;                                  // the last step() had nothing to do but to wait

    // buffer: loads*together*Jobs::burst bytes. first: the number of the first job
    Copies(const Jobs& jobs, uint32_t me, uint32_t buffer, uint32_t first = 0) : jobs(jobs), buffer(buffer), job(first), piece(me), done(first) {}

    // there: the number behind the last job of the list. True if `done` has grown.
    bool step(uint32_t there) {
        bool more = false;
        rests = true;
        if (ended != sent && quiet(ended)) {
            const uint32_t end = load[ended++%loads].end;
            more = end != done, done = end, rests = false;
        }
        if (sent != begun && quiet(sent)) write(), rests = false;
        if (begun-ended != loads && job != there) read(there);
        return more;
    }

    // Lets everything arrive that is on its way, and begins nothing.
    void finish() {
        if (open) close();
        while (begun != ended) step(job);
    }
};
}  // namespace carry
