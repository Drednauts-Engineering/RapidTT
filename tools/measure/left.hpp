#pragma once
// What a kernel that moves data leaves under way on the NoC when it ends. tools/measure/left.py puts this into a copy of TT-Metal: the frame around a kernel
// (brisck.cc, ncrisck.cc) calls begin() and end(), and the functions of noc_nonblocking_api.h that say whether all is done go through asked(). All
// barriers ask them.
//
// A kernel starts with the counters that the hardware has at that time (noc_local_state_init). What the one before it has left is counted later, and
// then the hardware has counted more than this kernel has sent. Its barriers wait until both are the same: for ever. Here they go on, and end() notes it.
#include <cstddef>
#include <cstdint>

namespace tt_left {
enum Kind : uint32_t { READS, SENT, ACKS, ATOMICS, POSTED, KINDS };     // data not there, writes not gone, writes not there, atomics not answered, posted writes not gone
constexpr uint32_t BY_ID = 1 << KINDS;                                  // asks for the transactions that have one number

struct Seat {                           // all runs of the kernels of one name on a processor of a core
    uint32_t name, runs;
    uint32_t kinds;                     // four bytes with a bit for each kind: left at the end, nobody had asked for them, late from the one before it, asks for them
    uint32_t nocs;                      // 1: 0, 2: 1
    uint32_t left[KINDS];               // runs that left some of this kind
    uint32_t late;                      // runs that got something from the one before
    uint32_t from;                      // the last of these: the program, and in the upper half 1 + the seat of the one before
    uint32_t before[4];                 // the seats that had this NoC just before it, as bits
    uint16_t programs[8];               // some that left something, by the lower 16 bits of their numbers, or 0
    uint32_t spare;
};
struct Table {
    uint32_t full;                      // kernels that found no seat
    uint32_t last[2];                   // 1 + the seat of the kernel that had this NoC last
    uint32_t spare[13];
    Seat seats[2][64];
};

#if defined(KERNEL_BUILD) && (defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)) && !defined(DISPATCH_KERNEL)
inline uint32_t asks, prior;            // the kinds that this kernel has asked for, as bits; Table::last when it started
inline uint32_t seen[KINDS];            // how many it had sent when it was told that all are done
// Reads that are told apart by numbers, and asked for by them: the number that new ones get now, how many had been sent when it was set, the numbers that
// nobody has asked for since they were set, and the reads without one that nobody has asked for.
inline uint32_t number, before, numbers, plain;

// The room of the profiler, which nobody uses in a build without it.
inline Table volatile tt_l1_ptr* table() { return reinterpret_cast<Table volatile tt_l1_ptr*>(MEM_MAILBOX_BASE+offsetof(mailboxes_t, profiler)); }
static_assert(sizeof(Table) <= sizeof(profiler_msg_t));

inline __attribute__((always_inline)) bool asked(Kind kind, uint32_t noc, uint32_t done, uint32_t sent) {
    asks |= 1 << kind;
    if (static_cast<int32_t>(done-sent) < 0) return false;
    if (noc != NOC_INDEX) return true;
    seen[kind] = sent;
    if (kind == READS) plain = numbers = 0, before = sent;
    return true;
}
inline __attribute__((always_inline)) bool by_id(uint32_t noc, uint32_t id, bool done) {
    asks |= BY_ID;
    if (done && noc == NOC_INDEX) numbers &= ~(1 << id);
    return done;
}
inline __attribute__((always_inline)) void gives(uint32_t noc, uint32_t cmd_buf, uint32_t id) {
    if (noc != NOC_INDEX || cmd_buf != NCRISC_RD_CMD_BUF) return;
    const uint32_t sent = noc_reads_num_issued[noc];
    if (!number) plain += sent-before;
    number = id, before = sent, numbers |= 1 << id;
}

inline __attribute__((noinline)) void begin() {
    seen[READS] = before = noc_reads_num_issued[NOC_INDEX];
    seen[SENT] = noc_nonposted_writes_num_issued[NOC_INDEX];
    seen[ACKS] = noc_nonposted_writes_acked[NOC_INDEX];
    seen[ATOMICS] = noc_nonposted_atomics_acked[NOC_INDEX];
    seen[POSTED] = noc_posted_writes_num_issued[NOC_INDEX];
    invalidate_l1_cache();              // the other processor may have been there
    prior = table()->last[NOC_INDEX];
}

// name: a number for it, see left.py.
inline __attribute__((noinline)) void end(uint32_t name) {
    // First of all, before anything has the time to arrive.
    const uint32_t done[KINDS] = {
        NOC_STATUS_READ_REG(NOC_INDEX, NIU_MST_RD_RESP_RECEIVED), NOC_STATUS_READ_REG(NOC_INDEX, NIU_MST_NONPOSTED_WR_REQ_SENT),
        NOC_STATUS_READ_REG(NOC_INDEX, NIU_MST_WR_ACK_RECEIVED), NOC_STATUS_READ_REG(NOC_INDEX, NIU_MST_ATOMIC_RESP_RECEIVED),
        NOC_STATUS_READ_REG(NOC_INDEX, NIU_MST_POSTED_WR_REQ_SENT)};
    const uint32_t sent[KINDS] = {noc_reads_num_issued[NOC_INDEX], noc_nonposted_writes_num_issued[NOC_INDEX], noc_nonposted_writes_acked[NOC_INDEX],
                                  noc_nonposted_atomics_acked[NOC_INDEX], noc_posted_writes_num_issued[NOC_INDEX]};
    if (seen[ACKS] == sent[ACKS]) seen[SENT] = sent[SENT];                  // what has arrived has left
    uint32_t left = 0, nobody = 0, late = 0;
    for (uint32_t k = 0; k < KINDS; ++k) {
        const int32_t more = done[k]-sent[k];
        left |= (more < 0) << k;
        nobody |= (seen[k] != sent[k]) << k;
        late |= (more > 0) << k;
    }
    if (!number) plain += sent[READS]-before;
    if (!plain && !(numbers & ~1)) nobody &= ~(1 << READS);

#ifdef COMPILE_FOR_BRISC
    constexpr uint32_t mine = 0, seats = 64;
#else
    constexpr uint32_t mine = 1, seats = 64;
#endif
    Table volatile tt_l1_ptr* t = table();
    uint32_t i = name%seats, looked = 0;
    while (t->seats[mine][i].name != name) {
        if (!t->seats[mine][i].name) {
            t->seats[mine][i].name = name;
            break;
        }
        if (++looked == seats) {
            t->full = t->full+1;
            t->last[NOC_INDEX] = 0;
            return;
        }
        i = (i+1)%seats;
    }
    Seat volatile tt_l1_ptr& seat = t->seats[mine][i];
    mailboxes_t tt_l1_ptr* const box = reinterpret_cast<mailboxes_t tt_l1_ptr*>(MEM_MAILBOX_BASE);
    const uint32_t program = box->launch[box->launch_msg_rd_ptr].kernel_config.host_assigned_id & 0xffff;
    seat.runs = seat.runs+1;
    seat.kinds = seat.kinds | left | nobody << 8 | late << 16 | asks << 24;
    seat.nocs = seat.nocs | 1 << NOC_INDEX;
    for (uint32_t k = 0; k < KINDS; ++k) if (left >> k & 1) seat.left[k] = seat.left[k]+1;
    if (late) {
        seat.late = seat.late+1;
        seat.from = prior << 16 | program;
    }
    if (prior) seat.before[(prior-1)/32] = seat.before[(prior-1)/32] | 1 << (prior-1)%32;
    if (left | nobody) {
        for (uint32_t k = 0; k < 8 && seat.programs[k] != program; ++k) {
            if (seat.programs[k]) continue;
            seat.programs[k] = program;
            break;
        }
    }
    t->last[NOC_INDEX] = 1+mine*seats+i;
}
#else
inline __attribute__((always_inline)) bool asked(Kind, uint32_t, uint32_t done, uint32_t sent) { return done == sent; }
inline __attribute__((always_inline)) bool by_id(uint32_t, uint32_t, bool done) { return done; }
inline __attribute__((always_inline)) void gives(uint32_t, uint32_t, uint32_t) {}
inline void begin() {}
inline void end(uint32_t) {}
#endif
}  // namespace tt_left
