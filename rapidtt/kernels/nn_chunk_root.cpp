#include "nn_io.hpp"
#include "nn_room.hpp"
#include "mcast.hpp"  // apart: the root of each group, in its upper left corner, to this group
#include "mcast_number.hpp"
#include "nn_chunk.hpp"

// At the root of a group: one processor reads x on NoC 1, the other one gives it to the cores on NoC 0.
using namespace chunk;

namespace {
constexpr uint32_t bytes = NN_TILE_X, joined = NN_JOINED;       // of a tile of x. Pieces that are read together

// Reads of tiles, one after the other from the same bank. The NoC leaves a set of registers only when it has sent what stands there. So two of the
// four sets take turns: that for reads and that for writes, for nobody writes on this NoC here.
class Reads {
    static constexpr uint32_t apart = (write_cmd_buf^read_cmd_buf) << NOC_CMD_BUF_OFFSET_BIT;
    static constexpr uint32_t word(uint32_t name) { return (name-NOC_TARG_ADDR_LO)/4; }
    NocCmdBufState kept;                                // of the registers for writes: other kernels count on what they have written there
    uint32_t next = (read_cmd_buf << NOC_CMD_BUF_OFFSET_BIT)+(noc_index << NOC_INSTANCE_OFFSET_BIT)+NOC_TARG_ADDR_LO, asked = 0;

public:
    Reads() {
        noc_cmd_buf_save_state(noc_index, write_cmd_buf, &kept);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_MID, 0);
        NOC_CMD_BUF_WRITE_REG(noc_index, write_cmd_buf, NOC_RET_ADDR_COORDINATE, NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_RET_ADDR_COORDINATE));
    }
    void end() {
        noc_cmd_buf_restore_state(noc_index, write_cmd_buf, &kept);
        noc_async_read_set_trid(0);
    }
    void begin(uint32_t id) {
        ncrisc_noc_set_transaction_id(noc_index, read_cmd_buf, id);
        ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, id);
    }
    void bank(uint64_t door) {
        ncrisc_noc_read_set_state<noc_mode, true, true>(noc_index, read_cmd_buf, door, bytes, channel);
        ncrisc_noc_read_set_state<noc_mode, true, true>(noc_index, write_cmd_buf, door, bytes, channel);
    }
    void tile(uint32_t from, uint32_t to) {
        const auto r = reinterpret_cast<volatile uint32_t*>(next);
        while (r[word(NOC_CMD_CTRL)]) {}
        r[word(NOC_RET_ADDR_LO)] = to, r[word(NOC_TARG_ADDR_LO)] = from, r[word(NOC_CMD_CTRL)] = NOC_CTRL_SEND_REQ;
        next ^= apart;
        ++asked;
    }
    void sent() { noc_reads_num_issued[noc_index] += asked, asked = 0; }
    // A read counts only when it has left the registers
    bool came(uint32_t id) const {
        return noc_cmd_buf_ready(noc_index, read_cmd_buf) && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
               ncrisc_noc_read_with_transaction_id_flushed(noc_index, id);
    }
};

// x can be two tensors, whose inputs stand one behind the other in the matrix.
void read() {
    // To go from bank to bank takes a while. So pieces of one row of tiles, which make a row again, are read a few at a time: a run.
    static_assert(blocks%(strips*joined) == 0 && (rows == 1 || joined == 1));
    constexpr uint32_t run = joined*block, runs = pieces/joined, ahead = NN_STAGE-1;            // tiles of a row; all of them, and those on their way
    static_assert(nn::counted(rows*run));
    uint32_t x[2], wide[2], skipped[2];                 // address, tiles in a row, and those of other cards
    constexpr uint32_t parts[2] = {NN_PARTS0, NN_PARTS1}, part[2] = {NN_INPUTS0, inputs-NN_INPUTS0};
    for (uint32_t i = 0; i < 2; ++i) {
        x[i] = get_common_arg_val<uint32_t>(2*i), wide[i] = get_common_arg_val<uint32_t>(2*i+1);
        skipped[i] = parts[i] ? *nn::words(get_common_arg_val<uint32_t>(4))*parts[i]/NN_CARDS*part[i] : 0;
    }
    const uint32_t first = (nn::me()/group)*turns*rows, base = get_write_ptr(cb_read);
    uint64_t door[nn::banks];
    for (uint32_t b = 0; b < nn::banks; ++b) door[b] = nn::bank(b, 0);
    Reads reads;
    // One bank after the other: then a tile takes no more than two addresses.
    const auto ask = [&](uint32_t n) {
        constexpr uint32_t across = blocks/strips/joined;
        const uint32_t top = first+n/across%turns*rows, from = n/across/turns%strips*(inputs/strips)+n%across*run, to = base+n%NN_STAGE*rows*run*bytes;
        reads.begin(1+n%ahead);
        for (uint32_t b = 0; b < nn::banks; ++b) {
            reads.bank(door[b]);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t row = top+r < NN_TALL ? top+r : NN_TALL-1;           // behind the end the last one again
                for (uint32_t i = from >= NN_INPUTS0; i < (NN_INPUTS0 < inputs ? 2 : 1); ++i) {
                    const uint32_t before = i ? NN_INPUTS0 : 0, begin = i && from < NN_INPUTS0 ? NN_INPUTS0 : from;
                    const uint32_t end = i || from+run < NN_INPUTS0 ? from+run : NN_INPUTS0, page = row*wide[i]+skipped[i]+begin-before;
                    const uint32_t lack = (b-page)%nn::banks;                       // the first of these tiles that is in this bank
                    uint32_t at = static_cast<uint32_t>(door[b])+x[i]+(page+lack)/nn::banks*bytes, there = to+(r*run+begin-from+lack)*bytes;
                    for (uint32_t k = begin+lack; k < end; k += nn::banks, at += bytes, there += nn::banks*bytes) reads.tile(at, there);
                }
            }
        }
        reads.sent();
    };
    for (uint32_t asked = 0, came = 0; came < runs;) {
        if (asked < runs && asked-came < ahead && cb_pages_reservable_at_back(cb_read, (asked-came+1)*rows*run)) ask(asked++);
        if (came < asked && reads.came(1+came%ahead)) {
            cb_push_back(cb_read, rows*run);
            ++came;
        }
    }
    reads.end();
}

// A piece goes out in packets, and its flag behind it, but only when all cores have answered to these (nn_tell.hpp). Meanwhile the next pieces are on
// their way already. So each packet has a number of the NoC for itself, which counts one up for a multicast and one down for each core that answers,
// with 8 bits (tt-isa-documentation, WormholeB0/NoC/Counters.md: Broadcast write requests).
void give() {
    constexpr uint32_t size = piece*bytes, most = 16384/bytes*bytes, packets = (size+most-1)/most, others = group-1, numbers = 14, of_flags = 15;
    static_assert(others < 256);
    const uint32_t first = nn::me(), last = first+group-1, from = get_read_ptr(cb_read), there = get_semaphore(f_there);
    const uint64_t room = nn::over(first, last, get_write_ptr(cb_x)), flag = nn::over(first, last, there);
    uint32_t full[16] = {};                             // the count of each number when all have answered
    reset_noc_trid_barrier_counter();
    const auto answered = [&](uint32_t number) { return (NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(number)) & 255) == full[number]; };
    const auto goes = [&](uint32_t number) { full[number] = (full[number]+1-others) & 255; };
    uint32_t n = 0, k = 0, sent = 0, landed = 0, told = 0;      // the next packet: k of piece n. Packets that are out, and that all have. Pieces they know of
    while (told < pieces) {
        invalidate_l1_cache();
        if (n < pieces && sent-landed < numbers && noc_cmd_buf_ready(noc_index, write_cmd_buf) &&
            (k || (cb_pages_available_at_front(cb_read, (n-told+1)*piece) &&
                   static_cast<int32_t>(*nn::words(get_semaphore(f_free+n%slots))-n/slots*NN_WORKERS) >= 0))) {
            const uint32_t number = 1+sent%numbers, at = k*most;
            mcast::write(from+n%(NN_STAGE*joined)*size+at, room+n%slots*size+at, k+1 == packets ? size-at : most, others, number);
            goes(number), ++sent;
            if (++k == packets) k = 0, ++n;
        }
        while (landed < sent && answered(1+landed%numbers)) ++landed;
        if (const uint32_t whole = landed/packets; whole != told && answered(of_flags)) {       // all have seen the last flag, so its word can change
            *nn::words(there) = whole;
            nn::settle(there);
            mcast::flag(there, flag, others, of_flags);
            goes(of_flags);
            cb_pop_front(cb_read, (whole-told)*piece);
            told = whole;
        }
    }
    noc_async_write_barrier();
    reset_noc_trid_barrier_counter();                   // others wait until they are 0
    ncrisc_noc_set_transaction_id(noc_index, write_cmd_buf, 0);
    ncrisc_noc_set_transaction_id(noc_index, write_reg_cmd_buf, 0);
}
}  // namespace

void kernel_main() {
    if (noc_index) read();
    else give();
}
