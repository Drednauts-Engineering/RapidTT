#pragma once
// Multicasts to a rectangle, one behind the other without a pause. mcast::write and nn::tell_all wait until all cores have answered for all that this
// one has sent, and until then nothing more leaves it: a third of the time, with 64 KiB each. Here every packet has a transaction ID of its own, so
// its sender can wait for the answers to one block while the next one is on its way.
//
// The NoC counts for each ID what is not answered yet: one more for a multicast, but one less for every core that answers, and it has 8 bits
// (tt-metal issue 70216). So the count ends dests-1 lower than before, and on the way it has no value twice: with one packet for each ID, to 2 cores
// at least and 255 at most, it says when all have answered. close() sets all counts to 0: they outlive a kernel, and the next one on this core may
// wait until nothing with an ID is on its way, as noc_async_read_barrier_with_trid() does. It would wait forever.
#include "nn_io.hpp"
#include "mcast.hpp"  // one: or that of the kernel, which sends all of these

namespace nn {
class Casts {
    uint32_t end[16];                                       // the count of each ID when everything is answered
    static uint32_t count(uint32_t id) { return NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(id)) & 0xff; }

public:
    Casts() {
        noc_async_write_barrier();
        for (uint32_t id = 0; id < 16; ++id) end[id] = count(id);
    }
    // One packet, NOC_MAX_BURST_SIZE bytes at most. The last one with this ID has landed.
    void send(uint32_t id, uint32_t from, uint64_t to, uint32_t bytes, uint32_t dests) {
        mcast::packet(from, to, bytes, dests, id);
        end[id] = (end[id]+1-dests) & 0xff;
    }
    bool landed(uint32_t id) const { return count(id) == end[id]; }
    static uint32_t issued() { return noc_nonposted_writes_num_issued[noc_index]; }
    // Whether so many of all writes have left: their bytes here may change.
    static bool left(uint32_t issued) { return static_cast<int32_t>(NOC_STATUS_READ_REG(noc_index, NIU_MST_NONPOSTED_WR_REQ_SENT)-issued) >= 0; }
    void close() const {
        noc_async_write_barrier();
        noc_async_write_set_trid(0);                        // the ID of a command buffer outlives the kernel, too
        reset_noc_trid_barrier_counter();                   // of all IDs: the simulator knows no other mask
    }
};
}  // namespace nn
