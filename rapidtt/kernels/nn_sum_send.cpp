// A sender of nn_sum.hpp, on NoC 1. The connection to its router can stay open for several sums.
#include "nn_sum.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

using namespace nn::sum;

namespace {
class Sender {
    uint32_t number = 0;                                    // of this core among the senders
    tt::tt_fabric::WorkerToFabricEdmSender router;
    bool here() const { return number < links*lanes; }

public:
    Sender() {
        while (here() && *area(SENDERS+number) != nn::me()) ++number;
        if (!here()) return;
        const auto table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
        const uint32_t channel = *area(WAY+16*(number/lanes)+7+number%lanes);
        const auto& to = table->read_only[channel];
        router.init(true, to.edm_noc_x, to.edm_noc_y, to.edm_buffer_base_addr, to.num_buffers_per_channel, to.edm_connection_handshake_addr,
                    to.edm_worker_location_info_addr, to.buffer_size_bytes, to.buffer_index_semaphore_id,
                    reinterpret_cast<volatile uint32_t*>(&table->read_write[channel].worker_flow_control_semaphore),
                    reinterpret_cast<volatile uint32_t*>(area(CLOSED)), reinterpret_cast<uint32_t>(area(CURSOR)),
                    to.worker_free_slots_stream_id, StreamId{0xffffffff});
        router.open();
    }
    void send();
    void close() {
        if (here()) router.close();
    }
};

void Sender::send() {
    next(1);
    if (!here()) return;
    const Cut cut;
    const uint32_t line = cores/NN_WIDE*cut.across+(cut.end+cut.wide-1)/cut.wide, first = number%lanes*cut.share;       // pieces
    const uint32_t mine = first >= line ? 0 : line-first < cut.share ? line-first : cut.share, out = get_write_ptr(cb_out);
    uint32_t left = (mine+cut.together-1)/cut.together;
    uint8_t packets[seats];                                 // those that have not gone
    for (uint32_t n = 0; n < left; ++n) packets[n] = n;
    router.setup_stateful_send_cmd_bufs();
    for (uint32_t i = 0; left;) {
        if (i >= left) {
            i = 0;
            invalidate_l1_cache();
        }
        const uint32_t n = packets[i], at = out+n*seat;
        const auto ready = area(READY+n);
        if (*ready != full) {
            ++i;
            continue;
        }
        *ready = 0;
        packets[i] = packets[--left];
        router.wait_for_empty_write_slot();
        router.send_current_slot_stateful_non_blocking_from_address(at, header+(nn::words(at)[10] & 0xffff));
    }
}
}  // namespace

void kernel_main() {
    Sender sender;
    sender.send();
    sender.close();
    noc_async_write_barrier();
}
