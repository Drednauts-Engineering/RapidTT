#pragma once
// The way of a core to another card: the router of one lane of a link, for a kernel whose senders are other cores than those of nn_sum.hpp. That says
// where what is needed for it stands. For NoC 1.
#include "nn_sum.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace nn::sum {
struct Router : tt::tt_fabric::WorkerToFabricEdmSender {
    explicit Router(uint32_t number) {                      // of the lane, among those of all links
        const auto table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
        const uint32_t channel = *area(WAY+16*(number/lanes)+7+number%lanes);
        const auto& to = table->read_only[channel];
        init(true, to.edm_noc_x, to.edm_noc_y, to.edm_buffer_base_addr, to.num_buffers_per_channel, to.edm_connection_handshake_addr,
             to.edm_worker_location_info_addr, to.buffer_size_bytes, to.buffer_index_semaphore_id,
             reinterpret_cast<volatile uint32_t*>(&table->read_write[channel].worker_flow_control_semaphore),
             reinterpret_cast<volatile uint32_t*>(area(CLOSED)), reinterpret_cast<uint32_t>(area(CURSOR)),
             to.worker_free_slots_stream_id, StreamId{0xffffffff});
        open();
    }
};
}  // namespace nn::sum
