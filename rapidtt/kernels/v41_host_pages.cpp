#include "v41_line_buffer.hpp"

#ifndef WEIGHT_READ_SLICES
#include "api/socket_api.h"

// Only core (0,0) owns the receiver configs. Publish the address of the
// immutable payload, not the ring's logical FIFO anchor or its credit word.
void kernel_main() {
    const auto configs = graph_mem(0, 64), status = graph_mem(1, 64), pages = graph_mem(2, 64);
    const bool release = graph_arg(4);
    auto* row = route_buf();
    uint32_t i = 0;
    for (; i < graph_arg(3); ++i) {
        noc_async_read(configs.get_noc_addr(i), (uint32_t)row, 64);
        noc_async_read_barrier();
        const uint32_t length = row[1];
        invalidate_l1_cache();
        auto s = create_receiver_socket_interface(row[0]);
        const uint32_t sent = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(s.bytes_sent_addr);
        if (!s.is_h2d || s.fifo_total_size != length) break;
        if (release) {
            // A failed preload can leave a short last ring and an unused tail.
            // The producer has stopped. Never wait for more pages or ACK holes.
            if (!sent) break;
            const uint32_t outstanding = sent - s.bytes_acked, page = row[2];
            if (!outstanding || sent > length || outstanding > length || outstanding % page) continue;
            set_receiver_socket_page_size(s, page);
            socket_pop_pages(s, outstanding / page);
            socket_notify_sender(s);
            update_socket_config(s);
            continue;
        }
        if (sent != length || s.bytes_acked || (s.h2d.data_addr_lo & 63)) break;
        row[0] = s.h2d.data_addr_lo;
        row[1] = s.h2d.data_addr_hi;
        row[2] = s.h2d.pcie_xy_enc;
        row[3] = length;  // words 4:16 are zero in the input
        noc_async_write((uint32_t)row, pages.get_noc_addr(i), 64);
        noc_async_write_barrier();
    }
    if (release) {
        noc_async_write_barrier();
        return;
    }
    for (uint32_t w = 0; w < 16; ++w) row[w] = 0;
    row[0] = i;
    noc_async_write((uint32_t)row, status.get_noc_addr(0), 64);
    noc_async_write_barrier();
}
#else
#include "host_read.hpp"

// Replayable grid gather: (segment, byte offset, byte count) per request.
// Reject invalid requests without touching their output rows.
void kernel_main() {
    const uint32_t segments = graph_arg(3), pitch = graph_arg(4);
    const auto pages = graph_mem(0, 64), requests = graph_mem(1, 64), out = graph_mem(2, pitch);
    auto* row = route_buf();
    const uint32_t dst = (uint32_t)(row + 16);
    for (uint32_t i = graph_first(); i < graph_tasks(); i += graph_stride()) {
        noc_async_read(requests.get_noc_addr(i), (uint32_t)row, 64);
        noc_async_read_barrier();
        const uint32_t segment = row[0], offset = row[1], bytes = row[2];
        if (segment >= segments || bytes > pitch) continue;
        noc_async_read(pages.get_noc_addr(segment), (uint32_t)row, 64);
        noc_async_read_barrier();
        if (!weight_read(row, offset, dst, bytes)) continue;
        noc_async_read_barrier();
        noc_async_write(dst, out.get_noc_addr(i), bytes);
        noc_async_write_barrier();
    }
}
#endif
