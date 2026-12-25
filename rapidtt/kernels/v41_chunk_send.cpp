// Two disjoint page streams per socket. 8 or 16 pages/notification, 2 or 4 notifications/FIFO.
// No numerical casts; both ends agree on whole-page counts before issue.
#include <cstddef>
#include <type_traits>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#if !RAPIDTT_WIRE_READER
#include "api/socket_api.h"
static_assert(std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>);
static_assert(sizeof(PACKET_HEADER_TYPE) <= 128);
#endif
#include "internal/firmware_common.h"

#ifndef EXPERTS_PIPE
#define EXPERTS_PIPE 0
#endif
#ifndef RAPIDTT_WIRE_FIFO
#define RAPIDTT_WIRE_FIFO 65536
#endif
static_assert(RAPIDTT_WIRE_FIFO == 65536 || RAPIDTT_WIRE_FIFO == 131072);
#ifndef RAPIDTT_WIRE_PACK
#define RAPIDTT_WIRE_PACK 1  // pages per fabric packet (host: max payload // pitch, at most 2)
#endif

#ifdef RECORDS_KT
#include "v41_chunk_key_pages.hpp"
#endif

void kernel_main() {
    constexpr uint32_t pitch = 2048;
#if EXPERTS_PIPE
    [[maybe_unused]] constexpr uint32_t data_cb = 27, header_cb = 28;
#if !RAPIDTT_WIRE_READER
    const auto begin = get_timestamp();
#endif
#else
    [[maybe_unused]] constexpr uint32_t data_cb = 0, header_cb = 31;
#endif
    const uint32_t lane = get_arg_val<uint32_t>(6);
#ifdef RECORDS_KT
    const uint32_t base=get_write_ptr(EXPERTS_PIPE?22:21)+1152*RAPIDTT_WIRE_READER;
    const auto ctrl=TensorAccessor(TensorAccessorArgs<0,0>(),get_arg_val<uint32_t>(9),1024);
    noc_async_read(ctrl.get_noc_addr(0),base,64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto* info=reinterpret_cast<const volatile uint32_t*>(base);
    const uint32_t slot=info[1];
    const auto span=chunk_records::stream_span(info[0],slot,get_arg_val<uint32_t>(11),RECORDS_KT);
    const uint32_t pages=span.last;
    if(span.first==pages)return;
#if RAPIDTT_WIRE_READER && RECORDS_PT
    const auto pt=TensorAccessor(TensorAccessorArgs<0,0>(),get_arg_val<uint32_t>(10),1024);
    noc_async_read(pt.get_noc_addr(slot),base+64,1024);
    noc_async_read_barrier();
    invalidate_l1_cache();
#endif
    const uint32_t begin_page=span.first;
#else
    const uint32_t pages=get_arg_val<uint32_t>(1),begin_page=0;
#endif
#if RAPIDTT_WIRE_READER || !RAPIDTT_WIRE_TX
    const auto data = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(0), pitch);
#endif
#if !RAPIDTT_WIRE_READER
    const uint32_t config = get_arg_val<uint32_t>(2);
    std::size_t arg = 3;
    auto fabric = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    auto* h = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(header_cb));
    fabric.open();
    invalidate_l1_cache();
#if RAPIDTT_WIRE_TX
    auto socket = create_sender_socket_interface(config);
    // The config buffer owns only the endpoint and rolling credit counters.
    // The private sharded payload starts at the same offset on each RX lane.
    socket.downstream_fifo_addr = get_arg_val<uint32_t>(7);
    socket.downstream_fifo_total_size = RAPIDTT_WIRE_FIFO;
    socket.write_ptr = socket.bytes_sent % RAPIDTT_WIRE_FIFO;
    set_sender_socket_page_size(socket, pitch);
    const auto dest = get_downstream_encoding(socket, 0);
    // Pre-route both data (h) and notify (h+1) headers once and hoist invariant NOC bases;
    // every fabric packet uses FLUSH_BLOCKING so payload+header leave the NIU before the
    // EDM -1 credit inline write on write_at_cmd_buf (avoids the Blackhole 2-cmd-buf race).
    fabric_set_unicast_route(h, dest);
    const uint64_t fifo_noc = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, socket.downstream_fifo_addr);
    fabric_set_unicast_route(h + 1, dest);
    const uint64_t notify_noc = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, socket.downstream_bytes_sent_addr);
#else
    auto socket = create_receiver_socket_interface(config);
    socket.fifo_addr = get_arg_val<uint32_t>(7);
    socket.fifo_total_size = RAPIDTT_WIRE_FIFO;
    socket.read_ptr = socket.fifo_addr + socket.bytes_acked % RAPIDTT_WIRE_FIFO;
    set_receiver_socket_page_size(socket, pitch);
    fabric_set_unicast_route(h, socket);
    const uint64_t ack_noc = get_noc_addr(
        socket.d2d.upstream_noc_x, socket.d2d.upstream_noc_y, socket.d2d.upstream_bytes_acked_addr);
#endif
#endif
    for (uint32_t i = begin_page+lane; i < pages; i += 2 * MATRIX_BURST) {
        const uint32_t n = pages - i >= 2 * MATRIX_BURST - 1 ? MATRIX_BURST : (pages + 1 - i) / 2;
#if RAPIDTT_WIRE_READER
        cb_reserve_back(data_cb, 1);
        const uint32_t dst_l1 = get_write_ptr(data_cb);
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t p = i + 2 * j;
#if RECORDS_PT
            const uint32_t phys=info[16+p/RECORDS_KT];
            // A masked suffix can extend one page beyond the PT. That
            // suffix has no visible keys and cannot enter a score panel.
            const auto src=data.get_noc_addr(chunk_records::translate(p,phys<RECORDS_PT?phys:0u,RECORDS_KT));
#else
            const auto src = data.get_noc_addr(p);
#endif
            noc_async_read(src, dst_l1 + j * pitch, pitch);
        }
        noc_async_read_barrier();
        cb_push_back(data_cb, 1);
#elif RAPIDTT_WIRE_TX
        socket_reserve_pages(socket, n);
        cb_wait_front(data_cb, 1);
        const uint32_t src_l1 = get_read_ptr(data_cb);
        for (uint32_t j = 0; j < n;) {
            uint32_t k = 1;
            while (k < RAPIDTT_WIRE_PACK && j + k < n && socket.write_ptr + (k + 1) * pitch <= RAPIDTT_WIRE_FIFO) ++k;
            h->to_noc_unicast_write(NocUnicastCommandHeader{fifo_noc + socket.write_ptr}, k * pitch);
            fabric.wait_for_empty_write_slot();
            fabric.send_payload_without_header_non_blocking_from_address(src_l1 + j * pitch, k * pitch);
            fabric.send_payload_flush_blocking_from_address(
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(h)), sizeof(*h));
            socket_push_pages(socket, k);
            j += k;
        }
        cb_pop_front(data_cb, 1);
        (h + 1)->to_noc_unicast_inline_write(NocUnicastInlineWriteCommandHeader{notify_noc, socket.bytes_sent});
        fabric.wait_for_empty_write_slot();
        fabric.send_payload_flush_blocking_from_address(
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(h + 1)), sizeof(*h));
#else
        socket_wait_for_pages(socket, n);
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_write(socket.read_ptr, data.get_noc_addr(i + 2 * j), pitch);
            socket_pop_pages(socket, 1);
        }
        noc_async_writes_flushed();
        fabric_socket_notify_sender_stateful(socket, fabric, h, ack_noc);
#endif
    }
#if !RAPIDTT_WIRE_READER
#if !RAPIDTT_WIRE_TX
    noc_async_write_barrier();
#endif
#if RAPIDTT_WIRE_TX
    socket_barrier(socket);  // never retire a socket with an outstanding ACK
#endif
    update_socket_config(socket);
    fabric.close();
#if EXPERTS_PIPE
    const auto end = get_timestamp();
    const uint32_t dst = get_write_ptr(29);
    auto* stat = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
    stat[0] = begin; stat[1] = begin >> 32; stat[2] = end; stat[3] = end >> 32;
    stat[4] = pages; stat[5] = RAPIDTT_WIRE_TX; stat[6] = lane; stat[7] = 0x5534464e;
    noc_async_write(dst, TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(8), 64)
                        .get_noc_addr(lane), 64);
    noc_async_write_barrier();
#endif
#endif
}
