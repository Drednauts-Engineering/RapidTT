// The transfers of the draft model between the two cards of its rank, with the calls of the fabric and the credits that v41_expert_reply_wire has. Two reads are on their
// way, and four pages go with one notification through a FIFO of eight.
//   OA_DUPLEX: both directions in one launch, in packets of 4 KiB. Every packet is waited for.
//   DRAFT_SPARSE_RING (role 0): ring_sync (64 B) says which rows of the ring go: [count, r0..r11]. 0 or more than 12: all 160; 0xffffffff: none.
//   DRAFT_SHARED_REPLY (role 2 with DRAFT_SPARSE_REPLY): 50 pages of the shared expert ([5, 5120] FP32), then 10 for each of the rows that have results.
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
#if (defined(DRAFT_SPARSE_REPLY) || defined(DRAFT_SPARSE_RING)) && defined(ARCH_BLACKHOLE)
#include "internal/tt-1xx/cache.h"
#endif

void kernel_main() {
    constexpr uint32_t pitch = 2048;
#ifndef DRAFT_PACK4K
#define DRAFT_PACK4K 0
#endif
    constexpr uint32_t step = 2;                // the two links take turns
    const uint32_t first = get_arg_val<uint32_t>(6);
    uint32_t pages = get_arg_val<uint32_t>(1);
#ifdef DRAFT_SPARSE_RING
    static_assert(DRAFT_ROLE == 0);
    const auto rmeta = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(7), 1024);
#if RAPIDTT_WIRE_READER
    const uint32_t rbuf_addr = get_write_ptr(0);
#else
    const uint32_t rbuf_addr = get_write_ptr(1);
#endif
    noc_async_read(rmeta.get_noc_addr(get_arg_val<uint32_t>(8), DRAFT_RING_CTRL_OFF), rbuf_addr, 64);
    noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
    const auto* rbuf = reinterpret_cast<const volatile uint32_t*>(rbuf_addr);
    const uint32_t cnt = rbuf[0];
#if RAPIDTT_WIRE_READER || !RAPIDTT_WIRE_TX
#ifdef DRAFT_RING_SLOTS
    uint16_t ring_rows[12];
    uint32_t ring_base = rbuf[15];
    if (ring_base >= static_cast<uint32_t>(DRAFT_RING_SLOTS) * 160u || (ring_base % 160u) != 0u) ring_base = 0u;
#else
    uint8_t ring_rows[12];
    constexpr uint32_t ring_base = 0u;
#endif
    bool sparse_ring = false;
#endif
    if (cnt == 0xffffffffu) {
        pages = 0;
    } else if (cnt >= 1u && cnt <= 12u) {
        pages = cnt;
#if RAPIDTT_WIRE_READER || !RAPIDTT_WIRE_TX
        sparse_ring = true;
        for (uint32_t k = 0; k < cnt; ++k) {
            uint32_t row = rbuf[1u + k];
            if (row >= 160u) row %= 160u;
#ifdef DRAFT_RING_SLOTS
            ring_rows[k] = static_cast<uint16_t>(ring_base + row);
#else
            ring_rows[k] = static_cast<uint8_t>(row);
#endif
        }
#endif
    } else {
        pages = 160u;
    }
#endif
#ifdef DRAFT_SPARSE_REPLY
    static_assert(DRAFT_ROLE == 2);
    const auto rmap = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(7), 64);
#if RAPIDTT_WIRE_READER
    const uint32_t rbuf_addr = get_write_ptr(0);
#else
    const uint32_t rbuf_addr = get_write_ptr(1);
#endif
    for (uint32_t r = 0; r < 5; ++r)
        noc_async_read(rmap.get_noc_addr(r), rbuf_addr + r * 64, 64);
    noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
    const auto* rbuf = reinterpret_cast<const volatile uint32_t*>(rbuf_addr);
    uint32_t mask = 0;
    for (uint32_t r = 0; r < 5; ++r) {
        for (uint32_t s = 0; s < 3; ++s) {
            const uint32_t v = rbuf[16 * r + s];
#if RAPIDTT_WIRE_TX
            if (v < 15) mask |= 1u << v;
#else
            if (v >= 15 && v < 30) mask |= 1u << (v - 15);
#endif
        }
    }
#if RAPIDTT_WIRE_READER || !RAPIDTT_WIRE_TX
    uint8_t active[15];
#endif
    uint32_t active_n = 0;
    for (uint32_t s = 0; s < 15; ++s) {
        if (mask & (1u << s)) {
#if RAPIDTT_WIRE_READER || !RAPIDTT_WIRE_TX
            active[active_n] = static_cast<uint8_t>(s);
#endif
            ++active_n;
        }
    }
#ifdef DRAFT_SHARED_REPLY
    constexpr uint32_t common_pages = 50u;
    pages = common_pages + active_n * 10u;
#else
    pages = active_n * 10u;
#endif
#endif
#if RAPIDTT_WIRE_READER || !RAPIDTT_WIRE_TX
    constexpr uint32_t page = DRAFT_PITCH;
    constexpr uint32_t per_page = page / pitch;
    static_assert(page % pitch == 0);
    const auto packet = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(0), page);
#ifdef DRAFT_SHARED_REPLY
    const auto common_acc = TensorAccessor(TensorAccessorArgs<0, 0>(), get_common_arg_val<uint32_t>(DRAFT_CRA_BASE), 20480);
#endif
#endif
#ifdef DRAFT_QA_WAIT
#endif
#if RAPIDTT_WIRE_READER
    // CB0 holds 8 pages normally (16 pages when DRAFT_QA_WAIT splits at page 10 so no batch ever wraps).
#ifdef DRAFT_QA_WAIT
    bool qa_waited = false;
#endif
    for (uint32_t i = first; i < pages; ) {
#ifdef DRAFT_QA_WAIT
        if (!qa_waited && i >= 10u) {
            auto* qa_box = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                get_common_arg_val<uint32_t>(DRAFT_CRA_BASE));
            noc_semaphore_wait(qa_box, 10u);
            noc_semaphore_set(qa_box, 0);
            qa_waited = true;
        }
#endif
        const uint32_t rem = (pages - i + step - 1) / step;
        uint32_t n = rem < 4 ? rem : 4;
#ifdef DRAFT_QA_WAIT
        if (i < 10u) {
            const uint32_t pre = (10u - i + step - 1u) / step;
            if (n > pre) n = pre;
        }
#endif
        cb_reserve_back(0, n);
        uint32_t dst = get_write_ptr(0);
        for (uint32_t k = 0; k < n; ++k, i += step, dst += pitch) {
#ifdef DRAFT_SPARSE_REPLY
            const uint32_t slot = active[i / 10u], sub = i % 10u;
            noc_async_read(packet.get_noc_addr(slot, sub * pitch), dst, pitch);
#elif defined(DRAFT_SPARSE_RING)
            const uint32_t row = sparse_ring ? static_cast<uint32_t>(ring_rows[i]) : (ring_base + i);
            noc_async_read(packet.get_noc_addr(row, 0), dst, pitch);
#else
            noc_async_read(packet.get_noc_addr(i / per_page, (i % per_page) * pitch), dst, pitch);
#endif
        }
        noc_async_read_barrier();
        cb_push_back(0, n);
    }
#else
    if (first < pages) {
        const uint32_t config = get_arg_val<uint32_t>(2);
        std::size_t arg = 3;
        auto fabric = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
        auto* headers = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(1));
        fabric.open();
#if RAPIDTT_WIRE_TX
        auto socket = create_sender_socket_interface(config);
        set_sender_socket_page_size(socket, pitch);
        const auto dest = get_downstream_encoding(socket, 0);
        fabric_set_unicast_route(headers, dest);
        fabric_set_unicast_route(headers + 1, dest);
        const auto downstream_bytes_sent_noc_addr = get_noc_addr(
            dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, socket.downstream_bytes_sent_addr);
        for (uint32_t i = first; i < pages; ) {
            const uint32_t rem = (pages - i + step - 1) / step;
            uint32_t n = rem < 4 ? rem : 4;
#ifdef DRAFT_QA_WAIT
            if (i < 10u) {
                const uint32_t pre = (10u - i + step - 1u) / step;
                if (n > pre) n = pre;
            }
#endif
            socket_reserve_pages(socket, n);
            cb_wait_front(0, n);
            const uint32_t src = get_read_ptr(0);
            for (uint32_t j = 0; j < n; ) {
                const uint32_t k = (j + 1 < n && socket.write_ptr + 2 * pitch <= socket.downstream_fifo_total_size) ? 2u : 1u;
                const auto target = get_noc_addr(dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y,
                                                 socket.downstream_fifo_addr + socket.write_ptr);
                headers->to_noc_unicast_write(NocUnicastCommandHeader{target}, k * pitch);
                fabric.wait_for_empty_write_slot();
                fabric.send_payload_without_header_non_blocking_from_address(src + j * pitch, k * pitch);
                fabric.send_payload_flush_blocking_from_address(reinterpret_cast<uintptr_t>(headers), sizeof(*headers));
                socket_push_pages(socket, k);
                j += k;
            }
            cb_pop_front(0, n);
            i += n * step;
            (headers + 1)->to_noc_unicast_inline_write(
                NocUnicastInlineWriteCommandHeader{downstream_bytes_sent_noc_addr, socket.bytes_sent});
            fabric.wait_for_empty_write_slot();
            fabric.send_payload_flush_blocking_from_address(reinterpret_cast<uintptr_t>(headers + 1), sizeof(*headers));
        }
#else
        auto socket = create_receiver_socket_interface(config);
        set_receiver_socket_page_size(socket, pitch);
        fabric_set_unicast_route(headers, socket);
        const auto upstream_bytes_acked_noc_addr = get_noc_addr(
            socket.d2d.upstream_noc_x, socket.d2d.upstream_noc_y, socket.d2d.upstream_bytes_acked_addr);
        // OUT receives the upper half of every 5120-column FP32 row.
        constexpr uint32_t width = DRAFT_ROLE == 3 ? 5 : per_page;
        for (uint32_t i = first; i < pages; ) {
            const uint32_t rem = (pages - i + step - 1) / step;
            const uint32_t n = rem < 4 ? rem : 4;
            socket_wait_for_pages(socket, n);
            for (uint32_t k = 0; k < n; ++k, i += step) {
#ifdef DRAFT_SPARSE_REPLY
                if (i < common_pages) {
                    const auto dst = common_acc.get_noc_addr(i / 10u, (i % 10u) * pitch);
                    noc_async_write(socket.read_ptr, dst, pitch);
                } else {
                    const uint32_t j = i - common_pages;
                    const uint32_t slot = active[j / 10u], sub = j % 10u;
                    const auto dst = packet.get_noc_addr(slot * 10u + sub, 0);
                    noc_async_write(socket.read_ptr, dst, pitch);
                }
#elif defined(DRAFT_SPARSE_RING)
                const uint32_t row = sparse_ring ? static_cast<uint32_t>(ring_rows[i]) : (ring_base + i);
                const auto dst = packet.get_noc_addr(row, 0);
                noc_async_write(socket.read_ptr, dst, pitch);
#else
                const auto dst = packet.get_noc_addr(i / width, ((DRAFT_ROLE == 3 ? 5 : 0) + i % width) * pitch);
                noc_async_write(socket.read_ptr, dst, pitch);
#endif
                socket_pop_pages(socket, 1);
            }
            noc_async_writes_flushed();
            fabric_socket_notify_sender_stateful(socket, fabric, headers, upstream_bytes_acked_noc_addr);
        }
        noc_async_write_barrier();
#endif
        update_socket_config(socket);
        fabric.close();
    }
#endif
}
