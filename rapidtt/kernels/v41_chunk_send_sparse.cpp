// Sparse transport of hw_combine_return's existing page-indexed packet.
// One header; groups of <=16 payload pages share a notification. 32-page (64 KiB) or 64-page (128 KiB) FIFO.
#include <cstddef>
#include <type_traits>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#if !RAPIDTT_WIRE_READER
#include "api/socket_api.h"
// Reject e.g. missing fabric defines rather than compiling a 1D fallback.
static_assert(std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>);
static_assert(sizeof(PACKET_HEADER_TYPE) <= 128);
#endif
#include "internal/firmware_common.h"
#ifndef RAPIDTT_WIRE_FIFO
#define RAPIDTT_WIRE_FIFO 65536
#endif
static_assert(RAPIDTT_WIRE_FIFO == 65536 || RAPIDTT_WIRE_FIFO == 131072);
#ifndef RAPIDTT_WIRE_PACK
#define RAPIDTT_WIRE_PACK 1  // pages per fabric packet (host: max payload // pitch, at most 2)
#endif
#define RAPIDTT_WIRE_GROUP 16  // payload pages per notification (all three kernels agree)
static_assert(RAPIDTT_WIRE_GROUP >= 1 && RAPIDTT_WIRE_GROUP <= 16 && 2 * RAPIDTT_WIRE_GROUP * 2048 <= RAPIDTT_WIRE_FIFO);

namespace expert_fold {
constexpr uint32_t pitch = 2048, owner = RAPIDTT_COMBINE_OWNER;
struct LivePages {
    uint32_t batch, link, alive[32];
    uint16_t term[192];
    void capture(uint32_t addr) {
        const auto* map = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(addr);
        for (uint32_t r = 0; r < batch; ++r) {
            uint32_t mask = 0;
            for (uint32_t s = 0; s < 6; ++s) mask |= uint32_t(map[16 * r + s] < 6 * batch && !(map[16 * r + 6 + s] >> 31)) << s;
            alive[r] = mask;
            for (uint32_t s = 0; s < 6; ++s) term[6 * r + s] = map[16 * r + 6 + s];
        }
    }
    template<class Transfer> void stream(Transfer transfer) {
        uint32_t list[16] = {};
        uint16_t meta[16] = {};
        uint32_t n = 0;
        transfer(list, meta, 1);  // each link carries a complete, independent header
        for (uint32_t row = 0; row < batch; ++row) {
            const uint32_t mask = alive[row] | (owner << 6);
            for (uint32_t s = 0; s < 6 + owner; ++s) if (mask & (1u << s)) {
                const uint32_t first = 1 + ((6 + owner) * row + s) * 10;
                const uint16_t rs = static_cast<uint16_t>((row << 7) | (s << 4));
                for (uint32_t j = link; j < 10; j += 2) {
                    list[n] = first + j;
                    meta[n] = static_cast<uint16_t>(rs | j);
                    if (++n == RAPIDTT_WIRE_GROUP) { transfer(list, meta, n); n = 0; }
                }
            }
        }
        if (n) transfer(list, meta, n);
    }
};
} // namespace expert_fold

void kernel_main() {
    using namespace expert_fold;
    LivePages live;
    live.batch = 32;
    const uint32_t panels = get_arg_val<uint32_t>(1) / 32;
    live.link = get_arg_val<uint32_t>(6);
#if !RAPIDTT_WIRE_TX
    const auto packet = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(0), pitch);
#endif
#if RAPIDTT_WIRE_READER
    const uint32_t first = get_arg_val<uint32_t>(9);
    const auto y = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(0), 20480);
    const auto maps = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(7), 64);
    const auto common = TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(8), 20480);
    for (uint32_t panel = 0; panel < panels; ++panel) live.stream([&](const uint32_t* pages, const uint16_t* meta, uint32_t n) {
        const uint32_t offset = first + panel * 32;
        cb_reserve_back(0, 1);
        const uint32_t base = get_write_ptr(0);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t page = pages[i], addr = base + i * pitch;
            if (!page) {
                for (uint32_t r = 0; r < live.batch; ++r) noc_async_read(maps.get_noc_addr(offset + r), addr + 64 * r, 64);
            } else {
                const uint32_t m = meta[i];
                const uint32_t row = m >> 7, slot = (m >> 4) & 7u, sub = m & 15u;
                if (owner && slot == 6u) {
                    noc_async_read(common.get_noc_addr(panel * 32 + row, sub * pitch), addr, pitch);
                } else {
                    // Header words 6..11 map each live slot into compact Y.
                    noc_async_read(y.get_noc_addr(live.term[6 * row + slot], sub * pitch), addr, pitch);
                }
            }
        }
        noc_async_read_barrier();
        if (!pages[0]) { invalidate_l1_cache(); live.capture(base); }
        cb_push_back(0, 1);
    });
#else
    const auto begin = get_timestamp();
    uint32_t sent = 0;
    const uint32_t config = get_arg_val<uint32_t>(2);
    std::size_t arg = 3;
    auto fabric = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    auto* headers = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(31));
    fabric.open();
    invalidate_l1_cache();
#if RAPIDTT_WIRE_TX
    auto socket = create_sender_socket_interface(config);
    // The config buffer owns only the endpoint and rolling credit counters.
    // The private sharded payload starts at the same offset on each RX lane.
    socket.downstream_fifo_addr = get_arg_val<uint32_t>(11);
    socket.downstream_fifo_total_size = RAPIDTT_WIRE_FIFO;
    socket.write_ptr = socket.bytes_sent % RAPIDTT_WIRE_FIFO;
    set_sender_socket_page_size(socket, pitch);
    const auto dest = get_downstream_encoding(socket, 0);
    // Pre-route both data (headers) and notify (headers+1) once and hoist invariant NOC bases;
    // every fabric packet uses FLUSH_BLOCKING so payload+header leave the NIU before the
    // EDM -1 credit inline write on write_at_cmd_buf (avoids the Blackhole 2-cmd-buf race).
    fabric_set_unicast_route(headers, dest);
    const uint64_t fifo_noc = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, socket.downstream_fifo_addr);
    fabric_set_unicast_route(headers + 1, dest);
    const uint64_t notify_noc = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, socket.downstream_bytes_sent_addr);
    for (uint32_t panel = 0; panel < panels; ++panel) live.stream([&](const uint32_t* pages, const uint16_t*, uint32_t n) {
        sent += n;
        socket_reserve_pages(socket, n);
        cb_wait_front(0, 1);
        const uint32_t base_rd = get_read_ptr(0);
        for (uint32_t i = 0; i < n;) {
            const uint32_t page = pages[i], addr = base_rd + i * pitch;
            if (!page) {
                invalidate_l1_cache();
                live.capture(addr);
            }
            uint32_t k = 1;
            if (page) while (k < RAPIDTT_WIRE_PACK && i + k < n && pages[i + k] && socket.write_ptr + (k + 1) * pitch <= RAPIDTT_WIRE_FIFO) ++k;
            headers->to_noc_unicast_write(NocUnicastCommandHeader{fifo_noc + socket.write_ptr}, k * pitch);
            fabric.wait_for_empty_write_slot();
            fabric.send_payload_without_header_non_blocking_from_address(addr, k * pitch);
            fabric.send_payload_flush_blocking_from_address(
                static_cast<uint32_t>(reinterpret_cast<uintptr_t>(headers)), sizeof(*headers));
            socket_push_pages(socket, k);
            i += k;
        }
        cb_pop_front(0, 1);
        (headers + 1)->to_noc_unicast_inline_write(NocUnicastInlineWriteCommandHeader{notify_noc, socket.bytes_sent});
        fabric.wait_for_empty_write_slot();
        fabric.send_payload_flush_blocking_from_address(
            static_cast<uint32_t>(reinterpret_cast<uintptr_t>(headers + 1)), sizeof(*headers));
    });
#else
    auto socket = create_receiver_socket_interface(config);
    socket.fifo_addr = get_arg_val<uint32_t>(11);
    socket.fifo_total_size = RAPIDTT_WIRE_FIFO;
    socket.read_ptr = socket.fifo_addr + socket.bytes_acked % RAPIDTT_WIRE_FIFO;
    set_receiver_socket_page_size(socket, pitch);
    fabric_set_unicast_route(headers, socket);
    const uint64_t ack_noc = get_noc_addr(
        socket.d2d.upstream_noc_x, socket.d2d.upstream_noc_y, socket.d2d.upstream_bytes_acked_addr);
    for (uint32_t panel = 0; panel < panels; ++panel) live.stream([&](const uint32_t* pages, const uint16_t*, uint32_t n) {
        sent += n;
        socket_wait_for_pages(socket, n);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t page = pages[i];
            if (!page) {
                invalidate_l1_cache();
                live.capture(socket.read_ptr);
            }
            if (page || !live.link) noc_async_write(socket.read_ptr, packet.get_noc_addr(panel * (1 + 320 * (6 + owner)) + page), pitch);
            socket_pop_pages(socket, 1);
        }
        noc_async_writes_flushed();
        fabric_socket_notify_sender_stateful(socket, fabric, headers, ack_noc);
    });
    noc_async_write_barrier();
#endif
#if RAPIDTT_WIRE_TX
    socket_barrier(socket);  // never retire a socket with an outstanding ACK
#endif
    update_socket_config(socket);
    fabric.close();
    const auto end = get_timestamp();
    const auto w = get_write_ptr(30);
    auto* p = reinterpret_cast<volatile uint32_t*>(w);
    p[0] = begin; p[1] = begin >> 32; p[2] = end; p[3] = end >> 32;
    p[4] = sent; p[5] = RAPIDTT_WIRE_TX; p[6] = live.link; p[7] = 0x75327772;
    noc_async_write(w, TensorAccessor(TensorAccessorArgs<0, 0>(), get_arg_val<uint32_t>(10), 64)
                    .get_noc_addr(live.link), 64);
    noc_async_write_barrier();
#endif
}
