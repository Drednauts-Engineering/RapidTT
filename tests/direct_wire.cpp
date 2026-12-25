// How fast kernels/v41_direct_wire.hpp is, and whether its pages are there when the flag says so (tests/test_v41_direct_wire.py). Nothing else uses it.
#include "nn_io.hpp"
#include "v41_direct_wire.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {
enum : uint32_t { EXCHANGE, AREA, SOURCE, TARGET, PAGES, ROUNDS, NUMBER, BUSY, BIG };       // common arguments. BUSY: a bit for each card with a load
enum : uint32_t { FLAG = 0, GO = 4, BESIDE = 8, STOP = 12, DONE = 16, CLOSED = 20, CURSOR = 24, OUT = 32, WAY = 48 };
// words of the area. WAY: for each way the chip there and its mesh, and the channel of each lane
constexpr uint32_t seats = NN_SEATS, cb = 0, scratch = 1;
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
inline nn::word* area(uint32_t i) { return nn::words(common(AREA))+i; }
inline uint32_t card() { return *nn::words(common(EXCHANGE)); }
inline uint32_t stamp(uint32_t round, uint32_t i) { return round ^ i << 24; }
constexpr uint32_t page = 2048, stride = NN_WRITES ? 2*page : page;       // of the pages of TARGET: a load writes the halves that no transfer needs
constexpr uint32_t marks[] = {0, 101, 202, 307, 511};           // words of a page that a round changes: of all four streams of L1
}

#if NN_KIND == 0
// The pages of every round.
void kernel_main() {
    if (card() != NN_A && card() != NN_B) return;
    const uint32_t lane = nn::me() == NN_LANE1, before = *area(DONE), pages = common(PAGES), rounds = common(ROUNDS);
    if (NN_ONCE && card() == NN_B) return;
    if (NN_ANSWER && card() == NN_B) return;                    // it answers with a flag
    for (uint32_t r = 1; r <= rounds && lane < pages; ++r) {
        nn::until(area(GO), before+r);
        direct::fetch<seats>(cb, {page, common(SOURCE), page}, pages, lane);
    }
}

#elif NN_KIND == 1
// Card A sends its pages to B, B sends its own back when it has them, and so on. Every round has all that a program would have: the connection
// to the router, the first read, the last answer.
namespace {
void once(uint32_t pages, uint32_t lane, uint32_t round, volatile tt_l1_ptr PACKET_HEADER_TYPE* header, bool answer) {
    const auto way = area(WAY+4*NN_WAY);
    const uint32_t channel = way[2+lane];
    const auto table = reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(FABRIC_CONNECTIONS_BASE);
    const auto& to = table->read_only[channel];
    tt::tt_fabric::WorkerToFabricEdmSender router;
    router.init(true, to.edm_noc_x, to.edm_noc_y, to.edm_buffer_base_addr, to.num_buffers_per_channel, to.edm_connection_handshake_addr,
                to.edm_worker_location_info_addr, to.buffer_size_bytes, to.buffer_index_semaphore_id,
                reinterpret_cast<volatile uint32_t*>(&table->read_write[channel].worker_flow_control_semaphore),
                reinterpret_cast<volatile uint32_t*>(area(CLOSED)), reinterpret_cast<uint32_t>(area(CURSOR)),
                to.worker_free_slots_stream_id, StreamId{0xffffffff});
    router.open();
    fabric_set_unicast_route(header, way[0], way[1]);
    const uint64_t flag = nn::at(nn::me(), reinterpret_cast<uint32_t>(area(FLAG)));
    if (answer) {
        direct::raise(router, header, flag);
        router.close();
        return;
    }
#if NN_CHECK
    // The pages differ from round to round: an old one does not pass for a new one.
    struct Stamped {
        tt::tt_fabric::WorkerToFabricEdmSender& router;
        uint32_t lane, round, n = 0;
        void wait_for_empty_write_slot() { router.wait_for_empty_write_slot(); }
        void send_payload_flush_blocking_from_address(uint32_t from, uint32_t bytes) { router.send_payload_flush_blocking_from_address(from, bytes); }
        void send_current_slot_non_blocking(uint32_t from, uint32_t bytes, uint32_t header) {
            for (uint32_t k = 0; k < bytes/page; ++k)
                for (const uint32_t m : marks) nn::words(from+k*page)[m] = stamp(round, lane+direct::lanes*(direct::together*n+k));
            while (nn::words(from+bytes)[-1] != stamp(round, lane+direct::lanes*(direct::together*n+bytes/page-1))) {}
            ++n;
            router.send_current_slot_non_blocking(from, bytes, header);
        }
    } stamped{router, lane, round};
    direct::send(stamped, header, cb, {page, common(TARGET), stride}, pages, lane, flag);
#else
    direct::send(router, header, cb, {page, common(TARGET), stride}, pages, lane, flag);
#endif
    router.close();
}

uint32_t wrong(uint32_t pages, uint32_t lane, uint32_t round) {
    uint32_t n = 0;
    if constexpr (NN_CHECK) {
        const uint32_t room = get_write_ptr(scratch);
        direct::Pieces target({page, common(TARGET), stride}, lane);
        for (uint32_t i = lane; i < pages; i += direct::lanes) {
            noc_async_read_one_packet(target.next(noc_index), room, page);
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (const uint32_t m : marks) n += nn::words(room)[m] != stamp(round, i);
        }
    }
    return n;
}
}

void kernel_main() {
    const uint32_t lane = nn::me() == NN_LANE1, before = *area(DONE), pages = common(PAGES), rounds = common(ROUNDS);
    const bool a = card() == NN_A, b = card() == NN_B;
    if ((a || b) && lane < pages) {
        volatile tt_l1_ptr PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();
        uint64_t gone = 0, back = 0;
        uint32_t slowest = 0, errors = 0;
        for (uint32_t r = before+1; r <= before+rounds; ++r) {
            if (b && !NN_BOTH) {
                nn::until(area(FLAG), r);
                errors += wrong(pages, lane, r);
                if (NN_ONCE) continue;
            }
            if (pages > 1) {                                    // both lanes begin together, as the cores of a program do
                nn::raise(lane ? NN_LANE0 : NN_LANE1, reinterpret_cast<uint32_t>(area(BESIDE)));
                nn::until(area(BESIDE), r);
            }
            const uint32_t start = nn::clock();
            *area(GO) = r;
            once(pages, lane, r, header, NN_ANSWER && b);
            const uint32_t sent = nn::clock();
            if ((a && !NN_ONCE) || (b && NN_BOTH)) {
                nn::until(area(FLAG), r);
                const uint32_t end = nn::clock();
                if (!NN_ANSWER) errors += wrong(pages, lane, r);
                back += end-start;
                if (end-start > slowest) slowest = end-start;
            }
            gone += sent-start;
        }
        if (pages == 1 || (b && NN_ONCE)) *area(BESIDE) = before+rounds;      // nobody has raised it
        const auto out = area(OUT);
        out[0] = gone, out[1] = gone >> 32, out[2] = back, out[3] = back >> 32, out[4] = slowest, out[5] = errors, out[6] = *area(FLAG)-before;
        *area(DONE) = before+rounds;
        if (a && NN_ONCE) *area(FLAG) = before+rounds;          // only B has got something
        if (b && NN_ONCE) *area(GO) = before+rounds;
    }
    if constexpr (NN_LOAD) {
        if (!lane)
            for (uint32_t i = 0; i < NN_LOAD; ++i)
                if (i != NN_LANE0 && i != NN_LANE1) noc_inline_dw_write(nn::at(i, reinterpret_cast<uint32_t>(area(STOP))), common(NUMBER));
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}

#else
// The other cores use the GDDR as fast as it goes, each processor on its NoC and through its doors, until the transfers are over: they read a buffer of
// their own, or write between the pages that come from the other card, into the same rows of the memory.
void kernel_main() {
    if (!(common(BUSY) >> card() & 1)) return;
    constexpr uint32_t bytes = 8192, flying = 4;
    const uint32_t room = get_write_ptr(2+noc_index), number = common(NUMBER);
    uint32_t seed = 2654435761u*(2*nn::me()+noc_index+1), n = 0;
#if NN_WRITES
    for (uint32_t i = 0; i < bytes/4; ++i) nn::words(room)[i] = NN_WRITES;
    for (const uint32_t pages = common(PAGES); *area(STOP) != number; ++n) {
        seed = 1664525u*seed+1013904223u;
        const uint32_t size = 64 << (seed >> 4)%6, at = (seed >> 24)*64 & (page-size);
        noc_async_write(room, nn::page(common(TARGET), stride, (seed >> 8)%pages, page+at), size);
        if (n%8 == 7) noc_async_write_barrier();
        invalidate_l1_cache();
    }
    noc_async_write_barrier();
#else
    for (const uint32_t big = common(BIG); *area(STOP) != number; ++n) {
        noc_async_read_set_trid(n%flying+1);
        noc_async_read_barrier_with_trid(n%flying+1);
        seed = 1664525u*seed+1013904223u;
        noc_async_read_one_packet(nn::page(big, bytes, (seed >> 8)%NN_BIG), room+n%flying*bytes, bytes);
        invalidate_l1_cache();
    }
    for (uint32_t t = 1; t <= flying; ++t) noc_async_read_barrier_with_trid(t);
    noc_async_read_set_trid(0);
#endif
    area(OUT)[8+noc_index] = n;
}
#endif
