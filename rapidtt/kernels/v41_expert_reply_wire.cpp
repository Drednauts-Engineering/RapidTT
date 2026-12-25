// The rows of a leaf's experts, into the packet on the hub (expert_fold.py), straight into its GDDR (v41_direct_wire.hpp). First the maps, which say what is
// where. Then the rows of the shared expert, if this card has computed it for the owner of the layer, and those of its own experts, each for one token
// and route slot. Rows that are not there do not go, for the maps say so.
//
// Two cores run it, one for each link, and each has every other page of 2 KiB. One processor reads them, many at a time: beside Down a read of the GDDR
// can take 15 us. The other one puts two of them into a packet. Down runs in the same launch. Every one of its workers adds one to a count when its rows of
// the first half of the jobs are in the GDDR, and to another one behind the second half. RAPIDTT_WIRE_DRAINED: it has ended before.
#include "v41_direct_wire.hpp"
#include "v41_direct_board.hpp"
#if !RAPIDTT_WIRE_READER
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
static_assert(sizeof(PACKET_HEADER_TYPE) <= 128);
#endif

namespace expert_fold {
// WAITER: the core of each card that waits. FABRIC: three words for the router. PACKET, MAPS, SHARED: buffers of this card. COUNTS: of Down, in L1, 16 bytes
// apart. TO: the packet of the hub. KIND, CHIP, MESH: as in v41_direct_send.cpp
enum : uint32_t { LANE, WAITER_X, WAITER_Y, BOARD, FABRIC, PACKET = FABRIC+3, MAPS, SHARED, BATCH, COUNTS, TO, KIND, CHIP, MESH };
constexpr uint32_t pitch = 2048, owner = RAPIDTT_COMBINE_OWNER, slots = 6, workers = 108;
constexpr uint32_t cb = 0, headers = 1, maps = 2, seats = MIRROR_SEATS, together = direct::together;
constexpr uint32_t pieces = 20480/pitch, each = pieces/direct::lanes;           // of a row, and those of them that a lane has
inline uint32_t arg(uint32_t i) { return get_arg_val<uint32_t>(i); }

// The pages of a lane behind the maps, in the order in which they go.
class Live {
    uint8_t rows[16*(slots+1)];                     // (slots+owner)*token+slot of every row
    const uint32_t lane;

public:
    uint32_t end[3];                                // of the pages of the shared expert, of the first half of the jobs, of the second one

    Live(uint32_t at, uint32_t batch, uint32_t lane) : lane(lane) {
        const auto* map = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(at);
        const uint32_t none = slots*batch;
        uint32_t all = 0, n = 0;
        for (uint32_t r = 0; r < batch; ++r)
            for (uint32_t s = 0; s < slots; ++s) all += map[16*r+s] < none;
        for (uint32_t r = 0; owner && r < batch; ++r) rows[n++] = (slots+owner)*r+slots;
        end[0] = n*each;
        for (uint32_t half = 0; half < 2; ++half) {
            for (uint32_t r = 0; r < batch; ++r)
                for (uint32_t s = 0; s < slots; ++s) {
                    const uint32_t index = map[16*r+s];
                    if (index < none && (index >= (all+1)/2) == half) rows[n++] = (slots+owner)*r+s;
                }
            end[1+half] = n*each;
        }
    }
    uint32_t row(uint32_t i) const { return rows[i/each]; }
    uint32_t piece(uint32_t i) const { return lane+i%each*direct::lanes; }
    uint32_t page(uint32_t i) const { return 1+pieces*row(i)+piece(i); }
};

// The NoC address of a byte in a page of an interleaved buffer.
inline uint64_t at(uint32_t buffer, uint32_t size, uint32_t page, uint32_t first, uint8_t noc) {
    return get_noc_addr_from_bank_id<true>(page%NUM_DRAM_BANKS, buffer+page/NUM_DRAM_BANKS*size+first, noc);
}
}  // namespace expert_fold

void kernel_main() {
    using namespace expert_fold;
    const uint32_t lane = arg(LANE), batch = arg(BATCH);
#if RAPIDTT_WIRE_READER
    cb_reserve_back(maps, 1);
    const uint32_t first = get_write_ptr(maps);
    for (uint32_t r = 0; r < batch; ++r) noc_async_read_one_packet(at(arg(MAPS), 64, r, 0, noc_index), first+64*r, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const Live live(first, batch, lane);
    cb_push_back(maps, 1);

    const auto source = [&](uint32_t i) {
        const uint32_t row = live.row(i);
        if (owner && row%(slots+owner) == slots) return at(arg(SHARED), pieces*pitch, row/(slots+owner), live.piece(i)*pitch, noc_index);
        return at(arg(PACKET), pitch, live.page(i), 0, noc_index);
    };
    const uint32_t pages = live.end[2], all = (pages+together-1)/together, limit = get_local_cb_interface(cb).fifo_limit;
#ifdef RAPIDTT_WIRE_DRAINED
    uint32_t halves = 2;                            // that Down has done
#else
    uint32_t halves = 0;
#endif
    direct::apart();
    uint32_t room = get_write_ptr(cb);
    for (uint32_t there = 0, asked = 0; there < all || halves < 2;) {
        if (halves < 2) {
            auto* const count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arg(COUNTS)+16*halves);
            invalidate_l1_cache();
            if (*count == workers) {
                *count = 0;
                ++halves;
            }
        }
        const uint32_t begin = asked*together, end = begin+together < pages ? begin+together : pages;
        if (asked < all && asked < there+seats && end <= live.end[halves]) {
            cb_reserve_back(cb, together*(asked-there+1));
            noc_async_read_set_trid(asked%seats+1);
            for (uint32_t i = begin; i < end; ++i) noc_async_read_one_packet(source(i), room+(i-begin)*pitch, pitch);
            room += together*pitch;
            if (room == limit) room -= seats*together*pitch;
            ++asked;
        }
        // A read that the NoC has not taken yet is not among those on their way.
        if (there < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, there%seats+1)) {
            cb_push_back(cb, together);
            ++there;
        }
    }
    noc_async_read_set_trid(0);
    direct::usual();
#else
    std::size_t next = FABRIC;
    auto router = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(next);
    auto* const header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(headers));
    const uint64_t waiter = get_noc_addr(arg(WAITER_X), arg(WAITER_Y), arg(BOARD));
    noc_async_read(waiter+4*board::RECORD, arg(BOARD)+4*board::RECORD, 16);         // has this card a fault?
    router.open();
    noc_async_read_barrier();
    cb_wait_front(maps, 1);
    invalidate_l1_cache();
    const Live live(get_read_ptr(maps), batch, lane);
    const bool well = !board::words(arg(BOARD))[board::RECORD];
    const uint64_t flag = waiter+4*(board::THERE+arg(KIND)*board::LANES+lane);
    const uint32_t pages = live.end[2];
    const auto place = [&](uint32_t page) { return at(arg(TO), pitch, page, 0, tt::tt_fabric::edm_to_local_chip_noc); };
    fabric_set_unicast_route(header, arg(CHIP), arg(MESH));
    if (well && !lane) direct::post(router, header, get_read_ptr(maps), pitch, place(0), 0, pages ? 0 : flag);
    for (uint32_t i = 0; i < pages; i += together) {
        cb_wait_front(cb, together);
        if (well) direct::post(router, header, get_read_ptr(cb), pitch, place(live.page(i)), i+1 < pages ? place(live.page(i+1)) : 0, i+together < pages ? 0 : flag);
        cb_pop_front(cb, together);
    }
    if (!well || (!pages && lane)) direct::raise(router, header, flag, well ? 1 : board::MARK);
    cb_pop_front(maps, 1);
    noc_async_writes_flushed();                                                     // the header has left for the router
    router.close();
#endif
}
