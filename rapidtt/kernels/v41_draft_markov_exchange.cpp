// Scanners give this core the best three of each window. Exchange just the best three of this card with the card facing it;
// the two lists then go together to the ordinary Markov chooser for this whole part of the vocabulary.
#include "v41_direct_wire.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "v41_draft_markov_best.hpp"
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif

void kernel_main() {
    using namespace tt::tt_fabric;
    std::size_t arg = 0;
    auto router = WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
    auto* header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(1));
    fabric_set_unicast_route(header, get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4));
    // The direct-wire board is zeroed once, has the same address on every card and is otherwise unused on this core.
    // A peer can get one window-set ahead, even across program boundaries. It cannot send i+2 before we have
    // sent i+1, hence consumed i. Alternate two inboxes, retaining the phase between calls (also for a one-step chain).
    const uint32_t board = get_arg_val<uint32_t>(5);
    auto* phase = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(board);
    const uint32_t flag = get_arg_val<uint32_t>(6) + 480, mid = get_arg_val<uint32_t>(7);
    auto* scan = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag);
    const uint32_t tx = get_arg_val<uint32_t>(8), ty = get_arg_val<uint32_t>(9);
    const auto peer = get_virtual_coord_from_worker_logical_coord(get_absolute_logical_x(), get_absolute_logical_y());
    const uint32_t pair = get_write_ptr(0);
    router.open();
    for (uint32_t step = 0; step < MARKOV_PERSISTENT_STEPS; ++step) {
        noc_semaphore_wait(scan, MARKOV_SYNC_PARTS);
        noc_semaphore_set(scan, 0);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        auto* p = reinterpret_cast<uint32_t*>(pair);
        markov_best<MARKOV_SYNC_PARTS>(reinterpret_cast<const uint32_t*>(mid), p[0], p[1], p[2], p[3], p[4], p[5]);
        const uint32_t slot = board + 64 + 64 * *phase;
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot + 32);
        direct::post(router, header, pair, 32, get_noc_addr(peer.x, peer.y, slot, edm_to_local_chip_noc), 0,
                     get_noc_addr(peer.x, peer.y, slot + 32, edm_to_local_chip_noc));
        noc_semaphore_wait(ready, 1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        for (uint32_t i = 0; i < 6; ++i) p[8 + i] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slot)[i];
        noc_semaphore_set(ready, 0);
        *phase = *phase ^ 1;
        noc_async_write_one_packet(pair, get_noc_addr(tx, ty, mid), 64);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(tx, ty, flag), 2);
        noc_async_atomic_barrier();
    }
    router.close();
}
