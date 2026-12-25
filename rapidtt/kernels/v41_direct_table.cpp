// The first program of a step on a card, if the hosts have transfers with each other: tells the cards of the other host where the pieces from there belong
// in this step, and begins the step. Both cores that send to the other host run it, each for the cores of its lane there (v41_direct_board.hpp).
#include "v41_direct_board.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

namespace {
// PAGE: in the GDDR of this card, direct_wire.py has what is in it. CARD: this one. Behind FABRIC: how many cards, and the chip and the mesh of each.
enum : uint32_t { PAGE, BYTES, BOARD, CARD, PEER_X, PEER_Y, FABRIC };
constexpr uint32_t cb = 0, headers = 1;
inline uint32_t arg(uint32_t i) { return get_arg_val<uint32_t>(i); }
}

void kernel_main() {
    board::word* const word = board::words(arg(BOARD));
    const uint32_t room = get_write_ptr(cb), bytes = arg(BYTES), card = arg(CARD);
    noc_async_read(get_noc_addr_from_bank_id<true>(0, arg(PAGE)), room, bytes);
    std::size_t next = FABRIC;
    auto router = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(next);
    auto* const header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(headers));
    router.open();
    const uint32_t cards = arg(next);
    const uint64_t list = get_noc_addr(arg(PEER_X), arg(PEER_Y), arg(BOARD)+4*(board::LIST+card*board::LISTED));
    const uint64_t come = get_noc_addr(arg(PEER_X), arg(PEER_Y), arg(BOARD)+4*(board::COME+card));
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0; i < board::CARDS; ++i) word[board::EXPECTED+i] = board::words(room)[1+board::KINDS+i];
    word[board::BEGUN] = word[board::BEGUN]+1;
    for (uint32_t i = 0; i < cards; ++i) {
        fabric_set_unicast_route(header, arg(next+1+2*i), arg(next+2+2*i));
        header->to_noc_fused_unicast_write_atomic_inc(tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader(list, come, 1, true), bytes);
        router.wait_for_empty_write_slot();
        router.send_current_slot_non_blocking(room, bytes, reinterpret_cast<uint32_t>(header));
        noc_async_writes_flushed();
    }
    router.close();
}
