// One lane of the transfers into the memory of other cards (v41_direct_wire.hpp) that leave by the same links. Two cores run it, alone or beside a program that
// leaves these cores free. One processor of a core reads the pieces, the other one sends them.
#include "v41_direct_wire.hpp"
#include "v41_direct_board.hpp"
#if !RAPIDTT_WIRE_READER
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
static_assert(sizeof(PACKET_HEADER_TYPE) <= 128);
#endif

namespace {
// WAITER: the core of each card that waits. AWAY: do these links go to the other host? SEND_BESIDE and SEND_AWAY transfers leave by the ones and the
// others. FABRIC: three words for the router, and then for each transfer:
enum : uint32_t { LANE, WAITER_X, WAITER_Y, BOARD, RECORDS, LIMIT, AWAY, FABRIC, FIRST = FABRIC+3 };
enum : uint32_t {
    PIECE, PIECES, FROM, FROM_PAGE, FROM_EACH, FROM_FIRST, FROM_ROW,
    TO, TO_PAGE, TO_EACH, TO_FIRST, TO_ROW,                     // TO: an address, or 0: that of kind KIND in the list of card CARD of the other host
    KIND, CARD, CHIP, MESH,
    AFTER,                                                      // so many cores of the program beside this one make the pieces, and each tells board::ready when its own are there
    WORDS
};
constexpr uint32_t cb = 0, headers = 1, seats = RAPIDTT_WIRE_SEATS;
inline uint32_t arg(uint32_t i) { return get_arg_val<uint32_t>(i); }

#if !RAPIDTT_WIRE_READER
uint64_t waiter(uint32_t word) { return get_noc_addr(arg(WAITER_X), arg(WAITER_Y), arg(BOARD)+4*word); }

// The place of the pieces of a kind on a card of the other host. 0: there is no list for this step, or it is the list of other transfers.
uint32_t look_up(uint32_t kind, uint32_t card) {
    board::word* const word = board::words(arg(BOARD));
    const auto come = [&] { return word[board::COME+card] == word[board::BEGUN]; };
    const uint32_t waited = board::until(come, arg(LIMIT)), list = board::LIST+card*board::LISTED;
    const bool there = come();
    if (there && word[list] == word[board::EXPECTED+card]) return word[list+1+kind];
    board::fault(arg(BOARD), arg(RECORDS), 1+arg(LANE), there ? board::OTHER_LIST : board::NO_LIST, kind, arg(LANE), word[board::COME+card],
                 word[board::BEGUN], waited, card);
    noc_inline_dw_write(waiter(board::RECORD), board::NO_LIST);
    noc_async_write_barrier();
    return 0;
}
#endif
}

void kernel_main() {
    const uint32_t lane = arg(LANE), many = arg(AWAY) ? SEND_AWAY : SEND_BESIDE;
#if RAPIDTT_WIRE_READER
#ifdef SEND_REQUEST
    direct::apart();   // Beside the router, its weights hold channel 1 for most of the launch (tests/test_v41_expert_input_reads.py).
#endif
    board::word* const word = board::words(arg(BOARD));
    for (uint32_t i = 0, t = FIRST; i < many; ++i, t += WORDS) {
        if (const uint32_t makers = arg(t+AFTER)) {
            do invalidate_l1_cache(); while (word[board::READY]-word[board::TAKEN] < makers);
            word[board::TAKEN] = word[board::TAKEN]+makers;
        }
        direct::fetch<seats>(cb, {arg(t+PIECE), arg(t+FROM), arg(t+FROM_PAGE), arg(t+FROM_EACH), arg(t+FROM_FIRST), arg(t+FROM_ROW)}, arg(t+PIECES), lane);
    }
#ifdef SEND_REQUEST
    direct::usual();
#endif
#else
    std::size_t next = FABRIC;
    auto router = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(next);
    auto* const header = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(headers));
    noc_async_read(waiter(board::RECORD), arg(BOARD)+4*board::RECORD, 16);          // has this card a fault?
    router.open();
    noc_async_read_barrier();
    invalidate_l1_cache();
    for (uint32_t i = 0, t = FIRST; i < many; ++i, t += WORDS) {
        const uint32_t pieces = arg(t+PIECES), kind = arg(t+KIND);
        const uint64_t flag = waiter(board::THERE+kind*board::LANES+lane);
        fabric_set_unicast_route(header, arg(t+CHIP), arg(t+MESH));
        uint32_t to = 0;
        if (!board::words(arg(BOARD))[board::RECORD]) to = arg(t+TO) ? arg(t+TO) : look_up(kind, arg(t+CARD));
        if (to) {
            direct::send(router, header, cb, {arg(t+PIECE), to, arg(t+TO_PAGE), arg(t+TO_EACH), arg(t+TO_FIRST), arg(t+TO_ROW)}, pieces, lane, flag);
        } else {
            for (uint32_t n = direct::packets(pieces, lane); n; --n) {
                cb_wait_front(cb, direct::together);
                cb_pop_front(cb, direct::together);
            }
            direct::raise(router, header, flag, board::MARK);
        }
        noc_async_writes_flushed();                                                 // the header has left for the router
    }
    router.close();
#endif
}
