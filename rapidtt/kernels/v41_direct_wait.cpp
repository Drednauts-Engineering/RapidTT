// Waits until the pieces of some transfers of v41_direct_send.cpp are in the GDDR of this card. It runs on core (0, 0), alone or beside a program that
// leaves this core free. v41_expert_jobs.cpp waits for its routes itself. WAIT_MANY: for how many. WAIT_TELLS: the program beside it is there to use the time
// (v41_weight_prefetch_io.cpp). Semaphore 0 of all cores tells it that the wait is over.
#include "v41_direct_board.hpp"
#ifdef WAIT_TELLS
#include "mcast.hpp"  // one: core (0, 0)
#endif

void kernel_main() {
    enum : uint32_t { BOARD, RECORDS, LIMIT, FIRST };               // arguments. From first on: the kinds
    const auto arg = [](uint32_t i) { return get_arg_val<uint32_t>(i); };
    for (uint32_t i = 0; i < WAIT_MANY && board::arrived(arg(BOARD), arg(RECORDS), arg(LIMIT), arg(FIRST+i)); ++i) {}
#ifdef WAIT_TELLS
    constexpr uint32_t wide = WAIT_TELLS & 0xff, high = WAIT_TELLS >> 8;
    const uint32_t flag = get_semaphore(0);
    *board::words(flag) = 1;
    const uint32_t settled = *board::words(flag);
    asm volatile("and x0, x0, %0" : : "r"(settled) : "memory");
    const auto a = get_virtual_coord_from_worker_logical_coord(0, 0), b = get_virtual_coord_from_worker_logical_coord(wide-1, high-1);
    mcast::flag(flag, noc_index == 0 ? get_noc_multicast_addr(a.x, a.y, b.x, b.y, flag) : get_noc_multicast_addr(b.x, b.y, a.x, a.y, flag), wide*high-1);
    noc_async_write_barrier();
#endif
}
