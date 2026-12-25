// Only the local half of v41_direct_send. Time the real fetch beside the router on one card, without Ethernet or a wait for a receiver.
#include "api/dataflow/dataflow_api.h"
namespace {
inline uint32_t stamp() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
}
#include "v41_direct_wire.hpp"

void kernel_main() {
    constexpr uint32_t cb = 0;
    const uint32_t lane = get_arg_val<uint32_t>(0), count = get_arg_val<uint32_t>(1), pages = get_arg_val<uint32_t>(2);
    auto* marks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
#ifdef REQUEST_READER
    const direct::Place x = {2048, get_arg_val<uint32_t>(4), 2048};
    if (get_arg_val<uint32_t>(5)) direct::apart();
    marks[0] = stamp();
    for (uint32_t i = 0; i < count; ++i) {
        direct::fetch<REQUEST_SEATS>(cb, x, pages, lane);
        marks[1+i] = stamp();
    }
    if (get_arg_val<uint32_t>(5)) direct::usual();
#else
    // Check the first word of each piece before giving the reader its seat back.
    uint32_t check = 0;
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = lane; j < pages; j += direct::lanes*direct::together) {
            cb_wait_front(cb, direct::together);
            if (j == lane) marks[17+i] = stamp();          // first packet available to the sender
            const auto* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb));
            check += p[0];
            if (j+direct::lanes < pages) check += p[512];
            cb_pop_front(cb, direct::together);
        }
    }
    marks[16] = check;
#endif
}
