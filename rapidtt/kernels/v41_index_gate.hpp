#pragma once
#include "v41_settle.hpp"

// Does any row of this step rank records? If not, nobody looks at the queries of the index, and the programs that make them end at once. One decision per core,
// including idle cores and the peers of a multicast, from fresh controls:
//   several sequences   word 6 of every row is the end of the farthest one (executor.controls)
//   one sequence        its rows are one behind the other, so the last one has the most to look at. That holds for a parity comb, too (draft_tree.py: word 0 bounds
//                       the logical position of a row): its tail may be a leaf, with word 4 = hole (even, not zero) and its parent link = batch-1-hole. Word 4 is 0 in
//                       all other rows. Whatever else is in the rows, the queries are computed.
template <bool writer, class Ctrl>
inline bool index_query_live(const Ctrl& ctrl, uint32_t batch) {
    static_assert(RAPIDTT_INDEX_FIRST == 512 || RAPIDTT_INDEX_FIRST == 1025);
    if constexpr (writer) {
        cb_wait_front(8, 1);
        const uint32_t live = *reinterpret_cast<const volatile uint32_t*>(get_read_ptr(8));
        cb_pop_front(8, 1);
        return live;
    } else {
        cb_reserve_back(8, 1);
        cb_reserve_back(9, 1);
        const uint32_t addr = get_write_ptr(8);
        noc_async_read(ctrl.get_noc_addr(batch-1), addr, 64);
        noc_async_read_barrier();
        auto* last = reinterpret_cast<volatile uint32_t*>(addr);
        bool live;
        if (last[6]) {
            live = last[6] > RAPIDTT_INDEX_FIRST;
        } else {
            // Never turn a malformed tail into a fast-path decision.
            const bool tail = last[4] ? !(last[4] & 1) && last[4] < batch-1 && last[2] == batch-1-last[4]
                                      : last[2] == batch-1;
#if defined(RAPIDTT_SLOTS) && RAPIDTT_SLOTS > 1
            auto* first = reinterpret_cast<volatile uint32_t*>(get_write_ptr(9));
            noc_async_read(ctrl.get_noc_addr(0), get_write_ptr(9), 64);
            noc_async_read_barrier();
            live = last[0] >= RAPIDTT_INDEX_FIRST || last[0] < batch-1 ||
                   first[1] != last[1] || last[1] >= RAPIDTT_SLOTS ||
                   first[0] + (batch-1) != last[0] || !tail || last[3];
#else
            live = last[0] >= RAPIDTT_INDEX_FIRST || last[0] < batch-1 ||
                   last[1] || !tail || last[3];
#endif
        }
        last[0] = live;
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(9)) = live;
        settle(get_write_ptr(9));
        cb_push_back(8, 1);
        cb_push_back(9, 1);
        return live;
    }
}
