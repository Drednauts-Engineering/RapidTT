#pragma once
// For a program on one core that asks the borrowed cores for matrices, or waits until they are there (v41_expert_fetch.hpp).
#include <cstddef>

#include "v41_expert_fetch.hpp"
#include "api/dataflow/dataflow_api.h"

namespace aside {
class Bringers {
    static constexpr uint64_t PATIENCE = 5ull*1350000000;       // clocks. They need 60 ms for all experts of a layer
    const uint32_t box, cores, line;            // the address of their Box, how many they are, 64 bytes of L1 here
    uint32_t place[CORES];                      // x | y << 16

    uint64_t at(uint32_t core, uint32_t offset) const { return get_noc_addr(place[core] & 0xffff, place[core] >> 16, box+offset); }
    volatile tt_l1_ptr uint32_t* words() const { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(line); }
    void look(uint32_t offset) const {          // the first core knows how far all of them are
        noc_async_read_one_packet(at(0, offset), line, 16);
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    static uint32_t clock() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

  public:
    // where(k): the place of borrowed core k
    template <class Where>
    Bringers(uint32_t box, uint32_t cores, uint32_t line, const Where& where) : box(box), cores(cores), line(line) {
        for (uint32_t k = 0; k < cores; ++k) place[k] = where(k);
    }

    uint32_t posted() const {
        look(offsetof(Box, posted));
        return words()[0];
    }

    // Until all records before this one are in their homes. False if one of them is not possible, or if nothing comes any more.
    bool wait(uint32_t end) const {
        uint64_t waited = 0;
        for (uint32_t last = clock(); waited < PATIENCE; ) {
            look(offsetof(Box, done));
            if (words()[CORES]) return false;   // refused
            bool all = true;
            for (uint32_t k = 0; k < cores; ++k) all = all && static_cast<int32_t>(words()[k]-end) >= 0;
            if (all) return true;
            const uint32_t now = clock();
            waited += now-last, last = now;
        }
        return false;
    }

    // So many records, from `from` on in the L1 of this core, become those from number `first` on. There has to be room for them.
    void post(uint32_t from, uint32_t first, uint32_t count) const {
        const uint32_t start = first%RECORDS, room = RECORDS-start, head = count < room ? count : room;
        for (uint32_t k = 0; k < cores; ++k) {
            noc_async_write(from, at(k, start*sizeof(Record)), head*sizeof(Record));
            if (head < count) noc_async_write(from+head*sizeof(Record), at(k, 0), (count-head)*sizeof(Record));
        }
        noc_async_write_barrier();              // they are there before the number of them is
        words()[0] = first+count;
        const uint32_t written = words()[0];    // and that is in L1 before the NoC reads it
        asm volatile("and x0, x0, %0" : : "r"(written) : "memory");
        for (uint32_t k = 0; k < cores; ++k) noc_async_write(line, at(k, offsetof(Box, posted)), 4);
        noc_async_write_barrier();
    }
};
}  // namespace aside
