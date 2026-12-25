#pragma once
#include "internal/firmware_common.h"
// Every page fits one worker. Codes are internal to the pre-capture allocator,
// never passed through a GDDR TensorAccessor or included in the trace cache key.
template<uint32_t pitch>
inline uint64_t hot_page(uint32_t code, uint32_t page=0) {
    const uint32_t slot = (code>>21)+page;
    const uint32_t worker = slot%110;
    const auto c = get_virtual_coord_from_worker_logical_coord(worker%11,worker/11);
    return get_noc_addr(c.x,c.y,(code&0x1fffffu)+(slot/110)*pitch);
}
