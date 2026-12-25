#pragma once
#include <stdint.h>

// Partition a flat sequence of (job, 32-column stripe) pairs round-robin.
// The compute core and both data movers must walk the identical sequence.
template<uint32_t workers, uint32_t stripes>
struct StripeSchedule {
    uint32_t pos;
    inline uint32_t next() {
        const uint32_t first = pos;
        pos += workers - stripes % workers;
        if (pos >= workers) pos -= workers;
        return first;
    }
};

#if defined(RAPIDTT_WORKERS) && RAPIDTT_WORKERS
using StripeCursor = StripeSchedule<RAPIDTT_WORKERS,RAPIDTT_STRIPES>;
#endif
