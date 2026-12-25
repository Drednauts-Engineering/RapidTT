#pragma once
#include <stdint.h>
// Each task is a K interval of one 32-column stripe, in 256-column
// pages. A helper transfers a prefix accumulator, never a second sum.
namespace shared_pool {
struct Task {
    uint32_t op, stripe, start, pages, target;
    bool send() const {return target<110;}
};
// Of Gate and Up: helpers are the workers behind the 72 that have a stripe of each. They begin Up.
template<bool gate, uint32_t helpers> struct Table {
    static constexpr uint32_t single=144-helpers;       // from this one on a helper begins one stripe, and more of it, instead of two
    static constexpr uint32_t pitch=gate?21:9;          // pages from one stripe to the next one
    static constexpr uint32_t cut(uint32_t s) {return s>=72-helpers && s<helpers ? 16 : 12;}
    static constexpr uint32_t tasks(uint32_t w) {
        if constexpr (gate) return w>=single?1:2;
        else return w<100?2:1;
    }
    static constexpr Task task(uint32_t w,uint32_t i) {
        if constexpr (gate) {
            if (w<72) {
                if (!i) return {0,w,0,20,110};       // Gate to DST[0]
                return {1,w,cut(w),20-cut(w),110};  // resume Up in DST[1]
            }
            const uint32_t s=w-72+helpers*i;
            return {1,s,0,cut(s),s};
        } else {
            if (w<50 && !i) return {2,110+w,0,5,50+w};
            if (w>=50 && w<100 && i) return {2,60+w,5,4,110};
            return {2,w,0,9,110};
        }
    }
};
#ifdef POOL_GU
constexpr bool gate=POOL_GU;
constexpr uint32_t xt=gate?160:72, chunk=gate?4:1;
constexpr uint32_t ready=gate?18016:18032, prefix=19456;
#ifdef SHARED_CORNER                        // the last worker has another program
constexpr uint32_t helpers=37;
#else
constexpr uint32_t helpers=38;
#endif
using Own=Table<gate,helpers>;
constexpr uint32_t single=Own::single;
constexpr uint32_t tasks(uint32_t w) {return Own::tasks(w);}
constexpr Task task(uint32_t w,uint32_t i) {return Own::task(w,i);}
#endif
} // shared_pool
