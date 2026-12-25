#pragma once
// Who leaves a replaceable home when another expert needs one (v41_expert_jobs.cpp): the one whose uses count least. A use counts less with every
// step behind it, a factor of .93, so an expert that comes back every few steps stays longer than one that came once, in the last step.
//
// The logarithm of such a sum falls by RATE with every step, for all experts alike. So the logarithm plus RATE times the number of the step stays as
// it is until the next use. This is the key of an expert: nobody touches those that are not used, and of two experts the one with the lower key
// counts less. Its uses go on to count when it has left.
#include <cstdint>

namespace score {
constexpr uint32_t UNIT = 128, RATE = 13;               // UNIT for a factor of two
constexpr uint32_t MASK = (1u << 25)-1;                 // a key has 25 bits and goes round, in 2.5 million steps. 0: nobody has used this expert yet
constexpr uint32_t ROOM = 4*UNIT;                       // no sum is so much more than a use in this step
constexpr int32_t LEAST = -8*int32_t(UNIT), STEP = 2;   // sums that count: from 1/256 of a use on
constexpr int32_t ENTRIES = (int32_t(ROOM)-LEAST)/STEP;

struct Table {                                          // log2(1+2**x)
    uint16_t of[ENTRIES+1] = {};
    constexpr Table() {
        for (int32_t i = 0; i <= ENTRIES; ++i)
            of[i] = static_cast<uint16_t>(UNIT*__builtin_log2(1+__builtin_exp2(double(LEAST+i*STEP)/UNIT))+.5);
    }
};
inline constexpr Table table;

// The key of an expert that is used in this step.
inline uint32_t used(uint32_t key, uint32_t step) {
    const uint32_t now = step*RATE;
    const int32_t before = static_cast<int32_t>((key-now) << 7) >> 7;
    const bool counts = key && before >= LEAST && before <= int32_t(ROOM);      // more has gone round: it was long ago
    const uint32_t next = (now+(counts ? table.of[(before-LEAST)/STEP] : 0)) & MASK;
    return next ? next : 1;
}

// The one with the highest leaves.
inline uint32_t age(uint32_t key, uint32_t step) {
    return key ? (step*RATE+ROOM-key) & MASK : MASK;
}
}  // namespace score
