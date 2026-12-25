#pragma once
// How many clocks each thread of a compute kernel spends on each kind of its work, if nn/launch.py has a table for marks (nn_mark.hpp): they stand
// behind the marks 0 to 3 of the thread, for each kind the clocks and how much work that was. Otherwise it is nothing.
//
//     nn::Clocks clocks;
//     ... clocks.to(1);                  what was done since the last time was of kind 1
//     clocks.end();
#include "nn_mark.hpp"
namespace nn {
struct Clocks {
    static constexpr uint32_t kinds = 6;
#ifdef NN_MARKS
    uint32_t sum[2*kinds] = {}, last = now();
    static uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
    void to(uint32_t kind, uint32_t many = 1) {
        const uint32_t x = now();
        sum[2*kind] += x-last;
        sum[2*kind+1] += many;
        last = x;
    }
    void end() const {
        for (uint32_t i = 0; i < 2*kinds; ++i) reinterpret_cast<volatile uint32_t*>(NN_MARKS)[16*processor+4+i] = sum[i];
    }
#else
    void to(uint32_t, uint32_t = 1) {}
    void end() const {}
#endif
};
}  // namespace nn
