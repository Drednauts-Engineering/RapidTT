#pragma once
// When a kernel gets where: nn::mark(i) notes the clock of the core, if nn/launch.py has a table for it (Marks). Otherwise it is nothing.
// For the processors that move data, and for the three of the compute kernel: MARK is of all of them, PACK(...) and the like of one.
//
// A Span is the time between begin() and end(), all of these times together. mark(i, span) notes it as a clock so much later than mark(0).
#include <cstdint>

namespace nn {
#ifdef NN_MARKS
#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t processor = 0;
#elif defined(COMPILE_FOR_NCRISC)
constexpr uint32_t processor = 1;
#else
constexpr uint32_t processor = 2+COMPILE_FOR_TRISC;
#endif
inline uint32_t now() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
inline void mark(uint32_t i) { reinterpret_cast<volatile uint32_t*>(NN_MARKS)[16*processor+i] = now(); }
struct Span {
    uint32_t clocks = 0, since = 0;
    void begin() { since = now(); }
    void end() { clocks += now()-since; }
};
inline void mark(uint32_t i, const Span& s) {
    const auto marks = reinterpret_cast<volatile uint32_t*>(NN_MARKS)+16*processor;
    marks[i] = marks[0]+s.clocks;
}
#else
inline void mark(uint32_t) {}
struct Span {
    void begin() {}
    void end() {}
};
inline void mark(uint32_t, const Span&) {}
#endif
}  // namespace nn
