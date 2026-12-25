#pragma once
// Where the cores of the router and of the experts (nn/moe.py) stand, when they are fewer than those of the card: in all rows and columns of
// the grid. Side by side they would wait for each other's weights. On NoC 1 what comes from the GDDR first goes along the columns of its
// doors, and then along the row of the core that reads: nine cores of one row have one link, and those of four rows have two.
//
// Number i is the core in column i % NN_WIDE and in row i % high. These two have no common divisor, so every core has a number of its own.
// Something else can have the rows of the grid above NN_TOP.
#ifndef NN_TOP
#define NN_TOP 0
#endif
namespace spread {
constexpr uint32_t top = NN_TOP, high = NN_ALL/NN_WIDE-top;             // rows of cores
constexpr uint32_t core(uint32_t number) { return NN_WIDE*(top+number % high)+number % NN_WIDE; }  // as nn_io.hpp counts them

// Leaves 1 when it is divided by a, and nothing when it is divided by b.
constexpr uint32_t one(uint32_t a, uint32_t b) {
    uint32_t n = b;
    while (n % a != 1) n += b;
    return n;
}
inline uint32_t number() {                              // of this core
    constexpr uint32_t x = one(NN_WIDE, high), y = one(high, NN_WIDE);
    return (x*get_absolute_logical_x()+y*(get_absolute_logical_y()-top)) % (NN_WIDE*high);
}
}  // namespace spread
