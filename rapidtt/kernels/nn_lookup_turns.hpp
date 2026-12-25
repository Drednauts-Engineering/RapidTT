#pragma once
#include "nn_io.hpp"
#include "nn_lookup.hpp"

// cos and sin for some rows, from the table in GDDR that has them for every number.
//
// The number of a row is its position. If a text can have images (NN_TURNS), a row has three numbers, its time, row and column
// (nn/turns.py). They take turns: pair i of the values that turn goes by number i%3, up to the end of its section. In the text itself the
// three are the same.
namespace lookup {
constexpr uint32_t angle = 128;                             // bytes of a number: 32 cos and 32 sin in BF16

struct Turn { uint32_t time, row, column; };
inline Turn turn_of(uint32_t number) { return {number, number, number}; }

// A chunk with images has the numbers of its rows in GDDR, [3, rows] words. These are those of 32 rows, `block`. room: numbers_room bytes
constexpr uint32_t numbers_room = 3*128;
inline void take_numbers(uint32_t tensor, uint32_t block, uint32_t room) {
    for (uint32_t i = 0; i < 3; ++i) noc_async_read(nn::page(tensor, 128, i, 128*block), room+128*i, 128);
    noc_async_read_barrier();
}
inline Turn turn_in(uint32_t room, uint32_t r) {
    const auto numbers = nn::words(room);
    return {numbers[r], numbers[32+r], numbers[64+r]};
}

// of(i): the Turn of row i of n. place(i, h): where 16 values of it go, the first and the second half of cos, and those of sin. room: for
// as many numbers as there are rows, and for two at least
template <typename Of, typename Place> inline void place_turns(uint32_t table, uint32_t n, uint32_t room, Of of, Place place) {
    const auto read = [&](uint32_t number, uint32_t i) { noc_async_read(nn::page(table, angle, number), room+i*angle, angle); };
    for (uint32_t i = 0; i < n; ++i) read(of(i).time, i);
    noc_async_read_barrier();
    uint32_t last = 0;
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t h = 0; h < 4; ++h) {
            const auto a = nn::words(room+i*angle+32*h), b = nn::words(place(i, h));
            for (uint32_t j = 0; j < 8; ++j) b[j] = a[j];
            last = uint32_t(b+7);
        }
#if NN_TURNS
    const auto value = [](uint32_t address, uint32_t i) { return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(address)+i; };
    for (uint32_t i = 0; i < n; ++i) {
        const Turn turn = of(i);
        if (turn.time == turn.row && turn.time == turn.column) continue;    // the text
        read(turn.row, 0), read(turn.column, 1);
        noc_async_read_barrier();
        for (uint32_t pair = 1; pair < 32; ++pair) {
            const uint32_t which = pair%3;
            if (!which || pair >= (which == 1 ? NN_ROWS_END : NN_COLUMNS_END)) continue;
            for (uint32_t sin = 0; sin < 2; ++sin) {
                const auto to = value(place(i, 2*sin+pair/16), pair%16);
                *to = *value(room+(which-1)*angle+64*sin, pair);
                last = uint32_t(to);
            }
        }
    }
#endif
    if (n) nn::settle(last & ~3u);                         // an image can change a half-word after the initial copy
}
}  // namespace lookup
