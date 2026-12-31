#include "nn_tell.hpp"
#include "mcast.hpp"  // one: core 0 to all cores
#include "nn_draw.hpp"

// On both NoCs. Common arguments: where the number of the card stands, the heat of the rows, what the host gets in any case, and what it
// gets if that is not enough: the line itself.
using namespace draw;

namespace {
// The room has places for the numbers of all rows: from each core of a row, on core 0 from each row of cores, the largest of all, and
// those that a core sends.
constexpr uint32_t lines = (cores+NN_WIDE-1)/NN_WIDE, all = NN_WIDE+lines, own = all+1, size = 4*32;
constexpr uint32_t lowest = 0xff800000, beyond = 0x71800000;        // -inf, 2^100

// The integers that have the same places among each other as these numbers. They become the numbers again.
inline int32_t order(uint32_t x) { return static_cast<int32_t>(static_cast<int32_t>(x) < 0 ? x^0x7fffffff : x); }

inline void largest(uint32_t from, uint32_t n, uint32_t to) {
    invalidate_l1_cache();
    for (uint32_t r = 0; r < active_rows; ++r) {
        int32_t best = order(nn::words(from)[r]);
        for (uint32_t i = 1; i < n; ++i) best = std::max(best, order(nn::words(from+size*i)[r]));
        nn::words(to)[r] = static_cast<uint32_t>(order(static_cast<uint32_t>(best)));
    }
    nn::settle(to+4*(active_rows-1));
}

inline void send(uint32_t from, uint32_t core, uint32_t to, uint32_t flag) {
    noc_async_write(from, nn::at(core, to), 4*active_rows);
    nn::tell(core, flag);
}

// What the compute kernel needs of every row: the largest number of all cores, and the heat
inline void agree(uint32_t self, bool has_words) {
    const uint32_t room = get_write_ptr(cb_room), mine = room+size*own, result = room+size*all, x = self%NN_WIDE;
    const uint32_t of_row = get_semaphore(0), of_all = get_semaphore(1), ready = get_semaphore(2);
    if (has_words) cb_wait_front(cb_best, 1);
    invalidate_l1_cache();
    const auto best = nn::words(get_read_ptr(cb_best));
    for (uint32_t r = 0; r < active_rows; ++r) nn::words(mine)[r] = has_words ? best[place(r, 0)] : lowest;
    nn::settle(mine+4*(active_rows-1));
    send(mine, self-x, room+size*x, of_row);
    if (x == 0) {
        const uint32_t n = std::min<uint32_t>(NN_WIDE, cores-self);
        nn::until(nn::words(of_row), n);
        largest(room, n, mine);
        send(mine, 0, room+size*(NN_WIDE+self/NN_WIDE), of_all);
    }
    if (self == 0) {
        nn::until(nn::words(of_all), lines);
        largest(room+size*NN_WIDE, lines, result);
        mcast::write(result, nn::over(0, NN_LAST, result), 4*active_rows, NN_LAST);
        nn::tell_all(0, NN_LAST, ready, 1, NN_LAST);
    }
    nn::until(nn::words(ready), 1);
    invalidate_l1_cache();
    if (!has_words) return;
    cb_reserve_back(cb_row, 1);
    const auto tile = nn::words(get_write_ptr(cb_row)), heat = nn::words(get_common_arg_val<uint32_t>(1));
    constexpr uint32_t row_faces = (active_rows+15)/16*16;
    for (uint32_t r = 0; r < row_faces; r += 16)
        for (uint32_t i = 0; i < 256; ++i) tile[place(r, 0)+i] = 0;
    for (uint32_t r = 0; r < active_rows; ++r) {
        const bool wanted = heat[r] != 0;
        tile[place(r, 0)] = wanted ? nn::words(result)[r] : beyond;
        tile[place(r, 1)] = wanted ? heat[r] : nn::bits(1e6f);
    }
    nn::settle(tile+place(active_rows-1, 1));
    cb_push_back(cb_row, 1);
}

// How much smaller than `largest` the number of the word in column c of tile t is, BF16
inline uint32_t smaller(float largest, uint32_t tiles, uint32_t t, uint32_t r, uint32_t c) {
    const uint32_t at = rows == 32 ? place(r, c) : c/16*128+r*16+c%16;
    return (nn::bits(largest-__builtin_bit_cast(float, nn::words(tiles)[t*32*rows+at]))+0x8000) >> 16;
}

// Each NoC has every other row.
inline void tell(uint32_t self, uint32_t tiles, uint32_t n) {
    const uint32_t stage = get_write_ptr(cb_told), front = get_common_arg_val<uint32_t>(2), largest = get_write_ptr(cb_room)+size*all;
    if (n) {
        cb_wait_front(cb_sums, 1);
        cb_wait_front(cb_found, masks);
    }
    invalidate_l1_cache();
    const auto sums = nn::words(get_read_ptr(cb_sums)), found = nn::words(get_read_ptr(cb_found));
    for (uint32_t r = noc_index; r < active_rows; r += 2) {
        const auto to = nn::words(stage+told*r);
        const uint32_t best = nn::words(largest)[r];
        uint32_t named = 0, left_out = none;
        for (uint32_t t = 0; t < n; ++t) {
            for (uint32_t bits = found[t/32*1024+place(r, t%32)]; bits; bits &= bits-1) {
                const uint32_t c = __builtin_ctz(bits), word = (32*t+c) << 16 | smaller(__builtin_bit_cast(float, best), tiles, t, r, c);
                uint32_t at = named;
                if (named < most) {
                    ++named;
                } else {                                // no place is left: the least of all goes, and of equal ones the last word
                    uint32_t least = word;
                    for (uint32_t i = 0; i < most; ++i) {
                        const uint32_t other = to[3+i], a = other & 0xffff, b = least & 0xffff;
                        if (a > b || (a == b && other > least)) least = other, at = i;
                    }
                    left_out = std::min(left_out, least & 0xffff);
                    if (at == most) continue;
                }
                to[3+at] = word;
            }
        }
        to[0] = left_out << 16 | named;
        to[1] = n ? sums[place(r, 0)] : 0;
        to[2] = n ? best : 0;
        nn::settle(to+2);
        noc_async_write(stage+told*r, nn::page(front, told*cores, r, told*self), told);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t self = nn::me(), n = tiles(*nn::words(get_common_arg_val<uint32_t>(0)), self), tiles = get_read_ptr(cb_x);
    if (noc_index == 0) {
        cb_push_back(cb_x, each);
        agree(self, n > 0);
    } else {
        constexpr uint32_t bytes = 32*rows*4, write_bytes = (rows == 32 && active_rows <= 16) ? bytes/2 : bytes;
        for (uint32_t t = 0; t < each; ++t) noc_async_write(tiles+t*bytes, nn::page(get_common_arg_val<uint32_t>(3), bytes, self*each+t), write_bytes);
    }
    tell(self, tiles, n);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
