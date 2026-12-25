#pragma once
#ifndef COMPILE_FOR_TRISC
#include "nn_io.hpp"
#endif
#include "nn_lookup.hpp"

// Records of K or V, as GDDR has them, and the rows of tiles that have the same numbers: eight quads in a tile, and eight tiles beside each
// other for the 256 numbers of a position.
namespace lookup {
constexpr uint32_t tile_bytes = 1088;                       // in BFP8: 64 exponents, then as many times 16 numbers

#ifndef COMPILE_FOR_TRISC
// In a page the groups of one KV head stand together. A card with just one of the two heads then reads from all banks, not every other one.
inline uint64_t record_in(uint32_t buffer, uint32_t number, uint32_t group, uint32_t v) {
    return nn::page(buffer, record, (number*stored+v)*groups_in_page+group%groups_in_page);
}
inline uint64_t record_at(uint32_t buffer, const nn::word* numbers, uint32_t group, uint32_t v) {
    return record_in(buffer, numbers[group/groups_in_page], group, v);
}

// Copies of a half-row (16 bytes, or 64 for a quad) within the L1 of a core. The NoC has four places for commands. With three in turn, the processor asks
// only once for three whether they have left, and the answer takes most of the time. The fourth one keeps its state for flags. Whoever writes with
// the others sets all that is different here.
class Copies {
    static constexpr uint32_t buffers[] = {read_cmd_buf, write_cmd_buf, write_reg_cmd_buf};
    volatile uint32_t* places[3];

public:
    static constexpr uint32_t ways = 3;
    Copies(bool wanted) {
        for (uint32_t w = 0; wanted && w < ways; ++w) {
            const uint32_t b = buffers[w];
            const uint64_t here = nn::at(nn::me(), 0);
            ncrisc_noc_read_set_state<noc_mode, true>(noc_index, b, here, 16*every);
            NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_CTRL, NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1));
            NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_RET_ADDR_MID, 0);
            NOC_CMD_BUF_WRITE_REG(noc_index, b, NOC_RET_ADDR_COORDINATE, uint32_t(here >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
            places[w] = reinterpret_cast<volatile uint32_t*>(NOC_CMD_BUF_INSTANCE_OFFSET(noc_index, b));
        }
    }
    inline __attribute__((always_inline)) void wait() const {
        while (places[0][NOC_CMD_CTRL/4] | places[1][NOC_CMD_CTRL/4] | places[2][NOC_CMD_CTRL/4]) {}
    }
    inline __attribute__((always_inline)) void copy(uint32_t way, uint32_t from, uint32_t to) const {
        places[way][NOC_RET_ADDR_LO/4] = to;
        places[way][NOC_TARG_ADDR_LO/4] = from;
        places[way][NOC_CMD_CTRL/4] = NOC_CTRL_SEND_REQ;
    }
};
#endif

// What a processor copies for a record, and where its last store went. For a quad that is only the exponents. For a single position
// it also copies both halves of the first `columns` tiles. The NoC copies the rest.
template <bool to_tiles, uint32_t beside = 1, uint32_t columns = tiles> inline uint32_t arrange(uint32_t room, uint32_t tiles_, uint32_t in_half) {
    const auto words = [](uint32_t p) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(p); };
    if constexpr (every == 4) {
        constexpr auto tile_of = [](uint32_t h) { return (h/8*4+h%4)*beside; };
        constexpr auto right_of = [](uint32_t h) { return h/4%2; };
        // The exponents, four words at a time: a load takes some clocks, but the next ones do not wait for it.
#pragma GCC unroll 4
        for (uint32_t h = 0; h < 16; h += 4) {
            const auto a = words(room), b = words(tiles_+in_half);
            constexpr auto place = [=](uint32_t h) { return (tile_of(h)*tile_bytes+16*right_of(h))/4; };
            if constexpr (to_tiles) {
                const uint32_t w = a[h], x = a[h+1], y = a[h+2], z = a[h+3];
                b[place(h)] = w, b[place(h+1)] = x, b[place(h+2)] = y, b[place(h+3)] = z;
            } else {
                const uint32_t w = b[place(h)], x = b[place(h+1)], y = b[place(h+2)], z = b[place(h+3)];
                a[h] = w, a[h+1] = x, a[h+2] = y, a[h+3] = z;
            }
        }
        return to_tiles ? tiles_+in_half+tile_of(15)*tile_bytes+16*right_of(15) : room+60;
    } else {
        // A row of a tile, both halves of it, at a time. Again the loads come first, and also the exponents of two rows are one.
        constexpr uint32_t right = 16*16;               // bytes from the numbers of the left half to the others
#pragma GCC unroll 8
        for (uint32_t t = 0; t < columns; ++t) {
            const uint32_t record_ = room+64+32*t, row = tiles_+t*beside*tile_bytes+64+16*in_half;
            const auto a = words(to_tiles ? record_ : row), b = words(to_tiles ? record_+16 : row+right);
            const auto c = words(to_tiles ? row : record_), d = words(to_tiles ? row+right : record_+16);
            const uint32_t k = a[0], l = a[1], m = a[2], n_ = a[3], w = b[0], x = b[1], y = b[2], z = b[3];
            c[0] = k, c[1] = l, c[2] = m, c[3] = n_, d[0] = w, d[1] = x, d[2] = y, d[3] = z;
        }
        const auto exponent = [&](uint32_t t, uint32_t half_) {
            return reinterpret_cast<volatile tt_l1_ptr uint8_t*>(tiles_+t*beside*tile_bytes+16*half_+in_half);
        };
#pragma GCC unroll 4
        for (uint32_t t = 0; t < tiles; t += 2) {
            const auto a = words(room+2*t);
            if constexpr (to_tiles) {
                const uint32_t e = a[0];
                exponent(t, 0)[0] = e, exponent(t, 1)[0] = e >> 8, exponent(t+1, 0)[0] = e >> 16, exponent(t+1, 1)[0] = e >> 24;
            } else {
                const uint32_t w = exponent(t, 0)[0], x = exponent(t, 1)[0], y = exponent(t+1, 0)[0], z = exponent(t+1, 1)[0];
                a[0] = w | x << 8 | y << 16 | z << 24;
            }
        }
        return to_tiles ? uint32_t(exponent(tiles-1, 1)) : room+12;
    }
}

// A look() borrows three more processors to arrange the exponents and these tiles of each single position. There remain 12
// half-rows: four rounds with the three command buffers. Quads use all 16 commands while the unpacker arranges the exponents.
constexpr uint32_t by_hand = every == 1 ? 2 : 0;

#ifndef COMPILE_FOR_TRISC
// Between n records at `room` and the first rows of the tiles at `tile`. A record has 16 times 16 numbers of every position. Each of these
// goes to a half of a row of a tile (nn_lookup_write.hpp: place). below, beside: from a tile to the one with the next positions, and to
// that with the next numbers of these. With helpers the compute threads do arrange() instead. Otherwise the stores are in L1 at the end.
template <bool to_tiles, uint32_t below = tiles, uint32_t beside = 1, bool helpers = false, uint32_t first = 2*by_hand>
inline void sort(uint32_t n, uint32_t room, uint32_t tile) {
    constexpr uint32_t some = 32/every;
    const Copies copies(every == 4 || helpers);
    uint32_t last = 0;                                      // where the processor has written last
    for (uint32_t i = 0; i < n; ++i, room += record) {
        const uint32_t r = i%some*every, in_half = r/16*32+r%16, tiles_ = tile+i/some*below*tile_bytes;
        if constexpr (!helpers) last = arrange<to_tiles, beside>(room, tiles_, in_half);
        if constexpr (every == 4 || helpers) {
            const uint32_t from = room+64, there = tiles_+64+16*in_half;
#pragma GCC unroll 16
            for (uint32_t h = first; h < 16; ++h) {
                const uint32_t column = every == 4 ? h/8*4+h%4 : h/2, right = every == 4 ? h/4%2 : h%2;
                const uint32_t a = from+16*every*h, b = there+column*beside*tile_bytes+256*right;
                const uint32_t way = (h-first)%Copies::ways;
                if (!way) copies.wait();
                copies.copy(way, to_tiles ? a : b, to_tiles ? b : a);
            }
            noc_reads_num_issued[noc_index] += 16-first;
        }
    }
    if (!helpers && n) nn::settle(last/4*4);
    noc_async_read_barrier();
}

template <typename F> inline void store(uint32_t n, uint32_t room, uint32_t tile, F at) {
    sort<false>(n, room, tile);
    for (uint32_t i = 0; i < n; ++i) noc_async_write_one_packet(room+record*i, at(i), record);
    noc_async_writes_flushed();
}
#endif
}  // namespace lookup
