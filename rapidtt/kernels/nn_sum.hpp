#pragma once
// The sum of a line over the cards, in place (nn/exchange.py): what each processor of a card does for one sum. All processors of all cores
// call their part, for each of them counts the sums. Those that have nothing to do for a sum return at once.
//
//   a core of the line    brings its rows to the senders, each to its place in a packet. Some cores of a packet bring the header, too
//   a sender              is at the router of one lane of a link to another card. It hands over the packets, in the order in which they are
//                         complete. It has no time for more: the lane takes one in 140 clocks, and to hand it over takes 100. It stands in
//                         the column of the router, where its packets meet no others (nn_sum_ways.cpp)
//   the head of a piece   gets it from the router of the other card. A piece is what a few cores that stand next to each other need, for a
//                         router writes a packet to four cores at most. The head, their first one, passes it on to the others
//   a core of the line    adds up the rows of all cards. All cards do it in the same order, so they get the same bits
//
// Four cards have no link between those that stand crosswise. So the routers pass on what comes from the other row of cards, and the links
// within a row carry twice as much as the others. For wide lines it is faster in two steps, in which no router passes on anything: a core
// adds up two cards, and then sends the sum over its other link. The cores of even rows begin with the link within a row of cards, those of
// odd rows with the other one, so both have half of the line in each step. That depends on nothing but the core: a row gets the same sum
// whoever else is there. The sum of two cards is rounded, too.
//
// The parts can have FP32, and then the sum in BF16 is another line, rounded once. If their numbers are so few steps of a grid that FP32 adds them up as they
// are, it does not matter how the cards have divided them.
//
// Nobody asks whether the other card is ready. It may be one sum behind, and still need what it has got for that one, but not two: what a
// card sends for a sum is what the others need to finish it. So there are two places for what arrives, for the even sums and the odd ones.
// They stand in L1 as long as the cards are open, as does everything else here that outlives a program.
//
// All this counts on the end of a program behind each sum. If one follows the other in the same program, somebody has to see to it that
// the senders have handed over a sum and all cores have added it up before any core brings its rows for the next.
//
// Behind the cores of the line others can stand that only want to have what the same cores of all cards have, each their own (NN_BESIDE): it goes the same way, and nobody adds it up.
// The mover brings what has come to its place.
//
// A piece ends with its stamp: the number of the sum, in each 16 of 64 bytes. L1 takes a packet of the NoC in four streams, 16 bytes for
// each in turn. A stream keeps its order, but not the four among each other, and not a write and an atomic increment behind it. So a piece
// is there when all four numbers are. A stamp always stands at the same address, where there is never anything else.
#include <cstdint>
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
namespace nn {                                              // as in nn_io.hpp
using word = volatile tt_l1_ptr uint32_t;
inline word* words(uint32_t address) { return reinterpret_cast<word*>(address); }
inline uint32_t me() { return NN_WIDE*get_absolute_logical_y()+get_absolute_logical_x(); }
}
#else
#include "nn_io.hpp"
#include "mcast.hpp"  // apart: the head of each piece, to the others behind it in the row, on NoC 0
#endif

namespace nn::sum {
constexpr uint32_t cards = NN_CARDS, cores = NN_LINE, each = NN_EACH, tile = NN_TILE;       // cores of the line, and of what goes beside it, tiles of each, their rows
#ifdef NN_BESIDE
constexpr uint32_t added = NN_ADDED;                        // cores of the line alone
#else
constexpr uint32_t added = cores;
#endif
constexpr uint32_t links = NN_LINKS, lanes = NN_LANES, places = NN_PLACES, seats = NN_SEATS, steps = NN_STEPS;
constexpr uint32_t inputs = steps == 2 ? 2 : cards;         // what a core adds up at a time
constexpr uint32_t value = NN_VALUE;                        // bytes of a number of the parts
constexpr uint32_t header = NN_HEADER, packet = NN_PACKET, stamp = 64, whole = 32*value*tile;   // bytes. A tile is a whole one
static_assert(value == 2 || (value == 4 && steps == 1));
constexpr uint32_t seat = header+packet;                    // where a sender has a packet: one for each of its lane
constexpr uint32_t full = 128;                              // what the cores of a packet count up to together, however many they are
constexpr uint32_t cb_part = 0, cb_line = 1, cb_out = 2, cb_two = 3;    // the first two only tell formats. two: their sum is in the line
enum : uint32_t { LINE, AREA, ROWS, SUM, CUTS };             // common arguments. LINE: the parts. SUM: the line of the sum

// What stands in L1 on all cores: words, and behind HEAD of them the places.
enum : uint32_t {
    ME, PLACE,                                              // the number of this card, and for each card where its rows arrive
    MAIL = 5,                                               // two words for nn_mail.hpp
    WAY = 8,                                                // of each link: chip, mesh, hops to 4 sides, place of our rows, its channels
    COUNT = 64,                                             // of the sums so far: the mover's, the sender's, the unpacker's
    LEFT = 76,                                              // the last sum for which the rows of this core have left it: twice its number,
                                                            // and one more in the second step, so that no two sums leave the same
    CLOSED = 80, CURSOR = 84,                               // for the connection of a sender
    SENDERS = 88,                                           // the senders of this card: for each link, for each of its lanes
    STAMP = 96,                                             // 64 bytes
    HEADERS = 112,                                          // for each link, with the way already in it (nn_sum_ways.cpp): to all cards
                                                            // that get rows over it. Then for each link to the card at its other end only
    READY = 240,                                            // of a sender: what the cores of each packet have counted up to
    HEAD = 304
};
inline uint32_t argument(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
#ifndef COMPILE_FOR_TRISC
#ifndef NN_LINE_IN
#define NN_LINE_IN 0
#endif
#endif
inline word* area(uint32_t i) { return words(argument(AREA))+i; }
#ifndef COMPILE_FOR_TRISC
#ifdef NN_BESIDE
// Where a core behind the line has the tiles of that card: nn/moe.py, Parts
inline uint32_t beside(uint32_t card) { return argument(NN_BESIDE)+card*each*whole; }
#endif
// Where a core has its rows: in the line, or with NN_LINE_IN in that circular buffer.
inline uint32_t parts() {
#ifdef NN_BESIDE
    if (me() >= added) return beside(*area(ME));
#endif
    return NN_LINE_IN ? get_write_ptr(NN_LINE_IN) : argument(LINE);
}
#endif
inline uint32_t next(uint32_t processor) {                  // the number of this sum
    const auto count = area(COUNT+4*processor);
    const uint32_t sum = *count+1;
    return *count = sum, sum;
}

// How the line is cut into pieces, for the rows that there are. Of a tile of 8 rows only these are sent: those of the 16 columns on the
// left, and behind them the others. Of a tile of 32 rows it is the upper half or the whole one, as they are.
struct Cut {
    uint32_t rows, sent, bytes;                             // bytes: of a core
    uint32_t wide, together, across, share, size;           // cores of a piece; pieces of a packet, of a row, of a lane; bytes of a piece
    Cut() {
        const uint32_t table = argument(ROWS);
        rows = table ? *words(table) : tile;
        sent = tile == 32 ? (rows > 16 ? 32 : 16) : rows ? rows : 1;
        bytes = 32*value*each*sent;
        const uint32_t cut = argument(CUTS+(tile == 32 ? sent/32 : sent-1));
        wide = cut & 0xff, together = cut >> 8 & 0xff, across = cut >> 16 & 0xff, share = cut >> 24;
        size = wide*bytes+stamp;
    }
    static constexpr uint32_t end = cores%NN_WIDE;          // cores of the last row, if it is not full
    uint32_t in(uint32_t y, uint32_t x) const {             // cores of the piece that starts at column x of row y
        const uint32_t left = (y < cores/NN_WIDE ? NN_WIDE : end)-x;
        return left < wide ? left : wide;
    }
};

// In two steps: over which link the cores of row y send in a step, and the place where the rows come from the card at its other end.
inline uint32_t link(uint32_t y, uint32_t step) { return (y ^ step) & 1; }
inline uint32_t partner(uint32_t link) { return *area(ME) ^ 1 << link; }
inline uint32_t wanted(uint32_t y, uint32_t step) {         // the places that a core waits for, a bit for each
    return steps == 1 ? (1 << places)-1 : 1 << *area(PLACE+partner(link(y, step)));
}

// Where the last `size` bytes of a place are.
inline uint32_t landing(uint32_t sum, uint32_t place, uint32_t size) {
    return argument(AREA)+4*HEAD+((sum & 1)*places+place+1)*packet-size;
}
inline bool here(uint32_t sum, uint32_t place) {
    const auto at = words(landing(sum, place, stamp));
    return at[0] == sum && at[4] == sum && at[8] == sum && at[12] == sum;
}

#ifdef COMPILE_FOR_TRISC
// ---- The compute processors --------------------------------------------------------------------------------------------------------
#ifdef TRISC_UNPACK
inline void await(uint32_t sum, uint32_t step, uint32_t place) {
    do ckernel::invalidate_data_cache();
    while (*area(LEFT) != 2*sum+step || !here(sum, place));
}
#endif

#ifdef TRISC_MATH
using sfpi::vFloat;
sfpi_inline vFloat load(uint32_t i) { return sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>(); }
sfpi_inline void store(uint32_t i, vFloat x) { sfpi::dst_reg[i].mode<sfpi::DataLayout::F32>() = x; }

// DST has the rows of the cards. The sum goes to tile 0. A vector has every other column of a half of four rows.
inline void total(uint32_t rows) {
    _llk_math_eltwise_sfpu_start_(0);
#pragma GCC unroll 8
    for (uint32_t g = 0; g < tile/4; ++g) {
        const int there = static_cast<int>(rows)-static_cast<int>(4*g);
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t right = k/2, odd = k%2, to = tile == 8 ? 4*right+2*g+odd : 16*(g/4)+8*right+2*(g%4)+odd;
            const auto from = [=](uint32_t card) { return tile == 8 ? 32*(2*card+right)+2*g+odd : 32*card+to; };
            vFloat x = 0.f;
            if (there > 0) {
                x = load(from(0));
#pragma GCC unroll 3
                for (uint32_t c = 1; c < inputs; ++c) x += load(from(c));
                if (there < 4) {
                    v_if (sfpi::vConstTileId >= 16*there) { x = 0.f; }      // twice the number of the lane, of which there are 8 in a row
                    v_endif;
                }
            }
            store(to, x);
        }
    }
    _llk_math_eltwise_sfpu_done_();
}
#endif

// A page of the format of cb_part at any address.
ALWI void fetch(uint32_t from, uint32_t to) {
    UNPACK((llk_unpack_A_impl<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, UnpackToDestEn>(
        from/16-1, unpack_src_format[cb_part], unpack_dst_format[cb_part])));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE, UnpackToDestEn>(to, cb_part)));
}

// Behind compute_kernel_hw_startup(cb_part, cb_line) and copy_init(cb_part).
ALWI void add() {
    uint32_t sum = 0;
    UNPACK((sum = next(2)));
    const uint32_t self = me(), line = argument(LINE);
    if (self >= cores) return;
    const Cut cut;
    const uint32_t before = self%NN_WIDE%cut.wide*cut.bytes, mine = *area(ME);
    for (uint32_t step = 0; step < steps; ++step) {
        const uint32_t other = steps == 1 ? 0 : partner(link(self/NN_WIDE, step));
        if constexpr (steps == 2) UNPACK((await(sum, step, *area(PLACE+other))));
        for (uint32_t e = 0; e < each; ++e) {
            tile_regs_acquire();
            // One step: unpack our own rows right away, then the two neighbours and last the diagonal. Keep the DST
            // slots in card order, so total() adds the very same numbers in the very same order.
            for (uint32_t turn = 0; turn < inputs; ++turn) {
                const uint32_t i = steps == 1 ? turn ^ mine : turn, card = steps == 1 ? i : i ? other | mine : other & mine;
                const bool ours = card == mine;
                uint32_t from = line+e*whole;
                if (!ours) {
                    const uint32_t place = *area(PLACE+card);
                    if (steps == 1 && !e) UNPACK((await(sum, step, place)));
                    from = landing(sum, place, cut.size)+before+e*32*value*cut.sent;
                }
                if constexpr (tile == 8) {
                    fetch(from, 2*i);
                    fetch(from+(ours ? whole/2 : 16*value*cut.sent), 2*i+1);
                } else {
                    fetch(from, i);
                }
            }
            MATH((total(cut.rows)));
            tile_regs_commit();
            tile_regs_wait();
            PACK((llk_pack_impl<DST_ACCUM_MODE>(0, (argument(SUM)+e*64*tile)/16-1)));
            tile_regs_release();
        }
        if (step+1 < steps) {                               // the mover can send it
            cb_reserve_back(cb_two, 1);
            cb_push_back(cb_two, 1);
        }
    }
}

#else
// ---- The mover of a core, on NoC 0 -------------------------------------------------------------------------------------------------
// The header of the packet that starts at column x of row y, `pieces` pieces at most. Its first 11 words are of the packet, and the others,
// which stay as they are, say the way. Returns how many cores bring rows for it.
inline uint32_t address_packet(word* to, uint32_t landing, const Cut& cut, uint32_t y, uint32_t x, uint32_t pieces) {
    const uint32_t first = y*NN_WIDE+x;
    uint32_t many = 0;
    for (; many < pieces && y*NN_WIDE+x < cores; ++many) {
        const auto c = place(y*NN_WIDE+x);
        const uint64_t there = get_noc_addr(c.x, c.y, landing);
        to[2*many] = there, to[2*many+1] = there >> 32;
        if ((x += cut.wide) >= NN_WIDE) x = 0, ++y;
    }
    to[8] = cut.size << 16 | cut.size;                      // of the pieces but the last one, how many they are, and all to be written
    to[9] = 0x55u << 24 | many << 16 | cut.size;
    to[10] = (many > 1 ? 4u : 0u) << 16 | many*cut.size;    // to several cores, or to one
    const uint32_t last = y*NN_WIDE+x;
    return (last < cores ? last : cores)-first;
}

// nth: the number of this core's piece in the row. before: how many cores are before it in the piece.
inline void bring(uint32_t sum, const Cut& cut, uint32_t y, uint32_t x, uint32_t nth, uint32_t before, uint32_t step) {
    uint32_t lane = 0, piece = y*cut.across+nth;            // the number of the piece in its lane
    for (; piece >= cut.share; piece -= cut.share) ++lane;
    const uint32_t number = piece*(cut.together == 3 ? 86 : 256 >> cut.together/2) >> 8;    // of the packet: piece/together, at most 4
    const uint32_t part = piece-number*cut.together, at = get_write_ptr(cb_out)+number*seat, rows = at+header+part*cut.size;
    const uint32_t line = parts(), size = tile == 32 && cut.sent < tile ? whole/2 : cut.sent == tile ? cut.bytes : 16*value*cut.sent;
    const uint32_t first = steps == 1 ? 0 : link(y, step), behind = steps == 1 ? links : first+1;   // the links that they go over
    const uint32_t start = x-before, last = cut.in(y, start)-1;             // of the piece
    uint32_t count[links];
    if (before == last) {
        const auto s = area(STAMP);
        s[0] = s[4] = s[8] = s[12] = sum;
        settle(s);                                          // all four are in L1 before the NoC is told to send them: the last one written is s[0]
    }
    for (uint32_t l = first; l < behind; ++l) {
        const uint64_t there = nn::at(*area(SENDERS+l*lanes+lane), 0);
        noc_async_write_one_packet_set_state(there, size);
        for (uint32_t from = line, to = rows+before*cut.bytes, end = to+cut.bytes; to < end; to += size) {
            noc_async_write_one_packet_with_state(from, to);
            from += tile == 32 ? whole : whole/2;           // the halves of a tile of 8 rows, or the upper half of each tile
        }
        count[l] = 1;
        if (before == last)
            noc_async_write_one_packet(reinterpret_cast<uint32_t>(area(STAMP)), there+rows+cut.size-stamp, stamp);
        const uint32_t writer = l-first < last ? l-first : last;            // of the header: another core for each link, for it takes time
        if (part || before != writer) continue;
        const auto h = area(HEADERS+32*((steps-1)*links+l));
        const uint32_t left = cut.share-piece, place = *area(WAY+16*l+6);
        const uint32_t givers = address_packet(h, landing(sum, place, cut.size), cut, y, start, left < cut.together ? left : cut.together);
        settle(h+10);
        noc_async_write_one_packet(reinterpret_cast<uint32_t>(h), there+at, header);
        count[l] = full+1-givers;
    }
    noc_async_write_barrier();
    *area(LEFT) = 2*sum+step;
    for (uint32_t l = first; l < behind; ++l)
        raise(*area(SENDERS+l*lanes+lane), reinterpret_cast<uint32_t>(area(READY+number)), count[l]);
}

inline void pass_on(uint32_t sum, uint32_t size, uint32_t others, uint32_t wanted) {
    while (wanted) {
        invalidate_l1_cache();
        for (uint32_t p = 0; p < places; ++p) {
            if (!(wanted >> p & 1) || !here(sum, p)) continue;
            const uint32_t piece = landing(sum, p, size);
            mcast::write(piece, over(me(), me()+others, piece), size, others);
            wanted ^= 1u << p;
        }
    }
    noc_async_write_barrier();
}

#ifdef NN_BESIDE
// What a core behind the line has got from the other cards: each part to its place. offset: in a piece
inline void put_beside(uint32_t sum, const Cut& cut, uint32_t offset) {
    static_assert(steps == 1);
    const uint32_t mine = *area(ME), bytes = 32*value*cut.sent;                             // of a tile, as it has come
    for (uint32_t card = 0; card < cards; ++card) {
        if (card == mine) continue;
        const uint32_t place = *area(PLACE+card);
        while (!here(sum, place)) invalidate_l1_cache();
        for (uint32_t e = 0; e < each; ++e) {
            const uint32_t from = landing(sum, place, cut.size)+offset+e*bytes, to = beside(card)+e*whole;
            if constexpr (tile == 8) {                      // the two halves of the columns apart
                noc_async_write_one_packet(from, at(me(), to), bytes/2);
                noc_async_write_one_packet(from+bytes/2, at(me(), to+whole/2), bytes/2);
            } else {
                noc_async_write_one_packet(from, at(me(), to), bytes);
            }
        }
    }
    noc_async_write_barrier();
}
#endif

inline void move() {
    const uint32_t sum = next(0), self = me();
    if (self >= cores) return;
    const Cut cut;
    const uint32_t y = get_absolute_logical_y(), x = get_absolute_logical_x();
    uint32_t nth = 0, before = x;
    for (; before >= cut.wide; before -= cut.wide) ++nth;
    for (uint32_t step = 0; step < steps; ++step) {
        if (step) {                                         // the sum of two cards is in the line
            cb_wait_front(cb_two, 1);
            cb_pop_front(cb_two, 1);
        }
        bring(sum, cut, y, x, nth, before, step);
        if (!before && cut.in(y, x) > 1) pass_on(sum, cut.size, cut.in(y, x)-1, wanted(y, step));
    }
#ifdef NN_BESIDE
    if (self >= added) put_beside(sum, cut, before*cut.bytes);
#endif
    noc_async_atomic_barrier();
}
#endif
}  // namespace nn::sum
