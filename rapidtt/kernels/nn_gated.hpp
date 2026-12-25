#pragma once
// Residual streams that gates mix (nn/gated.py): what the kernels of all kinds of cores have to know.
//
// Line cores, one for 32 columns of every stream s, keep the streams. In one program they add the update to them, and make the input of
// the next part: x = mean over s of sigmoid(z up) * norm(s), where z = silu(all streams, normed, times down). In the order of a line core:
//
//   h[s] += y take[s]. The sums of the squares of its rows go to the root, which gives all line cores 1/rms of every stream.
//   Four neighbours exchange the streams. Core s of them has the rows of down for stream s of all four: it multiplies before it knows
//   1/rms. A core for each stream and column adds up the products for it. A core for each column multiplies the sums by 1/rms, adds them
//   up, and gives silu of that to the root, which sends all columns to the line cores.
//   Its rows of the streams times inject: the root adds up these parts too. It gives all line cores what each stream takes of the next
//   update. The last read of a model has no inject: behind it 1/rms stands there, for the draft layer (nn/entry.py).
//   z times its columns of up, and x.
//
// The weights take as long as all the rest. They come from the start on, those of down first, in the order in which they are used. A table
// says where a page is and on which NoC it comes. Or the memory has brought them before, into a ring (NN_RING, nn/ahead.py): a block is a page.
//
// L1 takes a packet of the NoC in four streams, 16 bytes for each in turn. A stream keeps its order, but not the four among each other, and
// not a write and a flag behind it. So a tile for another core stands in a page that is 64 bytes longer, and there it has its stamp: the
// number of the read, in each 16 bytes. A packet ends with a stamp, and is there when all four numbers are. Nothing that was in L1 before
// looks like that: the numbers begin at a random one (nn/gated.py), and each comes once. The messages to the root are too many to look at
// all their ends: who sends one waits until it is written, and raises a flag.
//
// A tile has 8 or 32 rows. In DST its right half always begins at the vector 8. Two forms of a number for each row and stream:
//   message     for the root: that of row 16b+4k+r and stream s in the face row 4b+r, column 4k+s. A vector has the even or the odd streams. At the
//               root a tile has the blocks b of 16 line cores, so that it adds them up in the same order for 8 and for 32 rows
//   quad        from the root: a tile, where that of stream s stands in the even or odd (s%2) columns of the left or right half (s/2)
#include <cstdint>
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#include "nn_mark.hpp"
#else
#include "nn_io.hpp"
#if NN_RING
#include "nn_ring.hpp"
#endif
#endif

namespace gated {
constexpr uint32_t streams = 4, rows = NN_ROWS;
constexpr uint32_t parts = NN_PARTS, rank = NN_RANK;    // tiles of a stream, and of what down gives
constexpr uint32_t teams = parts/streams, batch = rank/2;
constexpr bool adds = NN_UPDATE == 1, updates = NN_UPDATE != 0;    // the update is added with the gates of the last read, or is all
constexpr bool injects = NN_INJECTS;                               // whether there will be an update of what this reads
constexpr uint32_t root = parts, first_column = parts+1, first_sum = first_column+rank;           // cores: the line cores, the root, the column cores
constexpr uint32_t blocks = rows > 16 ? 2 : 1, block = 256;        // of a message: sixteen rows each, and bytes of one
constexpr uint32_t messages = parts*block/4096;                    // tiles at the root for the same block of all line cores
constexpr uint32_t page = 8, pages = streams*rank/page;            // tiles of a page of weights, and the pages of down or up of a core

// The state is the shard of a tensor: the streams, and behind them what they take of the next update, or 1/rms: a quad.
constexpr uint32_t cb_state = 27, cb_update = 30, cb_scale = 28, cb_inject = 29, cb_down = 4, cb_up = 5;
constexpr uint32_t cb_send = 6, cb_received = 7;
constexpr uint32_t cb_factors = 8, cb_mix = 9, cb_take = 10;                        // from the root
constexpr uint32_t cb_team = 11, cb_teams = 12, cb_squares_in = 13, cb_takes_in = 14;               // from other cores, to be added up
constexpr uint32_t cb_four = 15;
constexpr uint32_t cb_kept = 16, cb_squares = 17, cb_normed = 18, cb_part = 20, cb_line = 21;
constexpr uint32_t cb_sum = 22, cb_column = 23, cb_takes = 24, cb_factors_out = 25, cb_take_out = 26;
constexpr uint32_t sem_squares = 0, sem_takes = 1;

// Common arguments of the kernels that move data: the table, the weights, for each page when to ask for it, and then those of their own. The table, the
// first argument of all kernels: words that stand in the L1 of all cores as long as the streams.
constexpr uint32_t arguments = NN_PREFIX+2+2*pages;
enum : uint32_t {
    COUNT,              // of the reads: for the processor on NoC 0, that on NoC 1, the unpacker
    PAGES = 4,          // of a line core, the pages of down and then up: the number in the memory, from bit 28 on the virtual channel of
                        // the request, and in bit 31 the NoC
    HERE = 12           // for each of them the last read for which it has come
};
inline volatile tt_l1_ptr uint32_t* table(uint32_t i) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(NN_PREFIX))+i;
}
// The number of this read. Everyone who needs it counts, so all have the same.
inline uint32_t next(uint32_t processor) {
    const uint32_t number = *table(COUNT+processor)+1;
    *table(COUNT+processor) = number;
    return number;
}
}  // namespace gated

#ifndef COMPILE_FOR_TRISC
namespace gated {
// ---- tiles with stamps ---------------------------------------------------------------------------------------------------------------
constexpr uint32_t stamp = 64;
inline uint32_t room(uint32_t cb) { return get_tile_size(cb)+stamp; }

// The pages [i, n) of a buffer are to go to other cores. The packer writes only the tiles, so this can be done before.
inline void sign(uint32_t cb, uint32_t i, uint32_t n, uint32_t number) {
    for (; i < n; ++i) {
        const auto at = nn::words(get_write_ptr(cb)+i*room(cb)+get_tile_size(cb));
        for (uint32_t k = 0; k < 4; ++k) at[4*k] = number;
        nn::settle(at+12);
    }
}
// Whether page i of a buffer has come.
inline bool here(uint32_t cb, uint32_t i, uint32_t number) {
    const auto at = nn::words(get_write_ptr(cb)+i*room(cb)+get_tile_size(cb));
    const uint32_t a = at[0], b = at[4], c = at[8], d = at[12];
    return !((a ^ number) | (b ^ number) | (c ^ number) | (d ^ number));
}
// Pages from different cores: how many of the n first ones have come, if i of them have. This is asked again and again.
inline uint32_t count(uint32_t cb, uint32_t i, uint32_t n, uint32_t number) {
    invalidate_l1_cache();
    while (i < n && here(cb, i, number)) ++i;
    return i;
}
// The root sends as many whole pages in a packet as go into one.
inline uint32_t together(uint32_t cb) { return 16384/room(cb); }
inline bool cast(uint32_t cb, uint32_t n, uint32_t number) {
    invalidate_l1_cache();
    for (uint32_t i = 0; i < n; i += together(cb))
        if (!here(cb, (n-i < together(cb) ? n : i+together(cb))-1, number)) return false;
    return true;
}
// To page i of a buffer of another core. A buffer has the same address on all cores.
inline void give(uint32_t from, uint32_t core, uint32_t cb, uint32_t i) {
    noc_async_write_one_packet(from, nn::at(core, get_write_ptr(cb)+i*room(cb)), room(cb));
}
// Core s of four neighbours takes their rows of stream s, NoC 0 to the right, NoC 1 to the left.
inline void exchange(uint32_t c, uint32_t first, uint32_t last) {
    const uint32_t from = get_read_ptr(cb_send), team = c/streams*streams;
    for (uint32_t s = first; s < last; ++s) give(from+s*room(cb_send), team+s, cb_received, c-team);
}
// Each column of the products to its own core. Half the teams send a given column on each NoC.
inline void share(uint32_t c, uint32_t first) {
    const uint32_t from = get_read_ptr(cb_part);
    for (uint32_t j = first; j < first+rank/2; ++j) give(from+j*room(cb_part), first_sum+j*streams+c%streams, cb_team, c/streams);
}

// ---- weights -------------------------------------------------------------------------------------------------------------------------
// The pages of down and up that come on the NoC of this processor, in the order in which they are used.
//
// The memory does not take requests in the order in which they are sent: the cores near a door would get all of theirs first, and others
// their first page of down at the end, for which all have to wait. So a page is not asked for before its time (nn/gated.py).
//
// A door takes one request of each virtual channel at a time, and the others wait on the way to it. The firmware sends all requests in
// channel 1, and all that is written: what goes from core to core would wait behind them. So these have channels of their own.
#if NN_RING
// They are in the ring, or will be. This is for the processor on NoC 0, whose last arguments are those of nn::ring::Blocks.
struct Weights {
    static constexpr uint32_t all = 2*pages+NN_MORE;    // NN_MORE: blocks of zeros behind the last matrix of a step
    const uint32_t number;
    uint32_t come = 0;
    nn::ring::Blocks<NN_RING, NN_BLOCK, 192> blocks;   // tail lagged the credit by up to 90 clocks (docs/engine.md, 5)

    explicit Weights(uint32_t number) : number(number) { blocks.begin(all, NN_COMMONS-5); }
    bool look() {
        if (come < all && blocks.next()) {
            if (come < 2*pages) *table(HERE+come) = number;
            if (come < 2*pages) nn::mark(9+come/pages);
            ++come;
        }
        return come < all;
    }
};
#else
struct Weights {
    const uint32_t number, start = nn::clock();
    uint32_t asked = 0, come = 0;
    const uint32_t mine;                               // all pages of a core come from one bank on one NoC

    explicit Weights(uint32_t number) : number(number), mine(*table(PAGES) >> 31 == noc_index ? 2*pages : 0) {
        if (mine) {
            channel(*table(PAGES) >> 28 & 3);
            ask(0);                                   // let the first page come while we set the stamps
        }
    }
    // Ask for what is due, and tell the compute kernel what has come. False: that was all.
    bool look() {
        if (asked < mine && nn::clock()-start >= get_common_arg_val<uint32_t>(NN_PREFIX+2+asked)) ask(asked);
        // A request counts as one that is on its way only when it has left the command buffer.
        if (come < asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
            ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+come)) {
            *table(HERE+come) = number;
            nn::mark(9+come/pages);
            ++come;
        }
        return come < mine;
    }

private:
    void ask(uint32_t p) {
        const uint32_t cb = p < pages ? cb_down : cb_up, bytes = page*get_tile_size(cb), at = *table(PAGES+p) & 0xfffffff;
        noc_async_read_set_trid(1+p);
        noc_async_read_one_packet(nn::page(get_common_arg_val<uint32_t>(NN_PREFIX+1), bytes, at), get_write_ptr(cb)+p%pages*bytes, bytes);
        if (++asked < mine) return;
        channel(1);
        noc_async_read_set_trid(0);
    }
    static void channel(uint32_t vc) {                  // of the next requests
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
        NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL,
                              NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(vc));
    }
};
#endif
}  // namespace gated
#endif
