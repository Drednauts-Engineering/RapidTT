// The weights of a layer, from GDDR to all cores of a group at once, for every pass again (nn/patches.py). Two cores that compute nothing give
// the blocks in turns. The first one reads with NoC 0 and casts with NoC 1, the second one the other way round: for cores with one row, one NoC
// is slower than their FPU.
//
// But what comes from GDDR on NoC 1 goes up the column of its bank first, and then along the row of the core that asked. In that row it meets the casts of the
// first core, and a multicast stands still everywhere when it does so somewhere. With three groups, whose cores of this kind stand in one row, the programs took
// 1.6 times as long. So the second core reads only the banks on the right with NoC 1. Those on the left come with NoC 0, beside its own casts. What
// comes with NoC 0 goes along the rows of the banks, which hinders nobody.
#include "nn_casts.hpp"
#include "nn_patch_args.hpp"
#include "mcast.hpp"  // apart: each of the two has a NoC for itself. With more groups, each pair sends to whole rows of the grid

namespace {
using namespace patch;
constexpr uint32_t cb = NN_CB, tiles = NN_BLOCK, bytes = NN_BLOCK*NN_TILE, depth = NN_DEPTH, stage = NN_STAGE;
constexpr uint32_t left = nn::banks/2;                                          // the first banks are in the column on the left

// Asks for what the banks [low, high) have of block b of a pass. to: the place of the block
inline void ask(uint32_t group, uint32_t b, uint32_t to, uint32_t low, uint32_t high) {
    constexpr uint32_t each = tiles/nn::banks, page = each*NN_TILE;             // in GDDR 64 tiles after each other are a page in every bank
    const uint32_t weights = common(WEIGHTS), end = to+bytes;
    uint32_t skip = b*tiles;
    for (uint32_t piece = 0; piece < NN_PIECES; ++piece) {                      // the end of the last block stays as it is
        uint32_t at = record(group, PIECES+2*piece), rest = record(group, PIECES+2*piece+1);
        if (skip >= rest) {
            skip -= rest;
            continue;
        }
        at += skip, rest -= skip, skip = 0;
        while (rest && to < end) {
            uint32_t n = each-at%each;
            if (n > rest) n = rest;
            if (n > (end-to)/NN_TILE) n = (end-to)/NN_TILE;
            const uint32_t bank = at/each%nn::banks;
            if (bank >= low && bank < high) noc_async_read_one_packet(nn::bank(bank, weights+at/tiles*page+at%each*NN_TILE), to, n*NN_TILE);
            at += n, rest -= n, to += n*NN_TILE;
        }
    }
}
}  // namespace

void kernel_main() {
    const uint32_t group = inside ? nn::me()/NN_APART : (NN_LAST-nn::me())/sources, which = nn::me() == source(group, 0) ? 0 : 1;
    const uint32_t blocks = record(group, BLOCKS), mine = (blocks*common(PASSES)+sources-1-which)/sources;  // blocks of a pass, and those of this core
    const auto number = [&](uint32_t b) { return sources*b+which; };                                        // of its block b, among those of all passes
    if (noc_index == which) {
        constexpr uint32_t most = stage-1;                                      // all blocks but the one that is cast are on their way at the same time
        const uint32_t room = get_write_ptr(cb);
        const auto arrived = [&](uint32_t b) {
            noc_async_read_barrier_with_trid(1+b%most);
            cb_push_back(cb, tiles);
        };
        for (uint32_t b = 0; b < mine; ++b) {
            if (b >= most) arrived(b-most);
            cb_reserve_back(cb, (b < most ? b+1 : most)*tiles);
            noc_async_read_set_trid(1+b%most);
            ask(group, number(b)%blocks, room+b%stage*bytes, which ? left : 0, nn::banks);
        }
        for (uint32_t b = mine < most ? 0 : mine-most; b < mine; ++b) arrived(b);
        noc_async_read_set_trid(0);
    } else {
        // The receivers have NN_DEPTH places for blocks, and each of the two cores has a flag for each. A receiver counts it up whenever that place
        // is free for a block of this core. So a flag cannot grow for the next round before all receivers have had this one, however fast some of
        // them are. One flag for all places would not do. A receiver finds in `there` how many blocks have arrived from this core.
        //
        // Two blocks are on their way at a time. The second one leaves behind the first, whose answers come meanwhile.
        static_assert(depth%sources, "a flag would be for blocks of the other core, too");
        constexpr uint32_t burst = NOC_MAX_BURST_SIZE, packets = (bytes+burst-1)/burst, ids = packets+1;    // of a block and its flag
        constexpr uint32_t reads = 1+2*ids;                                     // the ID of the first block from GDDR
        static_assert(reads+stage <= 16);
        const uint32_t first = record(group, FIRST), last = record(group, LAST), from = get_read_ptr(cb), room = get_write_ptr(NN_ROOM);
        const uint32_t dests = nn::count(first, last)-(nn::me() <= last);       // this one gets nothing
        const uint64_t cores = nn::over(first, last, 0);
        nn::Casts casts;
        uint32_t sent = 0, gone = 0, told = 0, issued[2] = {};                  // blocks: sent, whose places here are free, whose flags are sent
        uint32_t asked = which ? 0 : mine;                                      // whose tiles this processor has asked for: the second core those on the left
        const auto id = [](uint32_t block, uint32_t packet) { return 1+block%2*ids+packet; };
        const auto serve = [&] {
            if (asked < mine && asked-gone < stage) {
                noc_async_read_set_trid(reads+asked%stage);
                ask(group, number(asked)%blocks, from+asked%stage*bytes, 0, left);
                ++asked;
            }
            if (gone < sent && casts.left(issued[gone%2])) cb_pop_front(cb, tiles), ++gone;
            if (told == sent || !casts.landed(id(0, packets)) || !casts.landed(id(1, packets))) return;     // one flag at a time
            for (uint32_t i = 0; i < packets; ++i)
                if (!casts.landed(id(told, i))) return;
            const uint32_t says = get_semaphore(NN_SAYS), there = get_semaphore(NN_THERE+which);
            *nn::words(says) = told+1;
            nn::settle(says);
            casts.send(id(told, packets), says, cores | there, 4, dests);
            ++told;
        };
        const auto here = [&](uint32_t b) {                                     // from both processors. What is still in the command buffer is not counted yet
            return cb_pages_available_at_front(cb, (b-gone+1)*tiles) && (!which || (asked > b && noc_cmd_buf_ready(noc_index, read_cmd_buf) &&
                   ncrisc_noc_read_with_transaction_id_flushed(noc_index, reads+b%stage)));
        };
        for (uint32_t b = 0; b < mine; ++b) {
            const uint32_t n = number(b), round = n/(sources*depth);
            nn::word* const ready = nn::words(get_semaphore(NN_READY+n%depth));
            while (!here(b)) serve();
            while (static_cast<int32_t>(*ready-(round+1)*common(ACTIVE)) < 0 || told+2 <= b) {
                serve();
                invalidate_l1_cache();
            }
            for (uint32_t i = 0; i < packets; ++i) {
                while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) serve();
                casts.send(id(b, i), from+b%stage*bytes+i*burst, cores | (room+n%depth*bytes+i*burst), i+1 < packets ? burst : bytes-i*burst, dests);
            }
            issued[b%2] = casts.issued();
            sent = b+1;
        }
        while (told < mine || gone < mine) serve();
        noc_async_read_set_trid(0);
        casts.close();
    }
}
