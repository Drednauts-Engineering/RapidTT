#pragma once
// What the kernels of a chunk of the experts have to know (nn/moe.py). The tables of the chunk (nn_experts_table.hpp) have pages of 32 pairs, each
// a row and its weight for one expert. A block of 8 cores beside each other computes all pages of an expert, whose weights it reads once:
//
//   core i makes tiles of the i-th part of the columns of the 32 rows of x, and sends them to the whole block
//   it computes h = act(x up) x the weights of the rows for its part of the units
//   if NN_DOWN, it sends h to the whole block, computes the i-th part of the columns of h down, and writes them in rows to the places of the pairs.
//   If not, h stays in L1 for a second program, nn_experts_sum.hpp: that takes less of the GDDR, but room for h
//
// So no core has to add up what others have computed, and what a pair gets does not depend on who is first, or on which block computes it.
//
// The chunk can have several parts, whose rows stand in tensors of their own. All of them are computed together: whoever is needed is read once.
#include "nn_experts_units.hpp"
namespace experts {
constexpr uint32_t most = 32;                                           // rows of a page of pairs, and of a tile
constexpr bool with_up = true, with_down = NN_DOWN;                     // of the weights
constexpr uint32_t down_at = mine*up_tiles, slot = NN_SLOT;             // where its part of down begins, and room for all of a slice of an expert
constexpr uint32_t depth = NN_DEPTH;                                    // pages of pairs that x and h have room for
// Is h of a page made before the results of the one before, if both are of one expert? Then the SFPU works for that while the FPU works for these.
constexpr bool ahead = with_down && depth > 1;
constexpr uint32_t go_up = in_half(outs, 1+NN_GATED), go_down = in_half(piece);         // tiles of up, and of y, in DST at a time
constexpr uint32_t given = with_down ? inner : mine*columns;            // tiles of h that a core hands over for a page
static_assert(slot >= down_at+(with_down ? inner*piece : 0) && go_up <= 4 && go_down <= 4);

// For each page of pairs the compute kernel gets a job: what to do, the units of the expert, the number of pairs, and from word 32 on their weights. These
// stand there as the instructions for the SFPU that bring them to its registers 0 to 3, two for each number (SFPLOADI). To make them takes a third as long as
// what the SFPU then does. All three threads read a job, and the unpacker, which gives the buffer free, can be a page ahead of the packer. So a job stays
// until the page is packed.
constexpr uint32_t job_bytes = 384, jobs = depth+3;
constexpr uint32_t bring(uint32_t r, bool upper, uint32_t half) { return 0x71u << 24 | r % 4 << 20 | (upper ? 8 : 10) << 16 | half; }
enum : uint32_t { NEW = 1, LAST = 2, SHARED = 4, STOP = 8, TRIM = 16 }; // first, last, shared expert, no page, down comes behind h
#if NN_SPARSE
// Only Flash, and there only one page of an expert whose less frequent rows of down are still in the host's RAM.
constexpr bool selective = width == 48 && NN_KEPT < 32*columns && 32*columns-NN_KEPT <= 32;       // a bit for each of these
constexpr bool trim(uint32_t address, uint32_t pages) { return selective && (address & 1) && pages == 1; }
#endif

// The common arguments of the movers: where the cores that carry experts from RAM say how far they are (nn_carry.hpp), or 0; the tables; the memory for
// the results, or for h, near and far (page_of_h); and from XS on the rows of x of each part of the chunk
enum : uint32_t { LATE, PAIRS, LIST, TO, FAR, XS };

// Semaphores: 0 to 7 say how far each core of the block is. Then how many cores hear what the first one has taken, and how many of the list are taken,
// on the last core.
enum : uint32_t { HEARING = size, TICKET };

// x and h have two buffers each in the same memory. The packer puts this core's part into the first one. The second one is what the compute
// kernel reads, when the parts of the whole block have come.
constexpr uint32_t cb_rows = 0, cb_x = 2, cb_own_x = 3, cb_h = 5, cb_own_h = 6, cb_pairs = 8, cb_jobs = 9;
constexpr uint32_t cb_y = 16;
// What the compute kernel makes of the weights of an expert, if their format needs that (nn_mxfp4.hpp): once for all of its pages
constexpr uint32_t cb_made = 12;
// With separate rows of down: one unit in cb_raw (rows, exponents, then the movers' flags and marks), and eight tiles for each mover.
constexpr uint32_t cb_raw = 13, cb_turned = 14, raw_bytes = 96*576;
}  // namespace experts
