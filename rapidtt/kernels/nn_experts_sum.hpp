#pragma once
// The second half of a chunk of the experts (nn/moe.py). The first one (nn_experts_chunk.hpp) has left h = act(x up) x the weight of the row for
// all pages of pairs. Now h down gives what the experts add to the rows of y, and all of it is added up in L1.
//
// Core i of each block (nn_experts_units.hpp) works for the i-th part of the columns of y. So `homes` cores share the work of a part, and have
// nothing to do with those of the others. Each of them is two things at once:
//
//   a worker   takes the next expert of the list whenever it has room for its weights, and computes this part of y for one page of pairs
//              after the other
//   a home     has the sums of this part of y for some rows of tiles that follow each other
//
// The pairs of a page stand in the order of their rows, so what a home gets of it is a run of pairs. The worker sends it a note: where the run is, and
// which rows these are. The home fetches the run when it has room for it, tells the worker so, and has the packer add it to its sums.
// Each worker has places of its own for its notes at every home, one for each page that it can have under way. So nobody ever waits for room at
// another core. The compute kernel only begins what it can finish, so no two cores can wait for each other.
//
// The runs come in any order, and yet the bits of the sums are always the same. What is added has been rounded to a grid: FP32 adds multiples of
// 2^-NN_GRID exactly as long as the sums stay below 2^(24-NN_GRID).
#include "nn_experts_units.hpp"
namespace experts {
constexpr uint32_t rows = 32;                                           // of a page of pairs, and of a tile
constexpr bool with_up = false, with_down = true;                       // of the weights
constexpr uint32_t down_at = 0, slot = NN_SLOT;
constexpr uint32_t go_down = in_half(piece);                            // tiles of y in DST at a time

constexpr uint32_t homes = blocks, high_tiles = NN_ROWS/rows;           // rows of tiles of the chunk
constexpr uint32_t first_of(uint32_t home) { return home*high_tiles/homes; }                // of a home
constexpr uint32_t home_of(uint32_t row_of_tiles) { return ((row_of_tiles+1)*homes-1)/high_tiles; }
constexpr uint32_t most_high = (high_tiles+homes-1)/homes;              // rows of tiles of a home at most

// The pages of h and of y that a worker has room for, the notes that can be under way to a home, the last of which says that no more will come,
// and what a home has room for: runs, and tiles of them
constexpr uint32_t pages_in = NN_PAGES_IN, pages_out = NN_PAGES_OUT, notes = pages_out+1, runs = NN_RUNS, run_tiles = NN_RUN_TILES;
// To the unpacker 1,024 numbers that stand behind each other are a tile, however long the rows are.
constexpr uint32_t in_tile = rows/piece;                                // pairs
static_assert(rows % piece == 0 && 32 % in_tile == 0);
// In the end the rows of the sums stand in the room for runs, `piece` tiles at a time. Beyond its end is y, which other homes can still be reading.
static_assert(run_tiles % piece == 0);

// A note has 16 words. L1 takes them in four streams, so the first word of each quarter is the number of the note, counted for each worker and home
// from 1 on. The others: the first pair of the run, how many there are, and the place of the page at the worker, 8 bits each. Then the rows,
// three in a word, counted from the first one of the home. No pairs: this worker is done.
constexpr uint32_t note_words = 16, note_bytes = 4*note_words;
constexpr uint32_t word_of(uint32_t k) { return 4*(k/3)+1+k % 3; }
constexpr uint32_t a_row = 10;                                          // bits
static_assert(rows*most_high <= 1 << a_row && 3*(note_words/4) >= 1+(rows+2)/3);

// The first mover writes the notes of a page while it is being computed: [how many, pairs of the page], then the notes, each with the number of
// its home in the place of the first number
constexpr uint32_t most_notes = homes < rows ? homes : rows, page_of_notes = note_bytes*(1+most_notes);
// What a compute kernel has to know of a run: [pairs], then their rows in 16 bits. No pairs: no more runs.
constexpr uint32_t run_bytes = 128;
enum : uint32_t { LAST = 1, SHARED = 2, STOP = 4 };                     // of a page: the last one of its expert, the shared one, no page

// Semaphores: for each part how many experts have been taken, on the core `counter`; how many homes have made room for notes and sums; and for each place
// of a page of y at the worker, how many of its pairs have been fetched. Behind them stands the answer of the counter.
enum : uint32_t { TICKET, READY = size, FETCHED, ANSWER = FETCHED+pages_out };

constexpr uint32_t cb_h = 0, cb_pages = 2, cb_in = 3, cb_runs = 5, cb_mail = 6, cb_pairs = 8, cb_notes = 9;
constexpr uint32_t cb_one = 12, cb_anchor = 13, cb_shared_anchor = 14;
constexpr uint32_t cb_y = 16, cb_sums = 17, cb_all = 18, cb_flat = 19, cb_tiles = 20, cb_added = 21;    // cb_all: the sums again, as tiles
}  // namespace experts
