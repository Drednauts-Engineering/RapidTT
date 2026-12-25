#pragma once
// The product of a chunk: many rows of x times a matrix, both in GDDR (nn/chunk.py). What its kernels have to know together.
//
// The cores are groups of whole rows of the grid, and each group has as many rows of x. A core holds some columns of the weights, over all inputs, and
// takes x as it comes: the root of the group, a core that does not compute, reads it and multicasts it, pieces of `rows` x `block` tiles. With NN_STRIPS
// only part of the inputs fit at once, so between parts the sums go from DST to L1 and back, still with 32 bits. They are rounded once, at the end.
// With NN_SPLIT they have one half of DST, and the packer has the other one:
// it does the activation, too, and the FPU goes on meanwhile. If the matrix has more columns than the cores can hold, they go over all rows again with the
// next ones: `passes`. The weights are read once: a core gives them to the one of the next group with the same number.
namespace chunk {
constexpr uint32_t inputs = NN_INPUTS;                  // of the matrix, in tiles
constexpr uint32_t block = NN_BLOCK, blocks = inputs/block;     // those that come together
constexpr uint32_t rows = NN_ROWS, turns = NN_TURNS;    // tiles of x below each other that are in DST at once, and how often for all of a group
constexpr uint32_t passes = NN_PASSES;
#ifdef NN_STRIPS
constexpr uint32_t strips = NN_STRIPS;
static_assert(strips > 1 && blocks%strips == 0);
#else
constexpr uint32_t strips = 1;
#endif
constexpr uint32_t groups = NN_GROUPS, group = NN_GROUP;                // of cores, and the cores of one
constexpr uint32_t slots = NN_SLOTS;                    // for pieces of x on a core
constexpr uint32_t piece = rows*block;                  // tiles of x
constexpr uint32_t pieces = passes*turns*blocks;        // that a core gets
// The first core of a group is its root, and the ones behind it compute. The weights and what goes to the cores take NoC 0. Its trees go right and down:
// from there they stay in their group. The root reads x over NoC 1: the memory has another door for it, where x does not stand behind the weights.
constexpr uint32_t root_of(uint32_t core) { return core/group*group; }
constexpr uint32_t number(uint32_t core) { return core%group-1; }       // of a core that computes
#ifdef NN_COLUMNS                                       // on a core that computes
constexpr uint32_t columns = NN_COLUMNS;                // of weights, for a core in a pass
constexpr uint32_t operands = NN_ACT == 3 ? 2 : 1;      // columns of weights that make one of the output. They stand side by side
constexpr uint32_t outputs = columns/operands;
constexpr uint32_t first = NN_FIRST, cores = NN_SHARE;  // of each group, those with weights in this format
constexpr uint32_t weights = block*columns;             // tiles that belong to a piece
// They stand in L1 row after row. But if the memory has the rows of each column behind each other, they do that here, too: column after column. So many
// tiles are from one to the one beside it, and to the one below it.
constexpr bool upright = NN_DEEP && NN_WIDTH == 1;
constexpr uint32_t beside = upright ? block : 1, below = upright ? 1 : columns;
// So many times `weights`, and those that a core has room for: all of a strip or pass, and of the next one as many as there is L1 for
constexpr uint32_t loads = passes*blocks, room = NN_HOLD;
static_assert(room >= blocks/strips);
#endif

constexpr uint32_t cb_x = 0, cb_w = 1, cb_y = 16;
constexpr uint32_t cb_sums = 3;                         // in the order of the turns of a strip
constexpr uint32_t cb_read = 2;                         // at the root: pieces of x from GDDR
// Flags: how many pieces of x are there; at the root, how often each of its slots is free again; how many `weights` have come from the group
// before, and there, how many the next one does not need any more.
// The requests of all cores for weights go over channel 1 of the NoC, and what is behind them waits. So everything else has one of its own.
constexpr uint32_t channel = 3;
constexpr uint32_t f_there = 0, f_given = 1, f_used = 2, f_free = 3;
}  // namespace chunk
