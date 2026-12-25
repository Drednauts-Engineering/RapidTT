#pragma once
// A product of lines with matrices in GDDR (nn/dense.py): what its kernels have to know together.
//
// Every core of the output line computes its own columns of tiles, over all inputs. So all of them need the whole input: the root, a core that does not
// compute if there is one, takes it piece by piece from the cores that have it, and multicasts each piece, one after the other on the two NoCs in turn. So a
// core begins with the first inputs while the others are on their way. Meanwhile the weights come from GDDR, block after block of rows, for each group of
// columns that fits into DST. The two processors of a core that move data read the blocks in turn, each into a buffer of its own. The tiles of a block
// stand behind each other in one bank.
#ifndef NN_FOLDS                                        // the second look at some words (nn/again.py)
#define NN_FOLDS 1
#define NN_FIRST_ONES 1
#endif
namespace dense {
constexpr uint32_t inputs = NN_INPUTS;                  // matrices that stand one below the other
#ifndef NN_ONE_LINE                                     // the second matrix goes on with the line of the first one. Otherwise each has a line of its own
#define NN_ONE_LINE 0
#endif
constexpr uint32_t rows[2] = {NN_ROWS0, NN_ROWS1};      // of a matrix, in tiles: the inputs that are used
constexpr uint32_t total = rows[0]+rows[1];
// Pieces of so many inputs come on NoC 0 and on NoC 1 in turn. Those of a NoC stand behind each other in its buffer: input k is number inside(k) in that of
// NoC k/portion%2. arrived: how many of the first n inputs come on this one.
#ifndef NN_ORDER
#define NN_ORDER 1
#endif
#ifndef NN_STAMPED
#define NN_STAMPED 0
#endif
constexpr uint32_t portion = NN_PORTION;
constexpr uint32_t inside(uint32_t k) { return k/(2*portion)*portion+k%portion; }
constexpr uint32_t arrived(uint32_t noc, uint32_t n) {
    const uint32_t rest = n%(2*portion), before = noc*portion;
    return n/(2*portion)*portion+(rest < before ? 0 : rest-before < portion ? rest-before : portion);
}
// With NN_STAMPED a piece and the stamp behind it are one packet (nn_dense_input.hpp). So input k stands so many bytes further on, for the stamps of the pieces before it.
constexpr uint32_t stamp_bytes = NN_STAMPED ? 64 : 0;
constexpr uint32_t stamps(uint32_t k) { return k/(2*portion)*stamp_bytes; }
// With NN_FOLDS (below) the cores of the first part of the inputs add up what the others give them. So the others have to be done first, and get theirs first: the inputs come in NN_ORDER
// parts, the last one first. when: input k is the so many-th that comes, and the k-th that comes is this input.
constexpr uint32_t of_part = total/NN_ORDER;
static_assert(total%NN_ORDER == 0);
constexpr uint32_t when(uint32_t k) { return (NN_ORDER-1-k/of_part)*of_part+k%of_part; }

constexpr uint32_t each = NN_EACH;                      // tiles of the line on a core
constexpr uint32_t operands = NN_ACT == 3 ? 2 : 1;      // columns of weights that make one of the output. They stand side by side
constexpr uint32_t columns = NN_COLUMNS;                // of weights for a core
constexpr uint32_t width = columns < 8 ? columns : 8;   // of a group. The last one can be narrower
constexpr uint32_t block = NN_BLOCK;                    // rows
constexpr uint32_t tiles = block*width;
// With NN_FOLDS so many cores have the same columns, and each has a part of the inputs, one part on NN_FIRST_ONES cores behind the other, from core NN_FIRST on. The
// cores of the first part add up what the others send them. There is only one line of inputs then. With NN_FAR the outputs belong to other cores: those that
// have the tiles from NN_HOME on of the line that comes out, and NN_BLANKS behind those of the last one, which are zeros.
constexpr uint32_t folds = NN_FOLDS, first_ones = NN_FIRST_ONES;
constexpr uint32_t used(uint32_t input) { return rows[input]/folds; }   // rows of weights that a core multiplies with
constexpr uint32_t blocks(uint32_t input) { return (used(input)+block-1)/block; }

// With an odd number of columns of pairs, two cores beside each other have the pairs together: the last column of the left one, whose number is
// even, is a gate, and its other operand is the first column of the right one. That one sends its sum to the left one. Both have fewer outputs
// than the line has on some core, and send them there.
constexpr bool halves = columns%operands;
constexpr uint32_t outputs(bool left) { return left ? columns/2+1 : columns/2; }

// With NN_RING the memory itself pushes the blocks of a core into a ring of so many bytes in its L1, before the program starts (nn/ahead.py).
// They are all in one buffer then, whose place in the ring the compute kernel sets. With two lines their matrices are one tensor.
#ifndef NN_RING
#define NN_RING 0
#endif

// The memory brings so many blocks, in their order, before the program starts or while it runs, into some memory of the core, if somebody has asked it to (matrix.py: Matrix.expect). The
// processors that move data take these from there, not from GDDR.
#ifndef NN_BROUGHT
#define NN_BROUGHT 0
#endif
static_assert(!NN_BROUGHT || (!NN_RING && columns <= width));

constexpr uint32_t cb_x = 0;                            // and 1: the halves of the input
constexpr uint32_t cb_w(uint32_t input, uint32_t side) { return 2+(NN_RING ? 0 : 2*input+side); }
constexpr uint32_t cb_other = 6;                        // the sums that come from other cores, in FP32
constexpr uint32_t cb_y = 16, cb_gift = 17;             // the outputs, and the sums for another core
}  // namespace dense
