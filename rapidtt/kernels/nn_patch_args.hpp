#pragma once
// The cores of a program of nn/patches.py, and the arguments of its kernels. All of them get the same.
//
// Every group of cores has all rows of patches and computes some of the columns: one group all of them, two, three or five groups a part each. The
// cores of group g are NN_APART*g, NN_APART*g+1, ... Those with the same place in their groups have the same rows. The weights of a group come from
// two cores that compute nothing: the last one of the group and the first one, in two corners of its rectangle, so that the multicasts stay in it
// (tests/test_multicast.py). Or, if there are cores behind all groups, the last ones of all, two for each group. Behind the arguments for all, each
// group has a record.
#include <cstdint>

namespace patch {
constexpr uint32_t groups = NN_GROUPS;
constexpr bool inside = groups*NN_APART > NN_LAST;
constexpr uint32_t sources = 2;
constexpr uint32_t source(uint32_t group, uint32_t which) {
    return inside ? which ? NN_APART*group : NN_APART*(group+1)-1 : NN_LAST-sources*group-which;
}
constexpr uint32_t group_of(uint32_t core) { return core/NN_APART; }                                   // of one that computes
constexpr uint32_t worker(uint32_t core) { return core%NN_APART-inside; }                              // its number among those that compute
// Where the columns of a group begin, as cut() of nn/patches.py says, and how many a group has at most
constexpr uint32_t part(uint32_t columns, uint32_t group) { return columns/2*group/groups*2; }
constexpr uint32_t widest(uint32_t columns) { return (columns/2+groups-1)/groups*2; }
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
enum : uint32_t {
    ROWS, PASSES, ACTIVE,               // tiles of patches, passes, and the cores of a group that have a part of the patches
    BEFORE,                             // tiles of patches that another program computes: these are behind them
    EPSILON, WEIGHTS, TENSORS           // of the norms; the addresses of the weights, and of what else is in GDDR
};
enum : uint32_t {                       // a record
    FIRST, LAST,                        // the rectangle of the cores
    BLOCKS, TILES,                      // of weights in a pass
    X, U = X+2, HEADS = U+2,            // what it computes, the first one and the one behind the last: columns of x and of u, and heads with queries
    PIECES = HEADS+2                    // where its weights are among those of the program: NN_PIECES times the first tile and how many
};
inline uint32_t record(uint32_t group, uint32_t i) { return common(NN_COMMONS-(PIECES+2*NN_PIECES)*(groups-group)+i); }
}  // namespace patch
