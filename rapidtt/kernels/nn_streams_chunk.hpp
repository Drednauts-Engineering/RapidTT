#pragma once
// A chunk of the residual streams (nn/streams.py): how its cores share the work. NN_SPLIT of them, a team, take a row of tiles together, each some
// of its columns, in eights. Each adds up the squares of its part of the mix and tells the others. So all of them know the norms.
#include "nn_streams.hpp"

namespace streams {
constexpr uint32_t split = NN_SPLIT, teams = NN_TEAMS, columns = NN_COLUMNS, eights = parts/columns;
constexpr uint32_t most = (eights+split-1)/split*columns;               // columns that a core has room for
constexpr bool kept = NN_KEPT;                                          // whether anybody wants the streams, or only what is read of them
constexpr uint32_t given = NN_START ? 1 : count+1;                      // tiles of a column that come in
static_assert(split <= 8);                                              // so many sums fit into DST

constexpr uint32_t cb_in = 0, cb_scales = 1, cb_mixes = 2, cb_squares = 3, cb_rms = 4;
constexpr uint32_t cb_all = 5;                                          // the sums of the squares from the whole team
constexpr uint32_t cb_out = 16, cb_lines = 17;                          // and 18: those of the second read, which can have another format

struct Share {                                                          // of core i: its rows and its columns of tiles
    uint32_t row, tall, first, wide;
    explicit Share(uint32_t i): row(i/split*NN_TALL/teams), tall((i/split+1)*NN_TALL/teams-row), first(i%split*eights/split*columns),
                                wide((i%split+1)*eights/split*columns-first) {}
};
}  // namespace streams
