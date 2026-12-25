#pragma once
// What the draft layer reads of the streams (nn/entry.py): the four streams of a row, normed together. All of it happens on the cores of the
// line, one for 32 columns. No core needs another one: the norm of a stream stands behind the streams (nn_gated.hpp), and the norm of all
// of them follows from the four.
//
// The four streams of up to 8 rows stand in one tile, stream s in the rows 8s..8s+7. With more rows every stream has a tile, and a line.
namespace entry {
constexpr uint32_t streams = 4, height = NN_HEIGHT, tiles = height == 8 ? 1 : streams;
constexpr uint32_t cb_state = 0, cb_scale = 1, cb_room = 2, cb_tokens = 3, cb_sums = 4;        // cb_sums: and the next, one for each tile
constexpr uint32_t cb_normed = 16, cb_start = 16;       // cb_normed: likewise
constexpr uint32_t tile_of(uint32_t s) { return height == 8 ? 0 : s; }
constexpr uint32_t row_of(uint32_t s, uint32_t r) { return height == 8 ? 8*s+r : r; }
}  // namespace entry
