#pragma once
// The streams behind a chunk, for the draft layer (nn/entry.py). They take what the last part of the trunk gives, and then a row of all four has one norm:
//
//     h[s] <- h[s]+take[s] y              n[s] = h[s] scale[s]/rms(all h of the row)
//
// A core has whole rows: 32 of them are a tile for each 32 columns of every stream. So no core needs another one. It adds y, block after block as
// the memory gives them, and adds up the squares. The rows stay in its L1 until 1/rms is there.
#include <cstdint>

namespace entry {
constexpr uint32_t streams = 4, parts = NN_PARTS, tall = NN_TALL;       // tiles: of a stream, and rows of this card
constexpr uint32_t block = 8, blocks = parts/block, ahead = 2;          // places in a block, one in each bank of the memory. And blocks on their way
static_assert(parts%block == 0);

// A place is 32 columns of all streams: the tiles 4c+s.
constexpr uint32_t cb_h = 0, cb_y = 1;                                  // from GDDR, a block
constexpr uint32_t cb_take = 2, pages = 256;                            // of 32 rows, as in nn_gated_chunk.hpp: its tile has a page for 16 bytes
constexpr uint32_t cb_scale = 3, scales = parts*streams/32;             // that of stream s and place c is row 4(c%8)+s of tile c/8
constexpr uint32_t cb_nothing = 4;                                      // a tile of zeros
constexpr uint32_t cb_new = 16, cb_factor = 17, cb_normed = 18;         // h, of a whole row of tiles; 1/rms, in all columns; n, a block
}  // namespace entry
