#pragma once
#include <cstdint>
// Keys and values of a chunk go into the cache (nn/attention.py, Attention.keep). Keys get their norm, and in some layers they turn by their position.
// In a draft model (NN_BLOCK) their numbers have factors, behind the norm.
//
// A piece is a row of tiles of a KV head, 32 rows of 128 numbers in four tiles. All pieces of a chunk, row of tiles after row of tiles and in each of
// them the keys of all heads before the values, are divided evenly over NN_AMONG cores. Behind the last row of a chunk there are none: nobody looks at
// what would be there.
namespace keep {
constexpr uint32_t kv = NN_KV;                              // heads on this card
constexpr uint32_t bf16 = 2048, fp32 = 4096, bfp8 = 1088;   // bytes of a tile
constexpr bool turned = NN_TURNED;                          // keys turn. cos and sin of its rows come with the first key of these rows on a core

struct Share {
    uint32_t first, end;
    Share(uint32_t core, uint32_t rows) {
        const uint32_t all = (rows+31)/32*2*kv;
        first = core*all/NN_AMONG, end = (core+1)*all/NN_AMONG;
    }
};

struct Piece {
    uint32_t row, head;
    bool value;
    explicit Piece(uint32_t n) : row(n/(2*kv)), head(n%kv), value(n/kv%2) {}
};

constexpr uint32_t cb_x = 0;                                // pieces of the projections
constexpr uint32_t cb_turn = 1;                             // cos and sin of a row of tiles, two tiles of each
constexpr uint32_t cb_factors = 2;                          // of the numbers of a key, in every row
constexpr uint32_t cb_normed = 3;                           // a key that has not turned yet
constexpr uint32_t cb_old = 4;                              // what the cache has where a chunk ends within a tile
constexpr uint32_t cb_kept = 16;                            // keys and values in BFP8
}  // namespace keep
