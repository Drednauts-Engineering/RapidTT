#pragma once

namespace hyper_gates {
constexpr uint32_t streams = 4, width = streams*5120, gate_words = 32;
constexpr uint32_t tile_words = 1024, tiles = width/tile_words;
static_assert(tiles*tile_words == width);

// A 4x16 face strip holds two 4x8 SFPU vectors. Even columns repeat
// [pre, post] on each row. Odd columns hold that row of comb twice so
// rotations within an eight-lane subvector wrap at four columns.
constexpr uint32_t strip = 64, bias_at = strip, scale_at = 2*strip, scratch = 3*strip;
constexpr uint32_t even(uint32_t row, uint32_t lane) { return 16*row+2*lane; }
} // namespace hyper_gates
