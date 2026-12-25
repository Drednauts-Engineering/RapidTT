#pragma once
// A row of numbers in BF16 inside of tiles, for kernels that move single rows. 32 columns are 64 bytes.
#include "nn_io.hpp"

namespace rows {
constexpr uint32_t half = 32, whole = 64, tile = 2048;              // bytes: 16 and 32 columns of a row, a tile of 32 rows
constexpr uint32_t NONE = 0xffffffff;                               // position of a row that is not there

// Where the left half of a row is in a tile of 32 rows, or of 8. The right half is a face further.
constexpr uint32_t left(uint32_t row, uint32_t height) { return height == 32 ? (row/16*32+row%16)*half : row*half; }
constexpr uint32_t face(uint32_t height) { return (height == 32 ? 16 : 8)*half; }

inline void copy(uint32_t to, uint32_t from, uint32_t bytes) {
    const auto a = nn::words(to), b = nn::words(from);
    for (uint32_t i = 0; i < bytes/4; ++i) a[i] = b[i];
}
inline void put(uint32_t tiles, uint32_t height, uint32_t row, uint32_t from) {
    copy(tiles+left(row, height), from, half);
    copy(tiles+left(row, height)+face(height), from+half, half);
}
inline void take(uint32_t tiles, uint32_t height, uint32_t row, uint32_t to) {
    copy(to, tiles+left(row, height), half);
    copy(to+half, tiles+left(row, height)+face(height), half);
}
inline void clear(uint32_t tiles, uint32_t height, uint32_t row) {
    for (uint32_t i = 0; i < half/4; ++i) nn::words(tiles+left(row, height))[i] = nn::words(tiles+left(row, height)+face(height))[i] = 0;
}
}  // namespace rows
