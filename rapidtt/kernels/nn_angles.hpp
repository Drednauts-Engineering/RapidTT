#pragma once
#include <cstdint>
// cos and sin of the angles by which the rows of a step turn (nn/attention.py, Angles). Core i makes them for run i: four tiles in FP32, first the
// cos of the 64 pairs, then the sin. The rows of the run stand there one below the other, and again and again as the queries of the heads do
// (past::places). The angle of position 32a+b is that of 32a, which has a page of a table in GDDR, and that of b, of which there are 64.
namespace angles {
constexpr uint32_t cb_near = 0, cb_far = 1, cb_out = 16;
constexpr uint32_t half_bytes = 64;                         // of a row in a face
constexpr uint32_t halves = 8;                              // of a row of these tiles, two in each
}  // namespace angles
