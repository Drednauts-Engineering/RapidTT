#pragma once
// What n-gram rows add to four residual streams (nn/ngrams.py): what the kernels of both kinds of cores have to know.
//
// Line cores, one for 32 columns of every stream s, have the streams h. For the products key[s] and value of the n-gram rows:
//   gate[s] = sigmoid(root of the size, with the sign, of norm(key[s]).norm(h[s])/root(hidden))
//   h[s] += gate[s] value + silu(convolution of norm(gate[s] value) over the rows t, t-step, t-2 step, ...)
// The root adds up what the line cores have of the products of a row, and tells all of them the gates, and gate over rms(gate value).
//
// A slot keeps the normed values of the last step and of the rows that the convolution sees before it. So the next step finds what it
// needs whichever of those rows it goes on behind: the page of a line core begins with the position of the first row of the last step.
#include <cstdint>
namespace ngrams {
constexpr uint32_t streams = 4, height = NN_ROWS, most = NN_MOST, groups = height/4, parts = NN_PARTS, root = parts;
constexpr uint32_t taps = 4, step = NN_STEP, before = (taps-1)*step;
constexpr uint32_t row_bytes = streams*64, head = 64;   // of a page: the values of a row in BF16, and what stands before the rows

constexpr uint32_t cb_state = 0, cb_key = 1, cb_value = 2, cb_scales = 3, cb_taps = 4, cb_factors = 5, cb_parts = 6, cb_one = 7;
constexpr uint32_t cb_past = 8, cb_window = 9;
constexpr uint32_t cb_kept = 16, cb_part = 17, cb_result = 18, cb_normed = 19;
constexpr uint32_t sem_parts = 0, sem_factors = 1;
}  // namespace ngrams
