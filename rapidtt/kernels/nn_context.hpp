#pragma once
#include "nn_line.hpp"
#include "nn_past.hpp"
// The keys and values that a draft model has of the text (nn/context.py): what the kernels of its cores have to know.
//
// Core c has KV head c % kv of layer c / kv. Its keys and values are four tiles each in the line x, those of a head beside each other.
namespace context {
constexpr uint32_t rows = line::rows, kv = NN_KV;
constexpr uint32_t cb_key = 0, cb_value = 1;                // from the line
constexpr uint32_t cb_factors = 2;                          // of the numbers of a key, in every row
constexpr uint32_t cb_turn = 3;                             // cos and sin of every row of the step, one below the other
constexpr uint32_t cb_normed = 4;                           // keys that have not turned yet
constexpr uint32_t cb_lines = 5;                            // room for the writer
constexpr uint32_t cb_out = 16;                             // keys and values in BFP8
}  // namespace context
