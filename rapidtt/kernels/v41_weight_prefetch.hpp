#pragma once
// Weights that lie in the L1 of a core before the product begins that needs them: rapidtt/v41/weight_prefetch.py. The pages of all of the core's stripes, one behind the other. The product has its
// circular buffer of weights there. Ahead of them is a line with two words: how many pages are there already, for each of the two processors that bring them. Processor 0 has the first
// half of every page, and 1 the second one, as in v41_weight_stream_pipeline.hpp.
#include <cstdint>
namespace stash {
constexpr uint32_t LINE = 64;
}
