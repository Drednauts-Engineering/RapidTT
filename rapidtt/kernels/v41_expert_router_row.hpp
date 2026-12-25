#pragma once

namespace hwroute {
// Word offsets within a single row tile. The first half goes from logits to
// TopK-XL workspace to sorted IDs. Bias becomes unbiased score, then weight.
#ifdef RAPIDTT_ROUTE_DRAFT
constexpr int experts = 128, top = 3, packet = 32;
#else
constexpr int experts = 384, top = 6, packet = 32;
#endif
constexpr int width = 512, weights = width;
// Consecutive SFPU vectors occupy even and odd columns of the same
// four-row strip. Vector 29 starts at packed word 897, not 928.
constexpr int first_word(int vec) { return (vec/2)*64 + vec%2; }
constexpr int status_vec = (weights+experts)/32, reverse_vec = status_vec+1;
constexpr int staging = first_word(reverse_vec+1);
static_assert(staging+packet <= 1024);
} // namespace hwroute
