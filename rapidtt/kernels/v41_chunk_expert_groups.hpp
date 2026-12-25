#pragma once
// How many stripes of an expert are in L1 at once, and where: for both v41_chunk_expert_products_io.cpp and v41_chunk_expert_products_compute.cpp.
namespace u4 {
// Down: a core computes four, and a pass over a panel of X is for all that are there. With one panel they come one by one, for the first one can begin. The weights
// of a compact expert are made here: while the products of two stripes run, the packets of the next two come. With many panels a second pass takes longer than that.
constexpr uint32_t down(uint32_t panels, bool made) { return panels == 1 ? 1 : made && panels < EXPERTS_TI_ALL ? 2 : 4; }
// Stripes of an expert that are there at once: two for a pass over a panel of X, or all four that a core computes, so that every panel comes only once.
constexpr uint32_t held(uint32_t panels, uint32_t fmt) { return panels > 1 && fmt == 2 ? 4 : 2; }
// Pages that a stripe takes of the ring for the weights, which has 1,280 of 320 bytes, a BFP2 tile. Two stripes of BFP4 tiles (576 bytes) lie behind each
// other from its beginning on, and take all of it.
constexpr uint32_t ring_pages(uint32_t fmt) { return fmt == 2 ? 320 : 640; }
}  // namespace u4
