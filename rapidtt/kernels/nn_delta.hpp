#pragma once
// Linear attention (nn/delta.py): what it computes, and what a slot keeps between its steps (nn_delta_step.hpp) and its chunks (nn_delta_chunk.hpp).
//
// A token makes `updates` small rows. Its decay counts in the first of them, its query in the last. Up to 32 small rows j of one run are
// a block. S is the state before them, C_j >= 0 their decay so far, D_ji = exp(C_i-C_j):
//
//     e_j = b_j (v_j - exp(-C_j) k_j S - sum over i < j of D_ji (k_j k_i) e_i)
//     o_j = exp(-C_j) q_j S + sum over i <= j of D_ji (q_j k_i) e_i
//     S  <- exp(-C) S + sum over i of exp(C_i-C) k_i e_i       C: of the last row
//
// The products go through the FPU, which sees 11 bits of its inputs. What stays in S does not: it is decayed and added to in DST.
//
// What a slot keeps, for every head a page of each:
//   conv     the last `ring` rows of the projections, by position: q, k, v behind each other for every small row, `record` tiles wide, in BF16
//   matrix   head: position before which S has everything, number of small rows kept since then, their C_j (fixed point)
//            these rows, 32 of them in the rows of tiles: those of k, then those of e, FP32. The next step or chunk takes over those that were
//            accepted, and forgets the others. Rows that nobody has kept are anything, also not a number
//            S [key, value] in tiles. With position 0 it is zero, whatever stands there
namespace delta {
constexpr uint32_t rows = NN_ROWS, updates = NN_UPDATES;            // rows of the step
constexpr uint32_t key = NN_KEY, value = NN_VALUE;                  // tiles
constexpr uint32_t record = 2*key+value, state = key*value;
constexpr uint32_t taps = 4, ring = 36, step = 32;                  // step: rows that can be taken back

constexpr uint32_t raw_bytes = 64*record*updates;                   // of a token in the ring
constexpr uint32_t kept_tiles = key+value;                          // of 32 small rows that a slot keeps
constexpr uint32_t head_bytes = 64+4*step*updates, state_at = head_bytes+step*updates/32*4096*kept_tiles;
constexpr uint32_t kept_at(uint32_t j) { return head_bytes+j/32*4096*kept_tiles; }          // the tiles that have small row j
constexpr uint32_t page_bytes = state_at+4096*state;
static_assert(head_bytes%64 == 0);

// A decay so far is a number of 2^-19. More than e^-50 a token is nothing.
constexpr uint32_t unit = 19;
constexpr uint32_t never = 0x45000000;                              // 2048.f: more than any C

// How far each processor is, by the clock of its core, for tests/test_nn_delta.py: [what, when] in 256 words for each. NN_STAMPS - 1 is the
// number of the common argument with their address. Without it nothing of this is there.
#ifdef NN_STAMPS
inline uint32_t stamp_at = 0, stamp_end = 0;
inline void stamps(uint32_t processor) {
    stamp_at = get_common_arg_val<uint32_t>(NN_STAMPS-1)+1024*processor;
    stamp_end = stamp_at+1016;
}
inline void stamp(uint32_t what) {
    if (stamp_at == stamp_end) return;
    const auto to = reinterpret_cast<volatile uint32_t*>(stamp_at);
    to[0] = what, to[1] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L), to[2] = 0;
    stamp_at += 8;
}
#else
inline void stamps(uint32_t) {}
inline void stamp(uint32_t) {}
#endif
}  // namespace delta
