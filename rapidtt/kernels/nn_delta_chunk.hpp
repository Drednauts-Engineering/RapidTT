#pragma once
// A chunk of linear attention (nn/delta_chunk.py): what the kernels of its cores have to know. nn_delta.hpp has the state that a slot keeps.
//
// The rows of a chunk are those of one sequence, 32 tokens in a tile, and up to 32 small rows j are a block. What a block does to the state S of
// a value head depends on its own rows alone:
//
//     E = Z-M S     O = Y+N S     S <- exp(-C) S+W^T E
//
//     (I+L) [M Z] = [b d K, b V]     N = d Q-H M     Y = H Z     W_i = exp(C_i-C) k_i     d_j = exp(-C_j)
//
// L_ji = b_j exp(C_i-C_j) (k_j k_i) for i < j, H_ji = exp(C_i-C_j) (q_j k_i) for i <= j. So most of the cores are makers: each takes a tile of tokens
// of one head after the other, whichever is next, and makes these matrices of its blocks, a packet for each. Heads that have the same q and k (fans)
// go together, for that is most of what has to be convolved. And each head has a keeper with its
// S, which fetches the packets in their order and does the three lines above. It has S = exp(-A) S' and adds exp(A+C) W^T E to S', which the packer
// does in L1. Only when A becomes large it multiplies. A block that decays so much that nothing is left of the S before it writes a new one.
//
// The blocks of the last tile of tokens do not come into the state that the slot gets. As behind a step (nn_delta.hpp) their k, e and decays stand beside it:
// so the sequence can go on behind any of these tokens. The makers bring k and the decays there, and the keepers S and e.
//
// Where a card has few heads, their keepers would be the last to be done: a block waits for the one before it. Then a head has several, each with some
// columns of S. The norm of an output takes all of its columns, so they send them to one more core of the head, the finisher, which gives them norm
// and gate, and writes them. All keepers need the most part of a packet. If each of them fetched it from the maker, the wires would not keep up. So only
// the first one does, and the others stand beside it and fetch it from the one before them.
#include "nn_delta.hpp"

namespace delta {
constexpr uint32_t heads = NN_HEADS, cores = NN_GRID, fans = NN_FANS, split = NN_SPLIT;        // split: keepers of a head
constexpr uint32_t wide = value/split;                              // columns of S that a keeper has, in tiles
constexpr uint32_t readers = split > 1 ? split+1 : 1;               // cores of a head that take every packet: the keepers, and then the finisher
constexpr uint32_t takers = split > 1 ? 2 : 1;                      // of these, who fetch it from its maker: the first keeper, and the finisher
constexpr uint32_t makers = cores-heads*readers;
constexpr uint32_t together = NN_TOGETHER;                          // heads that a maker takes together: 1, or all that have the same q and k
constexpr uint32_t tokens = updates == 1 ? 32 : 8, blocks = 32/tokens;         // of a block, and blocks in a tile of tokens
static_assert(updates == 1 || updates == 3);
static_assert(value%split == 0);

// Pieces of work of the makers: tile of tokens `row` for a group of heads. Which one of them, for so many tokens how many
inline uint32_t piece_of(uint32_t row, uint32_t head) { return (row*heads+head)/together; }
inline uint32_t pieces(uint32_t n) { return (n+31)/32*(heads/together); }

// How many blocks n tokens have, and how many of them are in the tile of tokens `row`
inline uint32_t blocks_of(uint32_t n) { return (n+tokens-1)/tokens; }
inline uint32_t blocks_of(uint32_t row, uint32_t n) { return n >= 32*row+32 ? blocks : blocks_of(n-32*row); }
inline uint32_t last_row(uint32_t n) { return (n-1)/32; }           // the tile of tokens that can be taken back

// A packet, in tiles. M is there as -M. The gate has the scale of the norm, if that comes first.
// With three updates a maker can put the eight rows of N and Y below the 24 of M and Z. Then a keeper needs one product, not two.
constexpr bool joined = updates == 3 && split > 1;
constexpr uint32_t at_m = 0, at_n = key, at_w = 2*key, at_z = 3*key, at_y = 3*key+value, at_gate = 3*key+2*value, packet = 3*(key+value);
constexpr uint32_t packets = blocks > 1 ? blocks : 2*together;      // that a core has room for: those of a tile, for the keeper wants them at once
constexpr uint32_t flags = NN_FLAGS;                                // of a keeper: one for each packet that can be under way
static_assert((packets/(together*blocks)+1)*makers*together/heads*blocks+2*blocks <= flags);
constexpr uint32_t waiting = 4;                                     // blocks whose outputs a finisher has room for

// All cores. Two names are the same tiles, for the FPU and for DST.
constexpr uint32_t cb_packet = 16, cb_packet_exact = 17, cb_decays = 4, cb_norm = 22, cb_some = 29, cb_outputs = 31;
// Makers
constexpr uint32_t cb_in = 0, cb_ab = 1, cb_rate = 2, cb_factor = 3, cb_one = 5, cb_q = 6, cb_q_exact = 7, cb_k = 8, cb_v = 9;
constexpr uint32_t cb_products = 10, cb_inverse = 11, cb_solved = 12, cb_count = 13, cb_filter = 14, cb_past = 15, cb_lower = 18;
constexpr uint32_t cb_k_mixed = 26, cb_v_mixed = 27, cb_gates = 28;  // if a token has several updates
constexpr uint32_t cb_keys = 19, cb_sums = 20, cb_k_exact = 23;     // for the slot: k and the decays of the last tile of tokens
// Keepers
constexpr uint32_t cb_s = 18, cb_s_exact = 19, cb_e = 20, cb_w = 21, cb_task = 24, cb_sent = 25, cb_left = 26, cb_turn = 27, cb_final = 28;
constexpr uint32_t cb_errors = 14, cb_stored = 15;                  // for the slot: e of the last tile. And S is on its way to GDDR
// The one that finishes, which also has a cb_count and cb_gates if it is not the keeper
constexpr uint32_t cb_result = 23, cb_wide = 30;

// Semaphores: how often each place for a packet was read, at a maker or a keeper, how many blocks a finisher has from its k-th keeper, and how many of its places are free again
constexpr uint32_t sem_taken(uint32_t place) { return place; }
constexpr uint32_t sem_there(uint32_t k) { return packets+k; }
constexpr uint32_t sem_free = packets+split;

// Tasks of the compute kernel of a keeper, with up to four numbers; A and C in FP32
constexpr uint32_t task_end = 0;
constexpr uint32_t task_clear = 1;
constexpr uint32_t task_fold = 2;                                   // C. The rows that a step has left
constexpr uint32_t task_block = 3;                                  // A before the block, A behind it, what happens to S', which of its tile
constexpr uint32_t stays = 0, taken_up = 1, forgotten = 2;          // S' takes up the A behind the block, or it begins with this block
constexpr uint32_t beside = 3, the_end = 4;                         // the slot gets e. The last block has none behind it that S' would be for
constexpr uint32_t task_state = 4;                                  // A. Now S' is the S for the slot
constexpr uint32_t most_decay = 70 << unit;                         // of A. With that of one more block it is less than 88: FP32 ends there
constexpr uint32_t enough = 17 << unit;                             // of a block: e^-17 is less than the last digit of what it adds
}  // namespace delta
