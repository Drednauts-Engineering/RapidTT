#pragma once
// A step of the linear attention (nn/delta.py), for its three kernels. nn_delta.hpp says what is computed and what a slot keeps.
//
// A core has the value head i%heads, i being its number, and of every `lanes` runs of a step that with the number i/heads. It takes its runs
// one after the other, and of a run up to `tokens_of_pass` tokens at a time. The state S that it reads is that before some
// row. The small rows i since then, up to 32, are the window: their k_i and e_i are in tiles, C_i is their decay so far, C that of the last. S is
// written only if the window is full. It takes them all then, and the window begins again: a "fold".
//
// S comes last from the GDDR. So the rows are solved for it before it is there, and it is needed for one product only. A token has `span` rows r
// of a tile: its small rows, and behind them its query. x_r is k or q; b_r beta, or 1 for a query; c_r the decay since the last row of the window.
//
//     X_r = x_r                - sum over the small rows i < r of b_i (x_r x_i) X_i
//     W_ri = exp(C_i-C) (x_r k_i) - sum over i' < r of b_i' (x_r x_i') W_i'i                      for the rows i of the window
//     Y_r = v_r, 0 for a query - sum over i < r of exp(c_i-c_r) b_i (x_r x_i) Y_i
//     A_r = b_r exp(-c_r) (exp(-C) X_r S + W_r E) - b_r Y_r             the output for a query, -e_r for a small row
//
// In memory a token is `wide` pieces of 32 numbers: q k v for every small row, of which only the last q counts, and z, the gate. So it is a
// tile, or half a one, and the products of the convolution are as many as there are tokens. There a vector of the SFPU has 32 columns of one row.
#include "nn_delta.hpp"

namespace delta {
constexpr uint32_t span = updates == 1 ? 2 : 4, tokens_of_pass = 16/span;
constexpr uint32_t wide = updates*record+value, piece_bytes = 64;           // in BF16
constexpr uint32_t raw_pages = (taps-1+rows)*wide;                          // of cb_raw: a run, and the three rows before it
constexpr uint32_t ahead = NN_AHEAD;                                        // runs that a core has room for: 2 if it can get several, or else 1
static_assert(updates < span && 32%wide == 0 && key%2 == 0 && value%2 == 0);
constexpr bool is_query(uint32_t r) { return r%span == span-1; }
constexpr uint32_t row_of(uint32_t j) { return j/updates*span+j%updates; }  // where small row j is in a tile

// Buffers that only one side fills. A page of 64 bytes in cb_raw lets a tile begin at any row.
constexpr uint32_t cb_raw = 0, cb_taps = 1, cb_rates = 5, cb_decay = 6, cb_scale = 8, cb_state = 9, cb_state_exact = 10, cb_pairs = 11, cb_errors = 12;
constexpr uint32_t cb_turned = 13, cb_out = 16, cb_factors = 17, cb_kept = 18, cb_job = 24, cb_head = 26, cb_folded = 27, cb_piece = 29;
constexpr uint32_t cb_keys = 19, cb_parts = 20, cb_coefs = 21;              // x; the pieces after the convolution; X and W. cb_kept: the window
constexpr uint32_t cb_x = 14, cb_xw = 15;                                    // upper halves of cb_keys and cb_coefs, as left operands
constexpr uint32_t cb_here = 22, cb_filed = 23, cb_again = 25, cb_fresh = 28;           // signs: the rows of the line are here; x is; a run is done; S is folded
constexpr uint32_t cb_half = 30, half_state = state/2;                      // sign: the second half of S is here, which comes on NoC 1; tiles

// Of the constants of a head: its number, the factors of the decay, and from here on four tiles of taps and the scale of the norm. The scale is also
// the lower half of the tile in FP32 that begins with the last half of the taps.
constexpr uint32_t steps_at = 320, steps_bytes = 8192+128*value, scale_tile = 3;

// Jobs for the compute kernel: [job_pass, tokens, the first of them in the run], [job_fold, flags], [job_finish, flags]. S is zero; the last of a run
constexpr uint32_t job_end = 0, job_fold = 1, job_pass = 2, job_finish = 3, is_empty = 1, is_last = 4;
constexpr uint32_t job_without_keys = 4, job_keys = 5;  // one pass: lane 0 stops after W, a spare lane solves X while lane 0 goes on to Y

// The tile of the decays, for the SFPU: every number of a row or column is there for the four rows and eight columns of a vector.
//   rows 0..15, columns 0..15      c_r in the even, b_r in the odd ones
//   behind them, rows 0..3, 4..7   c_i and b_i of the columns i, with b_i = 0 for a query; rows 8..11: C
//   rows 16..19                    C-C_i for the columns i of the window, or `never`
//   its last word                  the number of rows of the window
constexpr uint32_t c_columns = 256, b_columns = 256+64, c_last = 256+128, c_window = 512, how_many = 1023;
}  // namespace delta
