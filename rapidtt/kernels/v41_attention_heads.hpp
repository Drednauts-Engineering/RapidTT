#pragma once
// Who does what in the one launch of the attention (attention_heads.py), for the 16 heads of a part or for all parts that a card has. These have the same keys and
// values: a core reads a tile of them once and multiplies it for every part. A row has `wide` cores behind each other:
//   all of them            Q times the keys of some panels (next_panel)
//   the first `columns`    the products with `each` columns of the values, including inverse rotation for the last two columns
//   the last `strips`      the softmax of four heads each
// With 18 cores there is one for every column, but 110 cores have only six such rows. Seven and eight rows have 13 cores each. There the cores with
// the columns wait for the softmax of others, and have the time to read two. That is for a single part: more of them need the cores for the softmax.
// Up to three rows have so many cores that none of them does both.
#include <cstdint>

#ifndef RAPIDTT_PARTS
#define RAPIDTT_PARTS 1
#endif
namespace crush {
// For tests/test_v41_attention_heads.py: one line of 32 clocks in local L1 for each processor.
inline void stamp(uint32_t event) {
#ifdef RAPIDTT_CRUSH_STAMPS
#if defined(TRISC_UNPACK)
    constexpr unsigned processor = 2;
#elif defined(TRISC_MATH)
    constexpr unsigned processor = 3;
#elif defined(TRISC_PACK)
    constexpr unsigned processor = 4;
#else
    constexpr unsigned processor = GRAPH_SIDE;
#endif
    auto* log = reinterpret_cast<volatile uint32_t*>(RAPIDTT_CRUSH_STAMPS);
    log[processor * 32 + event] = *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
}

// RAPIDTT_PARTS also sizes the shared L1 slab. A launch for a single piece must not move its planes.
#ifdef RAPIDTT_CRUSH_PIECE
constexpr uint32_t piece = RAPIDTT_CRUSH_PIECE, parts = 1;
static_assert(piece < RAPIDTT_PARTS);
#else
constexpr uint32_t piece = 0, parts = RAPIDTT_PARTS;
#endif
constexpr uint32_t batch = RAPIDTT_CRUSH_BATCH;
constexpr uint32_t each = batch > 6 ? 2 : 1, columns = 16 / each, strips = 4 * parts;
constexpr uint32_t wide = batch > 6 ? 13 : batch > 3 ? 18 : columns + strips, soft = wide - strips;
constexpr uint32_t queries = 16 * batch * parts;        // heads to rotate, of all rows and parts: core i has the i-th, the (i + 110)-th, ...
static_assert(batch * wide <= 110 && columns <= wide && (each == 1 || (parts == 1 && columns <= soft)));
static_assert(strips <= wide - 2);
// Pages of CB2, 5, 18 and 19: a strip with its sinks.
constexpr uint32_t pages = 1 + RAPIDTT_TILED_CHUNKS / 8;

// The panels of keys for which core `col` of a row computes scores: panel `col` for all parts, and behind the panels of all cores one for one part.
constexpr uint32_t next_panel(uint32_t p, uint32_t col) { return parts == 1 ? p + wide : p < wide ? wide + col / parts : ~0u; }
constexpr uint32_t first_part(uint32_t p, uint32_t col) { return p < wide ? 0 : col % parts; }
constexpr uint32_t count_parts(uint32_t p) { return p < wide ? parts : 1; }
}  // namespace crush

// for (j = 0; j < n; ++j), for the parts of a card. One part has no loop: a card with one gets the same machine code as if the kernel were written for it.
#if RAPIDTT_PARTS == 1 || defined(RAPIDTT_CRUSH_PIECE)
#define CRUSH_EACH(j, n) constexpr uint32_t j = 0;
#else
#define CRUSH_EACH(j, n) for (uint32_t j = 0; j < (n); ++j)
#endif
