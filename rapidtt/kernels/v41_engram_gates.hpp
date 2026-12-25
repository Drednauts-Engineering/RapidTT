#pragma once
#ifndef RAPIDTT_ENGRAM_FUSED
#define RAPIDTT_ENGRAM_FUSED 0
#endif
#ifndef RAPIDTT_ENGRAM_ROW_MODE
#define RAPIDTT_ENGRAM_ROW_MODE 1
#endif

namespace engram_gates {
constexpr uint32_t width = RAPIDTT_ENGRAM_WIDTH, streams = RAPIDTT_ENGRAM_STREAMS;
constexpr bool update = RAPIDTT_ENGRAM_UPDATE;
constexpr bool fused = RAPIDTT_ENGRAM_FUSED;
constexpr bool row_mode = RAPIDTT_ENGRAM_ROW_MODE;
constexpr uint32_t tile = 1024, stripes = width / tile, strip = 64;
constexpr uint32_t inputs = 3;  // [state, key, weight] or [state, value, strips]
static_assert(width == 5120 && stripes == 5 && streams == 4 && stripes * strip <= tile);
}  // namespace engram_gates
