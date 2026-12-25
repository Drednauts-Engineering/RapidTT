#pragma once

namespace sample {
constexpr bool check = SAMPLE_CHECK, merge = SAMPLE_MERGE;
constexpr uint32_t width = SAMPLE_WIDTH, parts = SAMPLE_PARTS;
constexpr uint32_t span = (width+64*parts-1)/(64*parts)*64;             // of a window: together they reach over the row
constexpr uint32_t row_bytes = parts*8;
static_assert(width%16 == 0 && (merge || span <= width) && span <= 1024);
static_assert(parts%32 == 0 && row_bytes <= 4096);
} // namespace sample
