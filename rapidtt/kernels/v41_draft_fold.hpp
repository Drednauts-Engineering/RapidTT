#pragma once

// draft_fold.py: sums and conversions of whole rows, a task for each DRAFT_COLS columns.
namespace draft {
enum class Mode { Embed, Mean, Experts };
constexpr Mode mode = Mode::DRAFT_FOLD;
constexpr bool embed = mode == Mode::Embed, mean = mode == Mode::Mean;
constexpr uint32_t width = 5120, cols = DRAFT_COLS;
constexpr uint32_t terms = embed ? 1 : 4;
constexpr uint32_t bands = width/cols, bytes = cols*4;
static_assert(cols%64 == 0 && width%cols == 0 && cols*terms <= 1024);
static_assert(mode != Mode::Experts || (cols*terms+16 <= 1024 && 2048%bytes == 0));
} // namespace draft
