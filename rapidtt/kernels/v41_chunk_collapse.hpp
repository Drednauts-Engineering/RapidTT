#pragma once

namespace hyper_streams {
enum class Mode { Collapse, Head, Residual, ResidualCollapse, Normalize };
constexpr Mode mode = Mode::RAPIDTT_STATE_MODE;
constexpr bool update = mode == Mode::Residual || mode == Mode::ResidualCollapse;
constexpr bool collapse = mode == Mode::Collapse || mode == Mode::Head || mode == Mode::ResidualCollapse;
constexpr uint32_t streams = 4, bands = RAPIDTT_STATE_BANDS, norm_bands = RAPIDTT_STATE_NORM_BANDS;
constexpr uint32_t width = bands*64, partials = bands*16, norm_cols = width/norm_bands;
#ifdef RAPIDTT_STATE_WIDE
constexpr uint32_t span = 5;
static_assert((mode == Mode::ResidualCollapse || mode == Mode::Collapse || mode == Mode::Residual) && norm_cols == 64*span);
#else
constexpr uint32_t span = 1;
#endif
constexpr uint32_t inputs = mode == Mode::Normalize || span>1 ? 2 : 1;
constexpr uint32_t outputs = span>1 ? 2 : 1, lanes = 2*span;
constexpr uint32_t mix_bands = bands/span, mix_bytes = span*64*4;

// One mix tile in 4x16 bands. Band k is vectors 2k, 2k+1 in DEST.
// H occupies 0..3. The original gate row is staged in the unused output area.
constexpr uint32_t band_bytes = 64*4;
// Wide layout: 2 input and 2 output tiles. A 64-word band is still
// one even/odd vector pair. PACK starts at tile 2 for a wide result.
constexpr uint32_t branch = 4, updated = span == 1 ? 6 : 32;
constexpr uint32_t gates = span*5;
constexpr uint32_t collapsed = updated+streams*span, squares = collapsed+span;
constexpr uint32_t pack_first = span == 1 ? 0 : 2;
constexpr uint32_t coeff_at = span == 1 ? updated : gates+1;
static_assert((coeff_at+1)*64 <= inputs*1024);
constexpr uint32_t pre = 0, post = 1, comb = 2;
static_assert(squares+span <= (pack_first+outputs)*16);

// The normalization task receives [x, gamma, partials] and packs x in place.
static_assert(norm_cols*norm_bands == width && norm_cols%64 == 0 && partials%64 == 0);
static_assert(norm_cols <= 1024 && 2*norm_cols + partials <= 2048);
} // namespace hyper_streams
