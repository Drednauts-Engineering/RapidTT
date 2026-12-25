// The patches of a core for nn_patch_start.cpp from GDDR, and x back, on NoC 0.
#include "nn_patch_rows.hpp"

namespace {
constexpr uint32_t cb_in = 0, cb_places = 2, cb_h = 3, cb_out = 16;
constexpr uint32_t inputs = NN_INPUTS, pixels = NN_PIXELS, table = inputs-pixels-1, width = NN_WIDTH;             // tiles
constexpr uint32_t near = 4, page = 32*near*4;      // a patch has as many places: a row of the table, and how much it takes of it, in BF16

// The numbers of the places of 32 patches in the tiles at `to`, or zeros there.
inline uint32_t fill(uint32_t places, uint32_t to, bool zeros, uint32_t last = 0) {
    const auto from = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(places);
    for (uint32_t p = 0; p < 32; ++p)
        for (uint32_t i = 0; i < near; ++i) {
            const uint32_t row = from[2*(p*near+i)], share = from[2*(p*near+i)+1];
            const uint32_t at = row/32*1024+(p/16*2+row/16%2)*256+p%16*16+row%16;
            if (share) {
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to)[at] = zeros ? 0 : share;
                last = to+2*at;
            }
        }
    return last;
}
}  // namespace

void kernel_main() {
    const Share mine;
    const uint32_t x = common(TENSORS), from = common(TENSORS+1), places = table ? common(TENSORS+2) : 0;
    const uint32_t first = record(mine.group, X), last = record(mine.group, X+1);
    if (!mine.count) return;
    [[maybe_unused]] Others others;
    const uint32_t at_in = get_write_ptr(cb_in), notes = get_write_ptr(cb_places);
    for (uint32_t r = 0; r < together; ++r) {
        one(at_in+(r*inputs+inputs-1)*tile);
        if constexpr (NN_BIAS) one(get_write_ptr(cb_h)+(r*(width+1)+width)*tile);
        for (uint32_t b = 0; b < table*tile; b += MEM_ZEROS_SIZE)
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), at_in+(r*inputs+pixels)*tile+b, MEM_ZEROS_SIZE);
    }
    for (uint32_t pass = 0; pass < mine.passes; ++pass) {
        const uint32_t row = mine.first+pass*together, rows = mine.rows(pass);
        tell(rows);
        if (!rows) continue;
        cb_reserve_back(cb_in, together*inputs);
        for (uint32_t r = 0; r < rows; ++r) {
            if (table && pass) fill(notes+r*page, at_in+(r*inputs+pixels)*tile, true);              // those of the last pass
            for (uint32_t c = 0; c < pixels; ++c) noc_async_read(nn::page(from, tile, (row+r)*pixels+c), at_in+(r*inputs+c)*tile, tile);
        }
        for (uint32_t r = 0; r < rows && table; ++r) noc_async_read(nn::page(places, page, row+r), notes+r*page, page);
        noc_async_read_barrier();
        invalidate_l1_cache();
        uint32_t written = 0;
        for (uint32_t r = 0; r < rows && table; ++r) written = fill(notes+r*page, at_in+(r*inputs+pixels)*tile, false, written);
        if (written) nn::settle(written & ~3u);
        cb_push_back(cb_in, together*inputs);
#ifdef NN_ASKED
        if constexpr (NN_NORMED) others.sums(mine.group, rows);
#endif
        for (uint32_t c = first; c < last; c += 2) {
            cb_wait_front(cb_out, 2*rows);
            uint32_t at = get_read_ptr(cb_out);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t j = c; j < c+2; ++j, at += tile) noc_async_write(at, nn::page(x, tile, (row+r)*width+j), tile);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 2*rows);
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
