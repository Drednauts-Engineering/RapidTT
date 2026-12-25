// The patches of a core for nn_patch_end.cpp from GDDR, and the rows of the tokens back, on NoC 0.
#include "nn_patch_rows.hpp"

namespace {
constexpr uint32_t cb_x = 0, cb_moves = 2, cb_h = 3, cb_u = 4, cb_order = 9, cb_out = 16;
constexpr uint32_t width = NN_WIDTH, own = widest(width), cell = NN_CELL, joins = NN_JOINS;              // own: tiles of a row that have room
constexpr uint32_t outputs[] = {NN_OUTPUTS0, NN_OUTPUTS1, NN_OUTPUTS2}, wide = outputs[joins-1], page = 64*wide, piece = 128;     // bytes

// Tile s of row j: patch 4m+j of its 32 is that of token 8s+m.
inline void moves(uint32_t at) {
    nn::word* w = nn::words(at);
    for (uint32_t i = 0; i < cell*cell*tile/4; ++i) w[i] = 0;
    for (uint32_t j = 0; j < cell; ++j)
        for (uint32_t s = 0; s < cell; ++s)
            for (uint32_t m = 0; m < 32/cell; ++m) {
                const uint32_t row = 32/cell*s+m, column = cell*m+j;
                reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at)[(j*cell+s)*1024+(row/16*2+column/16)*256+row%16*16+column%16] = 0x3f80;
            }
}
}  // namespace

void kernel_main() {
    const Share mine;                               // tiles of tokens
    const uint32_t x = common(TENSORS), order = common(TENSORS+1), out = common(TENSORS+2);
    const uint32_t first = part(width, mine.group), last = part(width, mine.group+1);
    if (!mine.count) return;
    [[maybe_unused]] Others others;
    one(get_write_ptr(cb_h)), one(get_write_ptr(cb_u));
    cb_reserve_back(cb_moves, cell*cell);
    moves(get_write_ptr(cb_moves));
    nn::settle(get_write_ptr(cb_moves)+cell*cell*tile-4);
    cb_push_back(cb_moves, cell*cell);
    const uint32_t notes = get_write_ptr(cb_order);
    for (uint32_t pass = 0; pass < mine.passes; ++pass) {
        const uint32_t row = mine.first+pass, rows = mine.rows(pass);
        tell(rows);
        if (!rows) continue;
        const auto ask = [&](uint32_t r) {
            cb_reserve_back(cb_x, own);
            uint32_t to = get_write_ptr(cb_x);
            for (uint32_t c = first; c < last; ++c, to += tile) noc_async_read(nn::page(x, tile, (cell*row+r)*width+c), to, tile);
        };
        noc_async_read(nn::page(order, 128, row), notes, 128);
        ask(0);
        for (uint32_t r = 0; r < cell; ++r) {
            noc_async_read_barrier();
            cb_push_back(cb_x, own);
            if (NN_DOUBLE && r+1 < cell) ask(r+1);          // otherwise there is room only when the sums have come and the norm is done
#ifdef NN_ASKED
            others.sums(mine.group, 1);
#endif
            if (!NN_DOUBLE && r+1 < cell) ask(r+1);
        }
        invalidate_l1_cache();
#ifdef NN_ASKED
        others.meet(get_write_ptr(cb_h)+tile, width, first, last, cell);
        for (uint32_t i = 0; i+1 < joins; ++i)
            others.meet(get_write_ptr(i%2 ? cb_h : cb_u)+tile, outputs[i], part(outputs[i], mine.group), part(outputs[i], mine.group+1), 1);
        if constexpr (NN_NORMED) others.sums(mine.group, 1);
#endif
        for (uint32_t c = part(wide, mine.group); c < part(wide, mine.group+1); c += 2) {
            cb_wait_front(cb_out, 2);
            const uint32_t from = get_read_ptr(cb_out);
            for (uint32_t t = 0; t < 32; ++t)       // a page is a token. Some rows have none
                if (nn::words(notes)[t] != none) noc_async_write(from+t*piece, nn::page(out, page, nn::words(notes)[t], 64*c), piece);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, 2);
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
