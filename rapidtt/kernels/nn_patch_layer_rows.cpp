// The patches of a core for nn_patch_layer.cpp: from GDDR and back, on NoC 0. A page of a, q, k or v has the tiles of one head for a tile of patches.
#include "nn_patch_rows.hpp"

namespace {
constexpr uint32_t cb_a = 0, cb_x = 2, cb_u = 4, cb_there = 11, cb_same = 13, cb_one = 14, cb_turns = 15, cb_out = 16, cb_done = 18;
constexpr bool behind = NN_BEHIND, before = NN_BEFORE;
constexpr uint32_t width = NN_WIDTH, inputs = width+NN_BIAS, heads = NN_HEADS, head = NN_HEAD, inner = NN_INNER;             // tiles, as there
constexpr uint32_t small = NN_SMALL, page = head*small, room = together*NN_ROOM;               // small: bytes of a tile in BFP8
constexpr uint32_t pieces = 8;                      // of x, some columns each. They come one after the other
}

void kernel_main() {
    const Share mine;
    const uint32_t x = common(TENSORS), a = common(TENSORS+1), turns = common(TENSORS+2);
    const uint32_t q = common(TENSORS+3), k = common(TENSORS+4), v = common(TENSORS+5);
    const uint32_t rows_q = common(TENSORS+6), rows_k = common(TENSORS+7);                      // tiles of patches that q has for a head, and k and v
    const uint32_t first = record(mine.group, X), last = record(mine.group, X+1);
    const uint32_t begin = record(mine.group, HEADS), end = record(mine.group, HEADS+1);
    const uint32_t from = heads*mine.group/groups, to = heads*(mine.group+1)/groups;            // the columns of a that come from GDDR
    const uint32_t wide = ((last-first)/2+pieces-1)/pieces*2;                                   // columns of a piece
    if (!mine.count) return;
    [[maybe_unused]] Others others;
    const uint32_t at_a = get_write_ptr(cb_a), at_x = get_write_ptr(cb_x), at_turns = get_write_ptr(cb_turns);

    // What the reads of a pass are for says their transaction ID, so each of them can be awaited alone.
    enum : uint32_t { A = 1, TURNS, PIECE };
    const auto ask_a = [&](uint32_t pass) {
        noc_async_read_set_trid(A);
        for (uint32_t r = 0; r < mine.rows(pass); ++r)
            for (uint32_t c = from, n; c < to; c += n) {
                const uint32_t line = (mine.first+pass*together+r)*(heads/head)+c/head, i = c%head;
                n = head-i < to-c ? head-i : to-c;
                noc_async_read_one_packet(nn::page(a, page, line, i*small), at_a+(r*heads+c)*small, n*small);
            }
        noc_async_read_set_trid(0);
    };
    const auto ask_x = [&](uint32_t pass) {
        const uint32_t row = mine.first+pass*together, rows = mine.rows(pass);
        for (uint32_t c = first, id = PIECE; c < last; c += wide, ++id) {
            noc_async_read_set_trid(id);
            for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t j = c; j < c+wide && j < last; ++j)
                    noc_async_read_one_packet(nn::page(x, tile, (row+r)*width+j), at_x+(r*inputs+j)*tile, tile);
        }
        noc_async_read_set_trid(TURNS);
        for (uint32_t i = 0; i < rows*head && begin < end; ++i) noc_async_read_one_packet(nn::page(turns, tile, row*head+i), at_turns+i*tile, tile);
        noc_async_read_set_trid(0);
    };
    if constexpr (behind) ask_a(0);
    ask_x(0);
    // What stays: tiles for products that add their other factor to DST, and the input of the biases behind a and u
    const uint32_t same = get_write_ptr(cb_same);
    constexpr Ones kinds[] = {DIAGONAL, NONE, NONE, DIAGONAL, DIAGONAL, DIAGONAL, DIAGONAL, ALL, TWO};
    for (uint32_t t = 0; t < 9; ++t) small_ones(same+t*small, kinds[t]);
    diagonal(get_write_ptr(cb_one));

    for (uint32_t pass = 0; pass < mine.passes; ++pass) {
        const uint32_t row = mine.first+pass*together, rows = mine.rows(pass);
        tell(rows);
        if (!rows) continue;
        cb_reserve_back(cb_x, together*inputs);
        if (begin < end) cb_reserve_back(cb_turns, together*head);
        if (pass) ask_x(pass);
        if constexpr (behind) {
            cb_reserve_back(cb_a, room);
            noc_async_read_barrier_with_trid(A);
#ifdef NN_ASKED
            others.ask();
            others.exchange(at_a, heads, from, to, rows, small);
#endif
            cb_push_back(cb_a, room);
        }
        for (uint32_t c = first, id = PIECE; c < last; c += wide, ++id) {
            const uint32_t pairs = (last-c < wide ? last-c : wide)/2;
            noc_async_read_barrier_with_trid(id);
            cb_reserve_back(cb_there, pairs);
            cb_push_back(cb_there, pairs);
        }
        cb_push_back(cb_x, together*inputs);
        if (begin < end) {
            noc_async_read_barrier_with_trid(TURNS);
            cb_push_back(cb_turns, together*head);
        }
        [[maybe_unused]] const auto measure = [&] {                     // as nn_patch_layer.cpp does it with the other groups
#ifdef NN_ASKED
            others.meet(at_x, inputs, first, last, rows);
            others.sums(mine.group, rows);
#endif
        };
        if constexpr (behind) {
            measure();
#ifdef NN_ASKED
            others.meet(get_write_ptr(cb_u), inner, record(mine.group, U), record(mine.group, U+1), rows, small);
#endif
            for (uint32_t c = first; c < last; c += 2) {                // as soon as nothing more is added to them
                cb_wait_front(cb_done, 1);
                for (uint32_t r = 0; r < rows; ++r)
                    for (uint32_t j = c; j < c+2; ++j) noc_async_write(at_x+(r*inputs+j)*tile, nn::page(x, tile, (row+r)*width+j), tile);
                cb_pop_front(cb_done, 1);
            }
            ask_a(pass+1);                                              // u was in its place until now
        }
        if constexpr (before) {
            measure();
            // k and v have room for the patches of all cards, one card behind the other.
            const uint32_t line = *nn::words(common(TENSORS+8))*rows_q+row;
            const auto queries = [&](uint32_t c, uint32_t r) {          // and keys: where tile c of this group goes
                const uint32_t h = begin+c/(2*head), i = c%(2*head);
                return i < head ? nn::page(q, page, h*rows_q+row+r, i*small) : nn::page(k, page, h*rows_k+line+r, (i-head)*small);
            };
            const auto values = [&](uint32_t c, uint32_t r) { return nn::page(v, page, c/head*rows_k+line+r, c%head*small); };
            const auto send = [&](uint32_t c, uint32_t r, auto where) {
                cb_wait_front(cb_out, 2);
                const uint32_t at = get_read_ptr(cb_out);
                const bool both = c%head+1 < head;                      // of the two tiles are in the same page
                noc_async_write(at, where(c, r), (1+both)*small);
                if (!both) noc_async_write(at+small, where(c+1, r), small);
                noc_async_writes_flushed();
                cb_pop_front(cb_out, 2);
            };
            for (uint32_t c = 0; c < 2*head*(end-begin); c += 2)
                for (uint32_t r = 0; r < rows; ++r) send(c, r, queries);
            for (uint32_t c = 0; c < heads && mine.group+1 == groups; c += 2)
                for (uint32_t r = 0; r < rows; ++r) send(c, r, values);
        }
        noc_async_write_barrier();
    }
    noc_async_atomic_barrier();
}
