#include "api/dataflow/dataflow_api.h"

// speed_gddr microbenchmark: GDDR -> L1 weight streaming in the projection page pattern.
// One program, two movers per worker (side 0 = RISCV_0/NoC0, side 1 = RISCV_1/NoC1),
// each running this file. Nothing is computed or consumed: the point is how fast
// pages reach L1 for a request shape (size, outstanding window, transaction ids).
// Never used by the engine.
//
// Compile args: TensorAccessorArgs(weights), TensorAccessorArgs(results).
// Runtime args per mover:
//   0 side          1 weights base    2 page bytes     3 results base   4 result row (128 B)
//   5 first page    6 units (pages)   7 blocks/stripe  8 stripe stride  9 page step in a stripe
//  10 pages/request 11 parts/request 12 owner         13 window (requests)  14 depth (windows)
//  15 check
// A "unit" is one page of the sequence page(u) = first + (u/blocks)*stride + (u%blocks)*step
// (blocks 0: first + u*step). A request covers req_units consecutive units (only contiguous
// in one bank when step == 8, blocks == 0) and is cut into `parts` equal pieces, each one NoC
// read. owner: 0 side 0 reads all, 1 side 1 reads all, 2 alternate by block parity (the BFP
// reader), 3 piece parity (the BF16 half reader), 4 alternate by request.
// A window is `window` requests; the mover keeps `depth` windows in flight. depth 1 is one
// plain barrier per window, depth > 1 tags each window with a transaction id and waits only
// for the oldest. check: first and last word of every piece must carry word_hash(word index).
//
// Record (128 B per mover): 0,1 start 2,3 end (wall clock) 4 pieces 5 errors 6 side 7 noc
// 8 banks 9.. dram_bank_to_noc_xy[noc][0..7].

namespace {
inline uint32_t word_hash(uint32_t i) { return i * 2654435761u ^ 0x5bd1e995u; }
constexpr uint32_t META_BYTES = 8192;  // dst + two expected words per piece
}

void kernel_main() {
    constexpr auto wa = TensorAccessorArgs<0>();
    constexpr auto ra = TensorAccessorArgs<decltype(wa)::next_compile_time_args_offset()>();
    const uint32_t side = get_arg_val<uint32_t>(0);
    const uint32_t base = get_arg_val<uint32_t>(1);
    const uint32_t pitch = get_arg_val<uint32_t>(2);
    const uint32_t res_base = get_arg_val<uint32_t>(3);
    const uint32_t res_row = get_arg_val<uint32_t>(4);
    const uint32_t first = get_arg_val<uint32_t>(5);
    const uint32_t units = get_arg_val<uint32_t>(6);
    const uint32_t blocks = get_arg_val<uint32_t>(7);
    const uint32_t stride = get_arg_val<uint32_t>(8);
    const uint32_t step = get_arg_val<uint32_t>(9);
    const uint32_t req_units = get_arg_val<uint32_t>(10);
    const uint32_t parts = get_arg_val<uint32_t>(11);
    const uint32_t owner = get_arg_val<uint32_t>(12);
    const uint32_t window = get_arg_val<uint32_t>(13);
    const uint32_t depth = get_arg_val<uint32_t>(14);
    const uint32_t check = get_arg_val<uint32_t>(15);

    const auto w = TensorAccessor(wa, base, pitch);
    const auto res = TensorAccessor(ra, res_base, 128);
    const uint32_t ring = (get_write_ptr(side) + 63) & ~63u;
    volatile uint32_t* const rec = reinterpret_cast<volatile uint32_t*>(ring);
    volatile uint32_t* const meta = reinterpret_cast<volatile uint32_t*>(ring + 128);
    const uint32_t slots = ring + 128 + META_BYTES;

    const uint32_t request_bytes = req_units * pitch;
    const uint32_t piece = request_bytes / parts;
    const uint32_t pitch_words = pitch / 4;
    const uint32_t per_window = window * parts;
    // Pieces one mover can own in a window: sizes its ring and the check table.
    // Alternation by block parity only holds inside a stripe, so a window that straddles stripes may own all.
    const bool alternates = owner == 4 || blocks == 0 || blocks % window == 0;
    const uint32_t cap = owner <= 1 ? per_window : owner == 3 ? per_window / 2
                         : alternates ? ((window + 1) / 2) * parts : per_window;
    const uint32_t requests = units / req_units;

    uint32_t pieces = 0, errors = 0;
    uint32_t wid = 0, oldest = 0, in_win = 0, wslot = 0, owned = 0;
    uint32_t counts[16];
    for (uint32_t i = 0; i < 16; ++i) counts[i] = 0;
    uint32_t page = first, stripe_page = first, b = 0;

    // The oldest window is complete: wait for it and compare its first/last words.
    auto finish = [&](uint32_t id) {
        if (depth > 1) noc_async_read_barrier_with_trid(1 + id % depth);
        else noc_async_read_barrier();
        if (check) {
            invalidate_l1_cache();
            const uint32_t slot = (id % depth) * cap;
            for (uint32_t k = 0; k < counts[id % depth]; ++k) {
                const uint32_t dst = meta[3 * (slot + k)];
                if (*reinterpret_cast<volatile uint32_t*>(dst) != meta[3 * (slot + k) + 1]) ++errors;
                if (*reinterpret_cast<volatile uint32_t*>(dst + piece - 4) != meta[3 * (slot + k) + 2]) ++errors;
            }
        }
        counts[id % depth] = 0;
    };

    const uint64_t t0 = get_timestamp();
    for (uint32_t r = 0; r < requests; ++r) {
        if (in_win == 0 && depth > 1) {
            // Room for a new window: the oldest must have landed before its slots are reused.
            if (wid - oldest == depth) {
                finish(oldest);
                ++oldest;
            }
            noc_async_read_set_trid(1 + wid % depth);
        }
        for (uint32_t q = 0; q < parts; ++q) {
            bool mine;
            if (owner == 0) mine = side == 0;
            else if (owner == 1) mine = side == 1;
            else if (owner == 2) mine = ((blocks ? b : r) & 1) == side;
            else if (owner == 3) mine = (q & 1) == side;
            else mine = (r & 1) == side;
            if (!mine) continue;
            const uint32_t slot = wslot * cap + owned;
            const uint32_t dst = slots + slot * piece;
            const uint32_t offset = req_units == 1 ? q * piece : 0;
            noc_async_read(w.get_noc_addr(page, offset), dst, piece);
            if (check) {
                const uint32_t head = page * pitch_words + offset / 4;
                const uint32_t tail = req_units == 1 ? head + piece / 4 - 1
                                                     : (page + step * (req_units - 1)) * pitch_words + pitch_words - 1;
                meta[3 * slot] = dst;
                meta[3 * slot + 1] = word_hash(head);
                meta[3 * slot + 2] = word_hash(tail);
            }
            ++owned;
            ++pieces;
        }
        // Next request of the sequence.
        if (blocks) {
            page += step;
            if (++b == blocks) {
                b = 0;
                stripe_page += stride;
                page = stripe_page;
            }
        } else {
            page += step * req_units;
        }
        if (++in_win == window) {
            counts[wslot] = owned;
            ++wid;
            if (++wslot == depth) wslot = 0;
            in_win = 0;
            owned = 0;
            if (depth == 1) {
                finish(oldest);
                ++oldest;
            }
        }
    }
    if (in_win) {
        counts[wslot] = owned;
        ++wid;
        if (depth == 1) {
            finish(oldest);
            ++oldest;
        }
    }
    while (oldest < wid) {
        finish(oldest);
        ++oldest;
    }
    noc_async_read_barrier();
    if (depth > 1) noc_async_read_set_trid(0);
    const uint64_t t1 = get_timestamp();

    rec[0] = static_cast<uint32_t>(requests ? t0 : 0);
    rec[1] = static_cast<uint32_t>(requests ? t0 >> 32 : 0);
    rec[2] = static_cast<uint32_t>(requests ? t1 : 0);
    rec[3] = static_cast<uint32_t>(requests ? t1 >> 32 : 0);
    rec[4] = pieces;
    rec[5] = errors;
    rec[6] = side;
    rec[7] = noc_index;
    rec[8] = NUM_DRAM_BANKS;
    for (uint32_t i = 0; i < 8; ++i) rec[9 + i] = i < NUM_DRAM_BANKS ? dram_bank_to_noc_xy[noc_index][i] : 0;
    noc_async_write(ring, res.get_noc_addr(res_row), 128);
    noc_async_write_barrier();
}
