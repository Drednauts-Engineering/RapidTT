#pragma once

// Deep GDDR weight pipeline for the static dense projections (QKV.a, QKV.b, out.a, out.b).
//
// Same pages, same CB layout and the same publication unit as before (one burst = RAPIDTT_BURST
// pages = 8*RAPIDTT_BURST tiles on CB1 for side 0 and CB4 for side 1, K order untouched), but the
// circular buffer holds RAPIDTT_PROJ_SLOTS bursts and each mover keeps RAPIDTT_PROJ_DEPTH bursts of
// reads in flight across stripe boundaries. A burst is published by waiting for its own
// transaction id, so later bursts keep streaming while earlier ones are consumed, and the
// activation staging and output epilogue of the same RISC never wait for them (they use their own
// ids and barriers, see PROJ_* in v41_weight_stream_io.cpp).
//
// Slot addresses follow the CB write pointer exactly: pushes are whole bursts in order and the CB
// size is SLOTS bursts, so burst u always lands at base + (u % SLOTS)*burst bytes. A mover never
// blocks on cb_reserve_back while holding a finished-but-unpublished burst of its own (it
// publishes the oldest first), and SLOTS >= DEPTH, so neither mover can wait on the other.
//
// With RAPIDTT_STASH an earlier program may have brought the first bursts already, as many as the buffer has room for (v41_weight_prefetch.hpp).
//
// Split of a burst between the two movers: each mover reads one half of every page (side 0 the first
// half, side 1 the second, both NoCs busy on every page). Whole-page packets per mover were measured
// and rejected: a variant that read whole 16 KiB pages hung the device in a BF16 B6 run.

#ifdef RAPIDTT_STASH
#include "internal/tt-1xx/cache.h"
#endif

namespace proj {
constexpr uint32_t STAGE_TRID = 15;   // activation staging reads
constexpr uint32_t EDGE_TRID = 14;    // zero-fill reads of the output epilogue (side 1)
constexpr uint32_t NEXT_TRID = 13;    // the second part of the activation (side 0 of a root)
constexpr uint32_t CHUNK = 32;        // staging requests issued between outstanding-count checks

// The NIU counts outstanding reads per transaction id in 8 bits. A barrier on an id compares that count
// with zero, so it must never reach 256: wait for it to drop to 95 or fewer before the next CHUNK.
inline void throttle(uint32_t trid) {
    while (noc_available_transactions(noc_index, trid) < 160) {}
}
}

template<uint32_t blocks, uint32_t side, bool gate = false, uint32_t stripe_step = 1>
struct ProjStream {
    static constexpr uint32_t cb = side ? 4 : 1;
    static constexpr uint32_t pitch = RAPIDTT_WEIGHT_PAGE;
    static constexpr uint32_t pages = RAPIDTT_BURST;
    static constexpr uint32_t halves = blocks / pages;                // one matrix
    static constexpr uint32_t bursts = (1+gate)*halves;               // Gate then Up
#ifdef RAPIDTT_TIGHT_DOWN
    static constexpr uint32_t stride = blocks;
#else
    static constexpr uint32_t stride = blocks | 1u;
#endif                   // pages per stripe in DRAM
    static constexpr uint32_t burst_tiles = pages * 8;
    static constexpr uint32_t burst_bytes = pages * pitch;
    static constexpr uint32_t depth = RAPIDTT_PROJ_DEPTH;
    static constexpr uint32_t slots = RAPIDTT_PROJ_SLOTS;
    static constexpr uint32_t half = pitch / 2;
    static_assert(blocks % pages == 0 && pitch % 128 == 0 && pitch <= NOC_MAX_BURST_SIZE);
    static_assert(depth >= 1 && depth < proj::NEXT_TRID && slots >= depth && slots >= 2);
    static_assert(half % 64 == 0 && 2*half == pitch);

    const uint32_t w, up;        // weight base addresses (interleaved pages of `pitch` bytes)
    const uint32_t total;        // bursts this core streams
    uint32_t first_stripe;       // stripe of the next issue
    uint32_t base = 0;           // address of slot 0
    uint32_t issued = 0, pushed = 0;
    uint32_t in_stripe = 0;      // burst of the next issue within its stripe
    uint32_t slot = 0;           // slot of the next issue
    uint32_t id_issue = 1, id_push = 1;
    uint32_t there = 0;          // bursts that are in the buffer already

    ProjStream(uint32_t address, uint32_t first, uint32_t stripes, uint32_t up_address = 0) :
        w(address), up(up_address), total(stripes * bursts), first_stripe(first) {
#ifdef RAPIDTT_STASH
        // RAPIDTT_STASH: the buffer with the line ahead of the pages
        invalidate_l1_cache();
#ifdef RAPIDTT_STASH_WAITS
        if (first == 0) return;         // this core has waited for the input meanwhile
#endif
        there = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(RAPIDTT_STASH))[side] / pages;
#endif
    }

    // Issue the next burst. Returns only after its slot is free; the caller has no unpublished
    // burst except the ones counted by issued - pushed (all of them older than this one).
    template<typename Args>
    inline void issue(const Args& xa) {
        cb_reserve_back(cb, (issued - pushed + 1) * burst_tiles);
        if (issued == 0) base = get_write_ptr(cb);   // untouched CB: the write pointer is slot 0
        const uint32_t dst = base + slot * burst_bytes;
        if (issued >= there) {
            noc_async_read_set_trid(id_issue);
            const bool second = gate && in_stripe >= halves;
            const auto weight = TensorAccessor(xa, second ? up : w, pitch);
            const uint32_t page = first_stripe * stride + (second ? in_stripe-halves : in_stripe) * pages;
            for (uint32_t j = 0; j < pages; ++j)
                noc_async_read(weight.get_noc_addr(page + j, half * side), dst + j * pitch + half * side, half);
        }
        ++issued;
        if (++in_stripe == bursts) {
            in_stripe = 0;
            first_stripe += stripe_step;
        }
        if (++slot == slots) slot = 0;
        if (++id_issue > depth) id_issue = 1;
    }

    template<typename Args>
    inline void prime(const Args& xa) {
        while (issued < total && issued < depth) issue(xa);
    }

    // Publish the oldest burst (its reads have landed), then keep the pipeline full.
    template<typename Args>
    inline void step(const Args& xa) {
#if RAPIDTT_CAST_AHEAD
        // A mover that published bursts ahead of its stripe loop (ahead() below) has fewer left to publish.
        if (pushed == total) return;
#endif
        noc_async_read_barrier_with_trid(id_push);
        cb_push_back(cb, burst_tiles);
        ++pushed;
        if (++id_push > depth) id_push = 1;
        if (issued < total) issue(xa);
    }

    // Whether step() has something to publish and does not wait.
    inline bool ready() const { return pushed < total && ncrisc_noc_read_with_transaction_id_flushed(noc_index, id_push); }

    // The whole burst sequence of one stripe.
    template<typename Args>
    inline void stripe(const Args& xa) {
        for (uint32_t b = 0; b < bursts; ++b) step(xa);
    }

#if RAPIDTT_CAST_AHEAD
    // While `waiting()` (the activation is still on its way to CB0, projcast) publish up to n bursts of
    // weights: the matmul cannot start before the activation, so the circular buffer fills with the next
    // weights instead of the movers idling. The compute cannot pass a burst before it has landed, so
    // publishing early never delays it. Never blocks on a full buffer: after the `depth` bursts primed,
    // `slots - depth` more fit before the first slot has to be consumed.
    template<typename Args, typename Waiting>
    inline void ahead(const Args& xa, uint32_t n, Waiting waiting) {
        static_assert(RAPIDTT_CAST_AHEAD <= RAPIDTT_PROJ_SLOTS - RAPIDTT_PROJ_DEPTH, "ahead would block on a full buffer");
        for (uint32_t i = 0; i < n && pushed < total && waiting(); ++i) step(xa);
    }
#endif
};
