#pragma once
// The pages of a BFP matrix, for the programs that do not have the pipeline of v41_weight_stream_pipeline.hpp.
template<uint32_t blocks, uint32_t side, bool gate>
struct NativeStream {
    static constexpr uint32_t pages = RAPIDTT_BURST;
#ifdef RAPIDTT_TIGHT_DOWN
    static constexpr uint32_t stride = blocks;
#else
    static constexpr uint32_t stride = blocks | 1u;
#endif
    static constexpr uint32_t cb = side ? 4 : 1;
    static constexpr uint32_t pitch = RAPIDTT_WEIGHT_PAGE;
    static_assert(blocks % pages == 0 && pitch % 64 == 0 && pitch <= NOC_MAX_BURST_SIZE);
    const uint32_t w, up;
    bool pending = false;

    // One reservation, one barrier, one push per mover. The CB has two
    // complete bursts, so neither the DMA nor UNPACK can cross its end.
    template<typename Args>
    inline void issue(Args xa, uint32_t stripe, uint32_t address, uint32_t b) {
        cb_reserve_back(cb, pages*8);
        const uint32_t dst = get_write_ptr(cb);
        const uint32_t base = stripe*stride+b;
        const auto weight = TensorAccessor(xa, address, pitch);
        // GDDR: each page has a single owner. Neither its exponent
        // headers nor its eight tiles are split between the two NoCs.
        for (uint32_t j = (b+side)&1u; j < pages; j += 2)
            noc_async_read_one_packet(weight.get_noc_addr(base+j), dst+j*pitch, pitch);
    }

    template<typename Args>
    inline void prefetch(Args xa, uint32_t stripe) {
        // Do not stall the previous output's writer for a speculative read.
        if (cb_pages_reservable_at_back(cb, pages*8)) {
            issue(xa, stripe, w, 0);
            pending = true;
        }
    }

    template<typename Args>
    inline void read(Args xa, uint32_t stripe) {
        // The first reservation is already in flight beside activation
        // staging or the previous stripe's epilogue.
        for (uint32_t op = 0; op < (gate ? 2u : 1u); ++op) {
            for (uint32_t b = 0; b < blocks; b += pages) {
                if (!pending) issue(xa, stripe, op ? up : w, b);
                pending = false;
                noc_async_read_barrier();
                cb_push_back(cb, pages*8);
            }
        }
    }
};
