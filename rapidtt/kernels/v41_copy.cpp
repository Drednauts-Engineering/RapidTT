#include "v41_graph.hpp"
#ifndef RAPIDTT_COPY_SLOT
#define RAPIDTT_COPY_SLOT 0
#endif

// Copies a buffer to one with other pages, or converts it to BF16.
// Every task is a range of its own, aligned to 64 B:
//   - block = gcd(gcd(src_page, dst_page * (convert ? 2 : 1)), 4096)
//   - With dual=True both data movers of the 110 cores have tasks.
//   - The tasks of a data mover follow each other, so that it divides once. It writes one batch while it reads the next one (up to 4 KiB in each of two
//     places).
static inline void gc_read(uint64_t src_noc, uint32_t dst_l1, uint32_t bytes) {
#ifdef __riscv
    noc_async_read_one_packet(src_noc, dst_l1, bytes);
#else
    noc_async_read(src_noc, dst_l1, bytes);
#endif
}
static inline void gc_write(uint32_t src_l1, uint64_t dst_noc, uint32_t bytes) {
#ifdef __riscv
    noc_async_write_one_packet(src_l1, dst_noc, bytes);
#else
    noc_async_write(src_l1, dst_noc, bytes);
#endif
}

void kernel_main() {
    const uint32_t src_page = graph_arg(2), dst_page = graph_arg(3);
    const uint32_t block = graph_arg(4), convert = graph_arg(5);
    const uint32_t slot_bytes = RAPIDTT_COPY_SLOT ? uint32_t(RAPIDTT_COPY_SLOT) : block;
    const uint32_t first = graph_first(), stride = graph_stride(), tasks = graph_tasks();
    if (first >= tasks) return;

    const auto src = graph_mem(0, src_page), dst = graph_mem(1, dst_page);
    const uint32_t out_bytes = convert ? (block >> 1) : block;
    const uint32_t batch_cap = (slot_bytes >= block) ? (slot_bytes / block) : 1u;

    // Partition [0, tasks) into contiguous ranges across active RISCs: eliminates per-task div
    // and keeps consecutive DRAM requests spatially local.
    const uint32_t base_q = tasks / stride;
    const uint32_t rem = tasks - base_q * stride;
    const uint32_t beg = first * base_q + (first < rem ? first : rem);
    const uint32_t cnt = base_q + (first < rem ? 1u : 0u);
    if (!cnt) return;
    const uint32_t end = beg + cnt;

#if defined(NUM_DRAM_BANKS) && NUM_DRAM_BANKS == 8
    uint64_t src_bank[8], dst_bank[8];
    for (uint32_t b = 0; b < 8u; ++b) {
        src_bank[b] = src.get_noc_addr(b);
        dst_bank[b] = dst.get_noc_addr(b);
    }
    auto src_addr = [&](uint32_t pg, uint32_t off) -> uint64_t {
        return src_bank[pg & 7u] + uint64_t(pg >> 3) * src_page + off;
    };
    auto dst_addr = [&](uint32_t pg, uint32_t off) -> uint64_t {
        return dst_bank[pg & 7u] + uint64_t(pg >> 3) * dst_page + off;
    };
#else
    auto src_addr = [&](uint32_t pg, uint32_t off) -> uint64_t { return src.get_noc_addr(pg, off); };
    auto dst_addr = [&](uint32_t pg, uint32_t off) -> uint64_t { return dst.get_noc_addr(pg, off); };
#endif

    // Initial page/offset (1 division total for the entire RISC)
    const uint64_t s0 = uint64_t(beg) * block;
    const uint64_t d0 = uint64_t(beg) * out_bytes;
    uint32_t spg = static_cast<uint32_t>(s0 / src_page);
    uint32_t soff = static_cast<uint32_t>(s0 - uint64_t(spg) * src_page);
    uint32_t dpg = static_cast<uint32_t>(d0 / dst_page);
    uint32_t doff = static_cast<uint32_t>(d0 - uint64_t(dpg) * dst_page);

    uint32_t* buf0 = graph_buf();
    const bool use_pingpong = (cnt > batch_cap);
    uint32_t* buf1 = use_pingpong ? (buf0 + ((batch_cap * block) >> 2)) : buf0;
    const bool same_page = (src_page == block) && (dst_page == out_bytes);

    // Track dst coordinates for issuing writes right after read_barrier
    uint32_t w_dpg = dpg, w_doff = doff;
    uint32_t cur_slot = 0u;
    uint32_t done_batches = 0u;

    // Issue reads for [i, i + k) into l1_ptr, advancing (spg, soff).
    auto step_read = [&](uint32_t k, uint32_t l1_base) {
        uint32_t l1 = l1_base;
        if (same_page) {
            for (uint32_t j = 0; j < k; ++j) {
                gc_read(src_addr(spg, 0u), l1, block);
                ++spg;
                l1 += block;
            }
            return;
        }
        uint32_t rem_k = k;
        while (rem_k) {
            // Coalesce contiguous reads within the same src page up to 4096 B.
            uint32_t run = 1u;
            uint32_t bytes = block;
            while (run < rem_k && soff + bytes + block <= src_page && bytes + block <= 4096u) {
                ++run;
                bytes += block;
            }
            gc_read(src_addr(spg, soff), l1, bytes);
            soff += bytes;
            if (soff == src_page) { soff = 0u; ++spg; }
            l1 += bytes;
            rem_k -= run;
        }
    };

    // Issue writes for k items from l1_base, advancing (w_dpg, w_doff).
    auto step_write = [&](uint32_t k, uint32_t l1_base) {
        uint32_t l1 = l1_base;
        if (same_page) {
            for (uint32_t j = 0; j < k; ++j) {
                gc_write(l1, dst_addr(w_dpg, 0u), out_bytes);
                ++w_dpg;
                l1 += out_bytes;
            }
            return;
        }
        uint32_t rem_k = k;
        while (rem_k) {
            uint32_t run = 1u;
            uint32_t bytes = out_bytes;
            while (run < rem_k && w_doff + bytes + out_bytes <= dst_page && bytes + out_bytes <= 4096u) {
                ++run;
                bytes += out_bytes;
            }
            gc_write(l1, dst_addr(w_dpg, w_doff), bytes);
            w_doff += bytes;
            if (w_doff == dst_page) { w_doff = 0u; ++w_dpg; }
            l1 += bytes;
            rem_k -= run;
        }
    };

    if (!convert && use_pingpong) {
        // Double-buffered overlap: reads of batch B+1 overlap writes of batch B.
        uint32_t i = beg;
        uint32_t k0 = (end - i < batch_cap) ? (end - i) : batch_cap;
        uint32_t l1_cur = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(buf0));
        step_read(k0, l1_cur);
        i += k0;
        while (k0) {
            noc_async_read_barrier();
            if (done_batches >= 1u) noc_async_writes_flushed();
            uint32_t k_next = (i < end) ? ((end - i < batch_cap) ? (end - i) : batch_cap) : 0u;
            uint32_t l1_next = cur_slot ? static_cast<uint32_t>(reinterpret_cast<uintptr_t>(buf0)) : static_cast<uint32_t>(reinterpret_cast<uintptr_t>(buf1));
            if (k_next) {
                step_read(k_next, l1_next);
                i += k_next;
            }
            step_write(k0, l1_cur);
            k0 = k_next;
            l1_cur = l1_next;
            cur_slot ^= 1u;
            ++done_batches;
        }
        noc_async_write_barrier();
    } else {
        for (uint32_t i = beg; i < end; ) {
            const uint32_t k = (end - i < batch_cap) ? (end - i) : batch_cap;
            uint32_t* slot_ptr = cur_slot ? buf1 : buf0;
            const uint32_t l1_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(slot_ptr));
            if (done_batches >= 2u) noc_async_writes_flushed();
            step_read(k, l1_base);
            noc_async_read_barrier();
            if (convert) {
                invalidate_l1_cache();
                const uint32_t n_words = (k * block) >> 3;
                for (uint32_t j = 0; j < n_words; ++j)
                    slot_ptr[j] = fp::bf16(slot_ptr[2u * j]) | (fp::bf16(slot_ptr[2u * j + 1u]) << 16);
                // Pack converted halves contiguously if k > 1 so step_write works seamlessly.
                step_write(k, l1_base);
            } else {
                step_write(k, l1_base);
            }
            i += k;
            cur_slot ^= 1u;
            ++done_batches;
        }
        noc_async_write_barrier();
    }
}
