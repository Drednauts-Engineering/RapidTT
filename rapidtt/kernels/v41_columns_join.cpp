#include "v41_graph.hpp"

#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

// Joins the products of this card, those of its leaf (as they came over the wire) and those of the other two cards. All slices are aligned to 1 KiB. A hub of
// the other host writes to another wire and not to rows; the padding stays at the end. RAPIDTT_COLLECT_PIPE=1 (8 KiB of scratch for each side): two times 4
// KiB, one is read while the other one is written.
void kernel_main() {
    const uint32_t a = graph_arg(4), b = graph_arg(5), other = graph_arg(6);
    const bool before = graph_arg(7);
    const uint32_t pitch = graph_arg(8), width = a+b+other;
    [[maybe_unused]] const auto hub = graph_mem(0, a), leaf = graph_mem(1, 2048);
    const auto remote = graph_mem(2, 2048), dst = graph_mem(other ? 3 : 2, pitch);
    const uint32_t base_buf = get_write_ptr(GRAPH_SIDE);
    const uint32_t first = graph_first(), stride = graph_stride(), limit = graph_tasks();
    if (first >= limit) return;

    // Incremental (r, col) and (dst_pg, dst_off) advance: 4 divisions total instead of 4*tasks.
    const uint32_t off0 = first * 1024u;
    uint32_t r = off0 / width, col = off0 % width;
    uint32_t dst_pg = off0 / pitch, dst_off = off0 % pitch;
    const uint32_t step = stride * 1024u;
    const uint32_t step_r = step / width, step_col = step % width;
    const uint32_t step_pg = step / pitch, step_off = step % pitch;

#ifdef __riscv
    uint32_t t = first;
    uint32_t slot = 0;
    bool prev_wr = false;
    while (t < limit) {
        uint64_t src_q[8], dst_q[8];
        uint32_t cnt = 0;
        while (cnt < 8u && t < limit) {
            const uint32_t local = col - (before ? other : 0u);
            bool skip = false;
            uint64_t src = 0;
            if (local < a) {
#ifdef RAPIDTT_DIRECT_RETURN
                skip = true;  // already published by the hub's O_b PACK writer
#else
                src = hub.get_noc_addr(r, local);
#endif
            } else if (local < a + b) {
                const uint32_t i = r * b + local - a;
                src = leaf.get_noc_addr(i >> 11, i & 2047u);
            } else {
                const uint32_t i = r * other + col - (before ? 0u : a + b);
                src = remote.get_noc_addr(i >> 11, i & 2047u);
            }
            if (!skip) {
                src_q[cnt] = src;
                dst_q[cnt] = dst.get_noc_addr(dst_pg, dst_off);
                ++cnt;
            }
            t += stride;
            col += step_col;
            r += step_r;
            if (col >= width) { col -= width; ++r; }
            dst_off += step_off;
            dst_pg += step_pg;
            if (dst_off >= pitch) { dst_off -= pitch; ++dst_pg; }
        }
        if (!cnt) break;
        const uint32_t cur = base_buf + slot * 8192u;
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_read_one_packet(src_q[k], cur + k * 1024u, 1024);
        }
        noc_async_read_barrier();
        if (prev_wr) {
            noc_async_write_barrier();
        }
        for (uint32_t k = 0; k < cnt; ++k) {
            noc_async_write_one_packet(cur + k * 1024u, dst_q[k], 1024);
        }
        prev_wr = true;
        slot ^= 1u;
    }
    if (prev_wr) {
        noc_async_write_barrier();
    }
#else
    for (uint32_t t = first; t < limit; t += stride) {
        const uint32_t local = col - (before ? other : 0u);
        uint64_t src = 0;
        bool skip = false;
        if (local < a) {
#ifdef RAPIDTT_DIRECT_RETURN
            skip = true;
#else
            src = hub.get_noc_addr(r, local);
#endif
        } else if (local < a + b) {
            const uint32_t i = r * b + local - a;
            src = leaf.get_noc_addr(i >> 11, i & 2047u);
        } else {
            const uint32_t i = r * other + col - (before ? 0u : a + b);
            src = remote.get_noc_addr(i >> 11, i & 2047u);
        }
        if (!skip) {
            noc_async_read_one_packet(src, base_buf, 1024);
            noc_async_read_barrier();
            noc_async_write_one_packet(base_buf, dst.get_noc_addr(dst_pg, dst_off), 1024);
            noc_async_write_barrier();
        }
        col += step_col;
        r += step_r;
        if (col >= width) { col -= width; ++r; }
        dst_off += step_off;
        dst_pg += step_pg;
        if (dst_off >= pitch) { dst_off -= pitch; ++dst_pg; }
    }
#endif
}
