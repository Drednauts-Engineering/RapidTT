#include "v41_line_buffer.hpp"

// speed_host microbenchmark: host-pinned DMA segment -> L1 PCIe reads, one task per
// worker (graph_first() < graph_tasks()). Tensors: 0 segment table (64 B rows, as
// WeightPages publishes), 1 out (64 B per task), 2 sink (fill/check copies).
// Args: 3 segment, 4 request bytes, 5 requests per barrier, 6 bytes per task,
// 7 region stride, 8 fill (copy each group to the sink in `page` packets, then a
// write barrier), 9 ring bytes, 10 base offset, 11 page,
// 12 sink pages. Never used by the engine.

// weight_read() without its NoC 0 restriction: the PCIe coordinate is a
// translated (virtual) coordinate, valid on either NoC on Blackhole.
inline void pcie_read(uint32_t xy, uint64_t src, uint32_t dst, uint32_t bytes) {
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    noc_read_init_state<read_cmd_buf>(noc_index);
    while (bytes) {
        uint32_t burst = bytes < NOC_MAX_BURST_SIZE ? bytes : NOC_MAX_BURST_SIZE;
        const uint32_t until_carry = 0u - uint32_t(src);
        if (until_carry && until_carry < burst) burst = until_carry;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(
            noc_index, xy, src, dst, burst);
        src += burst;
        dst += burst;
        bytes -= burst;
    }
    noc_async_read_clear_pcie_state(noc_index, read_cmd_buf);
}

void kernel_main() {
    const uint32_t task = graph_first();
    if (task >= graph_tasks()) return;
    const uint32_t segment = graph_arg(3), chunk = graph_arg(4), k = graph_arg(5);
    const uint32_t total = graph_arg(6), stride = graph_arg(7), fill = graph_arg(8);
    const uint32_t ring = graph_arg(9), base = graph_arg(10), page = graph_arg(11);
    const uint32_t sink_pages = graph_arg(12);
    const auto table = graph_mem(0, 64);
    const auto out = graph_mem(1, 64);
    const auto sink = graph_mem(2, page);
    auto* row = route_buf();
    noc_async_read(table.get_noc_addr(segment), (uint32_t)row, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t xy = row[2], length = row[3];
    const uint64_t origin = (uint64_t(row[1]) << 32) | row[0];
    const uint32_t dst0 = (uint32_t)(row + 16);
    const uint32_t start = base + task*stride;
    uint32_t offset = start, done = 0, at = 0, groups = 0, sinkp = task*61;
    const uint64_t t0 = get_timestamp();
    while (done < total && chunk && k) {
        const uint32_t first = fill ? 0 : at;
        if (fill) at = 0;
        uint32_t got = 0;
        for (uint32_t j = 0; j < k && done < total; ++j) {
            const uint32_t n = total-done < chunk ? total-done : chunk;
            if (offset+n > length) offset = start % 4096;
            if (at+n > ring) at = 0;
            pcie_read(xy, origin+offset, dst0+at, n);
            offset += n;
            at += n;
            done += n;
            got += n;
        }
        noc_async_read_barrier();
        if (fill) {
            for (uint32_t p = 0; p+page <= got; p += page) {
                noc_async_write_one_packet(dst0+first+p, sink.get_noc_addr(sinkp % sink_pages), page);
                ++sinkp;
            }
            noc_async_write_barrier();
        }
        ++groups;
    }
    const uint64_t t1 = get_timestamp();
    row[0] = uint32_t(t0);
    row[1] = uint32_t(t0 >> 32);
    row[2] = uint32_t(t1);
    row[3] = uint32_t(t1 >> 32);
    row[4] = done;
    row[5] = groups;
    row[6] = task;
    row[7] = noc_index;
    noc_async_write((uint32_t)row, out.get_noc_addr(task), 64);
    noc_async_write_barrier();
}
