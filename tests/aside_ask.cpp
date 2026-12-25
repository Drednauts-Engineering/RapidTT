// For tests/test_v41_expert_fetch.py: a program that asks the borrowed cores for matrices, as v41_expert_jobs.cpp does, and waits for them, as v41_expert_products_io.cpp
// does (kernels/v41_expert_fetch.hpp). The first core asks, and notes when each of them is there. With NN_CHECK every core looks at its share of the packets
// the moment that a matrix is said to be there, and compares them with those in the RAM of the host.
//
// Common arguments: the queue, a page with {number of the first record, how many, 0, 0, records}, the table of the segments, a page of 256 bytes
// for what each core has found, and the places of the borrowed cores.
#include <cstddef>

#include "v41_expert_fetch.hpp"
#include "nn_io.hpp"
#include "host_read.hpp"

namespace {
constexpr uint32_t PACKET = 1792, LUT = 1024, PACKETS = 1440, LIST = 1024;

uint64_t borrowed(uint32_t k, uint32_t offset) {
    const uint32_t place = get_common_arg_val<uint32_t>(4+k);
    return get_noc_addr(place & 0xffff, place >> 16, get_common_arg_val<uint32_t>(0)+offset);
}
}  // namespace

void kernel_main() {
    const uint32_t me = nn::me(), room = get_write_ptr(0), arrived = room+LIST, line = arrived+64, table = line+64, found = table+64;
    const uint32_t buffer = found+256;
    const auto out = nn::words(found);
    for (uint32_t i = 0; i < 64; ++i) out[i] = 0;
    noc_async_read(nn::page(get_common_arg_val<uint32_t>(1), LIST, 0), room, LIST);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t first = nn::words(room)[0], count = nn::words(room)[1];
    const auto records = reinterpret_cast<const volatile tt_l1_ptr aside::Record*>(room+16);

    const uint32_t start = nn::clock();
    if (!me && count) {
        const uint32_t from = room+16, place = first%aside::RECORDS, head = count < aside::RECORDS-place ? count : aside::RECORDS-place;
        for (uint32_t k = 0; k < NN_BRINGERS; ++k) {
            noc_async_write(from, borrowed(k, place*sizeof(aside::Record)), head*sizeof(aside::Record));
            if (head < count) noc_async_write(from+head*sizeof(aside::Record), borrowed(k, 0), (count-head)*sizeof(aside::Record));
        }
        noc_async_write_barrier();
        nn::words(line)[0] = first+count;
        nn::settle(nn::words(line));
        for (uint32_t k = 0; k < NN_BRINGERS; ++k) noc_async_write(line, borrowed(k, offsetof(aside::Box, posted)), 4);
        out[2] = nn::clock()-start;
    }
    for (uint32_t n = 0; n < count; ++n) {
        for (bool there = false; !there; ) {
            noc_async_read_one_packet(borrowed(0, offsetof(aside::Box, done)), arrived, 16);
            noc_async_read_barrier();
            invalidate_l1_cache();
            there = true;
            for (uint32_t k = 0; k < NN_BRINGERS; ++k) there = there && static_cast<int32_t>(nn::words(arrived)[k]-(first+n)) > 0;
        }
        out[1] = nn::words(arrived)[3];
        if (!me) out[3+n] = nn::clock()-start;
#if NN_CHECK
        // Each core has every 110-th packet, and one of the eight dictionaries. First those in GDDR, at once, then the others.
        const auto& r = records[n];
        const uint32_t blocks = r.blocks, stripes = PACKETS/blocks, bank = me%8;
        uint32_t to = buffer;
        for (uint32_t q = me; q < PACKETS; q += NN_ALL, to += PACKET) {
            const uint32_t s = q/blocks, k = q%blocks;
            noc_async_read_one_packet(nn::page(r.home, 1920, k*stripes+(s & ~7u)+((s+3*k+5) & 7)), to, PACKET);
        }
        noc_async_read_one_packet(nn::page(r.home, 1920, PACKETS+bank), to, LUT);
        noc_async_read_barrier();
        noc_async_read(nn::page(get_common_arg_val<uint32_t>(2), 64, r.segment-1), table, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t bytes = to+LUT-buffer, other = buffer+bytes;
        const auto row = reinterpret_cast<const volatile uint32_t*>(table);
        to = other;
        for (uint32_t q = me; q < PACKETS; q += NN_ALL, to += PACKET) weight_read(row, r.offset+q*PACKET, to, PACKET);
        weight_read(row, r.offset+PACKETS*PACKET, to, LUT);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t i = 0; i < bytes; i += 4) out[0] = out[0]+(*nn::words(buffer+i) != *nn::words(other+i));
#endif
    }
    nn::settle(out+63);
    noc_async_write(found, nn::page(get_common_arg_val<uint32_t>(3), 256, me), 256);
    noc_async_write_barrier();
}
