// Once per panel of a decode step. The control header is the same at every layer; other kernels still use the phases in GDDR.
#include "v41_attention_products.hpp"
#include "mcast.hpp"  // one: core (0, 0)

// x % 160 for x < 2,097,152, without a division.
inline uint32_t mod160(uint32_t x) {
    const uint32_t q = x >> 5;
    const uint32_t r = q - ((q * 52429u) >> 18) * 5u;
    return (r << 5) | (x & 31u);
}

void kernel_main() {
    const auto ctrl = graph_mem(0, 1024);
    const uint32_t table = graph_arg(1)+64*graph_arg(2), rows = graph_arg(3), slots = graph_arg(4);
    for (uint32_t r = 0; r < rows; ++r) noc_async_read_one_packet(ctrl.get_noc_addr(r), table+64*r, 64);
    noc_async_read_barrier();
    invalidate_l1_cache();

    // Use the second half for the window geometry. Only the number of visible records depends on the layer.
    uint32_t seen = 0, owners = 0;
    uint8_t owner[32];
    for (uint32_t r = 0; r < rows; ++r) {
        auto* row = reinterpret_cast<volatile uint32_t*>(table+64*r);
        const tiled::View v(row, slots);
        const bool valid = v.n && v.pos < graph_arg(5);
        const uint32_t slot = valid ? v.slot : 0;
        if (valid && !(seen & (1u << slot))) {
            owner[slot] = owners++;
            seen |= 1u << slot;
        }
        row[8] = valid ? mod160(v.pos) : 0;
        row[9] = valid ? mod160(v.lpos+1-v.local) : 0;
        row[10] = valid ? owner[slot] : 0;
        row[11] = valid ? v.local : 0;
        row[12] = v.lpos;
    }
    (void)*reinterpret_cast<volatile uint32_t*>(table+64*(rows-1)+48);
    const auto lo = get_virtual_coord_from_worker_logical_coord(0, 0);
    const auto hi = get_virtual_coord_from_worker_logical_coord(10, 9);
    mcast::write(table, get_noc_multicast_addr(lo.x, lo.y, hi.x, hi.y, table), rows*64, 109);
    noc_async_write_barrier();
}
