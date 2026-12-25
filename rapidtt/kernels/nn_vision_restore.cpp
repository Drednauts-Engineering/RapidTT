#include "nn_carry.hpp"
#include "nn_carry_copy.hpp"
#include "host_read.hpp"

// Restore the streams of the image encoder after the experts leave them (nn/tiers.py). A row of the table: address in RAM in two words, address
// in each bank, bytes in all banks together. The banks stand behind one another in RAM. As for an expert, four cores copy every fourth piece on
// NoC 0, with only the last write to a bank of each load asking for an answer.
namespace {
struct Stream {
    static constexpr uint32_t banks = nn::banks, least = banks, burst = 16384;
    const uint32_t low, high, address, bytes;           // bytes in a bank
    uint32_t pieces(uint32_t) const { return banks*((bytes+burst-1)/burst); }
    uint32_t bank(uint32_t, uint32_t i) const { return i%banks; }
    uint32_t size(uint32_t i) const {
        const uint32_t left = bytes-i/banks*burst;
        return left < burst ? left : burst;
    }
    void read(uint32_t, uint32_t i, uint32_t to) const {
        const uint32_t offset = i%banks*bytes+i/banks*burst;
#if NN_SIMULATED                                        // InGDDR of tests/test_nn_tiers.py
        constexpr uint32_t page = 4096;
        for (uint32_t at = low+offset, left = size(i), n; left; at += n, to += n, left -= n) {
            n = left < page-at%page ? left : page-at%page;
            noc_async_read_one_packet(nn::page(high, page, at/page, at%page), to, n);
        }
#else
        const uint32_t row[4] = {low, high, NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), banks*bytes};
        weight_read<carry::Channel>(row, offset, to, size(i));
#endif
    }
    template <bool answer>
    void write(uint32_t, uint32_t i, uint32_t from, uint32_t id) const {
        carry::send<answer>(from, nn::bank(i%banks, address+i/banks*burst), size(i), id);
    }
};
}  // namespace

void kernel_main() {
    const uint32_t table = get_common_arg_val<uint32_t>(0), end = get_common_arg_val<uint32_t>(2), buffer = get_write_ptr(0);
    for (uint32_t i = get_common_arg_val<uint32_t>(1); i < end; ++i) {
        noc_async_read_one_packet(nn::page(table, 64, i), buffer, 64);
        noc_async_read_barrier();
        invalidate_l1_cache();
        const auto w = nn::words(buffer);
        const Stream stream{w[0], w[1], w[2], w[3]/nn::banks};
        carry::Copies<Stream, carry::USED, 8, 2, /*fenced=*/true> copies(stream, nn::me(), buffer);
        while (!copies.step(1)) {}
    }
}
