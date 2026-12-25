#pragma once
// Where the rows of `down` of an expert are, one for each inner value (moe.rows_apart()), and how a mover gets one. For kernels with
//     NN_WIDTH, NN_COLUMNS    tiles of the outputs, and columns of inner values in a unit
//     NN_KEPT                 rows of a unit that come first: all of them (32*NN_COLUMNS), or a part of them if the experts have a weights.Often
//     NN_SIMULATED            the RAM of the host is in pages of the GDDR (tests/test_nn_tiers.py)
//
// In every bank an expert has for each of his units UPPER bytes, `up` and the exponents, then for each unit the rows that come first, then for each the others. If a card has not
// the others (nn/tiers.py), they are in the RAM of the host, where all of him stands in the same way, one bank behind the other.
#include "nn_io.hpp"

namespace experts::rows {
constexpr uint32_t slots = 32*NN_COLUMNS, row = 16*NN_WIDTH, kept = NN_KEPT;                    // of a unit, bytes of a row, rows of a unit that come first
constexpr uint32_t UPPER = 12*NN_UP_TILE+768, first = kept/nn::banks*row, rest = (slots-kept)/nn::banks*row, whole = UPPER+first+rest;      // bytes of a unit in a bank
static_assert(slots*row == 49152 && kept%nn::banks == 0 && kept <= slots);

// Of which expert. ram: where he is in the RAM of the host if the card has only his first part, or 0. In a simulator the lower half is a place in a buffer, the upper one the buffer
struct Expert {
    uint32_t address, units;
    uint32_t ram_low, ram_high;
    bool parted() const { return ram_low | ram_high; }
};

// The place of the row of inner value s among those of its unit. marks: [slots/32] bits of those that come first, or null if nobody has chosen some
inline uint32_t place(const volatile uint32_t* marks, uint32_t s) {
    if constexpr (kept == slots) return s;
    uint32_t before = 0;                                // of those that come first
    for (uint32_t w = 0; w < s/32; ++w) before += __builtin_popcount(marks[w]);
    const uint32_t bits = marks[s/32];
    before += __builtin_popcount(bits & ((1u << s%32)-1));
    return bits >> s%32 & 1 ? before : kept+s-before;
}

// Asks for so many bytes of the RAM, in one packet. Channel 3: on the usual one it would wait behind all reads of the GDDR (nn_carry_copy.hpp). And back again: the reads that follow
// do not set it, and those of the GDDR would stand before the copies then.
inline void ask_ram(uint32_t low, uint32_t high, uint32_t offset, uint32_t to, uint32_t bytes) {
#if NN_SIMULATED
    constexpr uint32_t page = 4096;
    for (uint32_t at = low+offset, left = bytes, n; left; at += n, to += n, left -= n) {
        n = left < page-at%page ? left : page-at%page;
        noc_async_read_one_packet(nn::bank(at/page%nn::banks, high+at/page/nn::banks*page+at%page), to, n);
    }
#else
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {}
    NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL, NOC_CMD_CPY | NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(3));
    uint64_t from = (uint64_t(high) << 32 | low)+offset;
    for (uint32_t n; bytes; from += n, to += n, bytes -= n) {               // no packet may go on behind the end of 4 GB
        const uint32_t end = 0u-static_cast<uint32_t>(from);
        n = end && end < bytes ? end : bytes;
        noc_read_with_state<noc_mode, read_cmd_buf, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT>(noc_index, NOC_XY_ENCODING(PCIE_NOC_X, PCIE_NOC_Y), from, to, n);
    }
    noc_async_read_clear_pcie_state(noc_index, read_cmd_buf);
    noc_read_init_state<read_cmd_buf>(noc_index);
#endif
}

// Asks for the i-th row (place()) of unit u of this expert. A chunk reads several rows at once: one bank up to the end of first or rest.
inline void ask(const Expert& e, uint32_t u, uint32_t i, uint32_t to, uint32_t bytes = row) {
    const uint32_t bank = (i+u)%nn::banks;
    if (i < kept) return noc_async_read_one_packet(nn::bank(bank, e.address+e.units*UPPER+u*first+i/nn::banks*row), to, bytes);
    const uint32_t behind = e.units*(UPPER+first)+u*rest+(i-kept)/nn::banks*row;
    if (e.parted()) ask_ram(e.ram_low, e.ram_high, bank*e.units*whole+behind, to, bytes);
    else noc_async_read_one_packet(nn::bank(bank, e.address+behind), to, bytes);
}
}  // namespace experts::rows
