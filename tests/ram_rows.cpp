// How a card reads an expert in the RAM of the host (nn_experts_rows.hpp, host_read.hpp). A simulator has no such RAM and goes another way there. Here the NoC copies out of an array, and notes
// whether a packet goes on behind an address of 4 GB: there it would begin again at 0. tests/test_nn_rows_apart.py puts an empty nn_io.hpp beside a copy of the header, and all that it needs is here.
#include <cstdint>
#include <cstring>

namespace {
const uint8_t* ram;
uint64_t first;                                         // the address that the card has for it
uint8_t l1[1 << 15];
uint32_t packets, wrong;
}

constexpr uint32_t noc_index = 0, noc_mode = 0, read_cmd_buf = 0, NOC_MAX_BURST_SIZE = 16384, PCIE_NOC_X = 0, PCIE_NOC_Y = 0;
enum { NOC_CTRL, NOC_CMD_CPY, NOC_CMD_RD, NOC_CMD_RESP_MARKED, NOC_CMD_VC_STATIC, CQ_NOC_SNDL, CQ_NOC_SEND, CQ_NOC_WAIT };
constexpr uint32_t NOC_CMD_STATIC_VC(uint32_t) { return 0; }
constexpr uint32_t NOC_XY_ENCODING(uint32_t, uint32_t) { return 0; }
inline bool noc_cmd_buf_ready(uint32_t, uint32_t) { return true; }
inline void NOC_CMD_BUF_WRITE_REG(uint32_t, uint32_t, uint32_t, uint32_t) {}
inline void noc_async_read_clear_pcie_state(uint32_t, uint32_t) {}
template <uint32_t> inline void noc_read_init_state(uint32_t) {}
template <uint32_t...> inline void noc_read_with_state(uint32_t, uint32_t, uint64_t from, uint32_t to, uint32_t bytes) {
    ++packets, wrong += from >> 32 != (from+bytes-1) >> 32;
    std::memcpy(l1+to, ram+(from-first), bytes);
}
inline void noc_async_read_one_packet(uint64_t, uint32_t, uint32_t) { ++wrong; }                // of the GDDR
namespace nn {
constexpr uint32_t banks = 8;
inline uint64_t bank(uint32_t, uint32_t) { return 0; }
}
#include "nn_experts_rows.hpp"
#include "host_read.hpp"

namespace {
void begin(const uint8_t* there, uint64_t address) { ram = there, first = address, packets = wrong = 0; }
int end(uint8_t* to, uint32_t bytes) { return std::memcpy(to, l1, bytes), wrong ? -1 : int(packets); }
}

// The row of inner value s of unit u of an expert whose first part is on the card. Returns the number of packets, 0 if the row is there, -1 if one was wrong.
extern "C" int ram_row(const uint8_t* there, uint64_t address, uint32_t units, uint32_t u, uint32_t s, const uint32_t* marks, uint8_t* to) {
    using namespace experts;
    begin(there, address);
    const uint32_t i = rows::place(marks, s);
    if (i < rows::kept) return 0;
    rows::ask({0, units, uint32_t(address), uint32_t(address >> 32)}, u, i, 0);
    return end(to, rows::row);
}

// A piece of him, for a core that carries
extern "C" int ram_piece(const uint8_t* there, uint64_t address, uint32_t all, uint32_t offset, uint32_t bytes, uint8_t* to) {
    const uint32_t row[4] = {uint32_t(address), uint32_t(address >> 32), 0, all};
    begin(there, address);
    if (!weight_read(row, offset, 0, bytes)) return -1;
    return end(to, bytes);
}
