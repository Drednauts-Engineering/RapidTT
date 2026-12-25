// v41_expert_reply_wire.cpp on the host: both processors of one of the two cores, beside a Down that writes the rows, and a router that takes them to the other card. The NoC answers
// in any order (stream_mock.hpp). A packet for the router leaves L1 some time after it was sent: whoever gives its place back too soon sends rubbish.
#include <cstddef>
#include <map>
#define ARG_PAGE_OF(N) 0
#include "stream_mock.hpp"

constexpr uint32_t BANK = 1 << 20, PAGE = 2048;                     // bytes of each bank of either card
inline uint32_t wall;
#define tt_reg_ptr
#define RISCV_DEBUG_REG_WALL_CLOCK_L uintptr_t(&wall)
template <bool DRAM> inline uint64_t get_noc_addr_from_bank_id(uint32_t bank, uint32_t address, uint8_t noc = noc_index) {
    static_assert(DRAM);
    assert(bank < NUM_DRAM_BANKS && address < BANK);
    return noc_address::resolve(mock::DRAM_TAG | (uint64_t(bank)*BANK+address), noc);
}
inline auto get_local_cb_interface(uint32_t id) { struct { uint32_t fifo_limit; } c{mock::cbs[id].base+mock::cbs[id].size}; return c; }
// the channel of the reads
constexpr uint32_t read_cmd_buf = 0, NOC_CTRL = 0, NOC_CMD_CPY = 0, NOC_CMD_RD = 0, NOC_CMD_RESP_MARKED = 0, NOC_CMD_VC_STATIC = 0;
inline uint32_t channel_now = 1;
inline uint32_t NOC_CMD_STATIC_VC(uint32_t vc) { return vc; }
inline bool noc_cmd_buf_ready(uint32_t, uint32_t) { return true; }
inline void NOC_CMD_BUF_WRITE_REG(uint32_t, uint32_t, uint32_t, uint32_t value) { channel_now = value; }

// ---- the other card, behind the router
std::vector<uint8_t> other(8*BANK);
std::map<uint32_t, uint32_t> flags;                                 // address of a word of the core that waits there: what has been added
uint32_t packets;
enum class ProgrammableCoreType { TENSIX };
namespace tt::tt_fabric {
constexpr uint8_t edm_to_local_chip_noc = 1;
struct NocUnicastCommandHeader { uint64_t a; };
struct NocUnicastScatterCommandHeader { std::initializer_list<uint64_t> to; std::initializer_list<uint16_t> each; };
struct NocUnicastAtomicIncCommandHeader { uint64_t flag; uint32_t by; bool flush; NocUnicastAtomicIncCommandHeader(uint64_t f, uint32_t b, bool l) : flag(f), by(b), flush(l) {} };
struct NocUnicastAtomicIncFusedCommandHeader { uint64_t a, flag; uint32_t by; bool flush; NocUnicastAtomicIncFusedCommandHeader(uint64_t a, uint64_t f, uint32_t b, bool l) : a(a), flag(f), by(b), flush(l) {} };
struct NocUnicastScatterAtomicIncFusedCommandHeader {
    std::initializer_list<uint64_t> to; uint64_t flag; std::initializer_list<uint16_t> each; uint32_t by; bool flush;
};
struct alignas(16) Header {
    uint64_t to[2], flag;
    uint32_t bytes, by, chip, mesh;
    void set(uint64_t a, uint64_t b, uint32_t n, uint64_t f, uint32_t k) volatile { to[0] = a, to[1] = b, bytes = n, flag = f, by = k; }
    void to_noc_unicast_write(NocUnicastCommandHeader h, uint32_t n) volatile { set(h.a, 0, n, 0, 0); }
    void to_noc_unicast_scatter_write(NocUnicastScatterCommandHeader h, uint32_t n) volatile {
        assert(h.to.size() == 2 && h.each.size() == 1 && 2u**h.each.begin() == n);
        set(h.to.begin()[0], h.to.begin()[1], n, 0, 0);
    }
    void to_noc_unicast_atomic_inc(NocUnicastAtomicIncCommandHeader h) volatile { assert(h.flush); set(0, 0, 0, h.flag, h.by); }
    void to_noc_fused_unicast_write_atomic_inc(NocUnicastAtomicIncFusedCommandHeader h, uint32_t n) volatile { assert(h.flush); set(h.a, 0, n, h.flag, h.by); }
    void to_noc_fused_unicast_scatter_write_atomic_inc(NocUnicastScatterAtomicIncFusedCommandHeader h, uint32_t n) volatile {
        assert(h.flush && h.to.size() == 2 && 2u**h.each.begin() == n);
        set(h.to.begin()[0], h.to.begin()[1], n, h.flag, h.by);
    }
};
struct WorkerToFabricEdmSender {
    bool active = false, ready = false;
    template <ProgrammableCoreType> static WorkerToFabricEdmSender build_from_args(std::size_t& i) { assert(i == 4); i += 3; return {}; }
    void open() { assert(!active); active = true; mock::maybe_yield(); }
    void wait_for_empty_write_slot() { assert(active && !ready); ready = true; mock::maybe_yield(); }
    void send_current_slot_non_blocking(uint32_t from, uint32_t bytes, uint32_t header) {
        assert(ready && bytes <= 2*PAGE);
        ready = false;
        noc_async_write(from, mock::CORES_TAG | packets << 1 | 1u << 31, bytes);
        noc_async_write(header, mock::CORES_TAG | (packets++ << 1) | 1 | 1u << 31, sizeof(Header));
    }
    void send_payload_flush_blocking_from_address(uint32_t header, uint32_t bytes) {
        assert(ready && bytes == sizeof(Header));
        ready = false;
        noc_async_write(header, mock::CORES_TAG | (packets++ << 1) | 1 | 1u << 31, sizeof(Header));
        noc_async_writes_flushed();
    }
    void close() { assert(active && !ready); active = false; }
};
}  // namespace tt::tt_fabric
#define PACKET_HEADER_TYPE tt::tt_fabric::Header
inline void fabric_set_unicast_route(volatile PACKET_HEADER_TYPE* h, uint32_t chip, uint32_t mesh) { h->chip = chip, h->mesh = mesh; }
#include "v41_direct_wire.hpp"
#include "v41_direct_board.hpp"

namespace writer {
#define RAPIDTT_WIRE_READER 0
#include "v41_expert_reply_wire.cpp"
#undef RAPIDTT_WIRE_READER
}
namespace reader {
#define RAPIDTT_WIRE_READER 1
#include "v41_expert_reply_wire.cpp"
#undef RAPIDTT_WIRE_READER
}

int main() {
    using mock::rng;
    mock::l1_init();
    mock::dram.resize(8*BANK);
    const uint32_t seats = MIRROR_SEATS, owner = RAPIDTT_COMBINE_OWNER, base = mock::l1_top;
    enum : uint32_t { PACKET = 0, MAPS = 300 << 10, SHARED = 320 << 10, TO = 512 << 10, X = 7, Y = 9, KIND = 70, CHIP = 3, MESH = 1 };
    const auto at = [](uint32_t buffer, uint32_t size, uint32_t page, uint32_t first = 0) { return page%8*BANK+buffer+page/8*size+first; };
    uint32_t frames = 0;
    for (uint32_t round = 0; round < ROUNDS; ++round) for (uint32_t batch : {1, 5, 6, 7, 8, 16}) for (uint32_t lane = 0; lane < 2; ++lane) {
        const uint32_t live = round < 3 ? round*3*batch : rng()%(6*batch+1);                // none, half, all, any
        const bool fault = round > 3 && rng()%8 == 0;
        mock::l1_top = base;
        mock::cbs[0] = mock::cbs[1] = mock::cbs[2] = {};
        mock::define_cb(0, mock::l1_alloc(2*seats*PAGE), 2*seats*PAGE, PAGE);
        mock::define_cb(1, mock::l1_alloc(128), 128, 128);
        mock::define_cb(2, mock::l1_alloc(PAGE), PAGE, PAGE);
        const uint32_t board_at = mock::l1_alloc(4*(32+4*RAPIDTT_WIRE_KINDS)), counts = mock::l1_alloc(64);
        auto* const count = reinterpret_cast<volatile uint32_t*>(uintptr_t(counts));
        for (uint32_t i = 0; i < 16; ++i) count[i] = 0;
        for (auto& s : mock::sides) s = {};
        // the maps: which row of the results belongs to a token and slot. The first half of them comes with the first wave of Down
        std::vector<uint32_t> places(6*batch), maps(16*batch, 0xffffffffu);
        for (uint32_t i = 0; i < 6*batch; ++i) places[i] = i;
        std::shuffle(places.begin(), places.end(), rng);
        for (uint32_t i = 0; i < 6*batch; ++i) maps[places[i]/6*16+places[i]%6] = i < live ? i : rng()%2 ? 0xffffffffu : 6*batch;
        for (uint32_t r = 0; r < batch; ++r) memcpy(&mock::dram[at(MAPS, 64, r)], &maps[16*r], 64);
        const auto word = [&](uint32_t row, uint32_t piece, uint32_t i) { return (frames*131+row)*7919+piece*521+i; };
        const auto fill = [&](uint32_t address, uint32_t row, uint32_t piece) {
            for (uint32_t i = 0; i < PAGE/4; ++i) { const uint32_t w = word(row, piece, i); memcpy(&mock::dram[address+4*i], &w, 4); }
        };
        for (uint32_t p = 0; p <= 10*batch*(6+owner); ++p) memset(&mock::dram[at(PACKET, PAGE, p)], 0xcd, PAGE);        // of the step before
        for (uint32_t r = 0; owner && r < batch; ++r) for (uint32_t j = 0; j < 10; ++j) fill(at(SHARED, 20480, r, j*PAGE), 7*r+6, j);
        std::fill(other.begin(), other.end(), 0x55);
        flags.clear(), packets = 0;
        const auto wave = [&](uint32_t half) {
            for (uint32_t i = 0; i < live; ++i) if ((i >= (live+1)/2) == half)
                for (uint32_t j = 0; j < 10; ++j) fill(at(PACKET, PAGE, 1+10*((6+owner)*(places[i]/6)+places[i]%6)+j), (6+owner)*(places[i]/6)+places[i]%6, j);
        };
        // the router: packets in their order, each when both of its parts have come
        std::map<uint32_t, std::vector<uint8_t>> parts;
        uint32_t taken = 0, landed = 0;
        mock::arrive = [&](uint32_t address, const std::vector<uint8_t>& data) {
            assert(address >> 31);
            parts[address & 0x7fffffff] = data;
            while (parts.count(2*taken+1)) {
                tt::tt_fabric::Header h;
                memcpy(&h, parts[2*taken+1].data(), sizeof h);
                assert(h.chip == CHIP && h.mesh == MESH);
                if (h.bytes) {
                    if (!parts.count(2*taken)) return;
                    const auto& bytes = parts[2*taken];
                    const uint32_t n = h.to[1] ? 2 : 1;
                    assert(bytes.size() == h.bytes && h.bytes == n*PAGE);
                    for (uint32_t k = 0; k < n; ++k) memcpy(&other[noc_address::use(h.to[k], 1) & mock::MASK], &bytes[k*PAGE], PAGE), ++landed;
                }
                if (h.flag) assert((h.flag & ~mock::MASK) == mock::CORES_TAG), flags[uint32_t(h.flag)] += h.by;
                ++taken;
            }
        };
        std::vector<uint32_t> record(4, 0);
        record[0] = fault;
        mock::there = [&](uint32_t address) { assert(address == board_at+4*board::RECORD); return reinterpret_cast<const uint8_t*>(record.data()); };
        const uint32_t args[] = {lane, X, Y, board_at, 0, 0, 0, PACKET, MAPS, owner ? SHARED : 0u, batch, counts, TO, KIND, CHIP, MESH};
        static_assert(sizeof args == sizeof mock::Fiber::args);
        for (int side = 0; side < 2; ++side) {
            auto& f = mock::fibers[side];
            f.side = side, f.done = false, f.body = side ? reader::kernel_main : writer::kernel_main;
            memcpy(f.args, args, sizeof args);
        }
        auto& down = mock::fibers[2];
        down.side = 2, down.done = false;
#ifdef RAPIDTT_WIRE_DRAINED
        wave(0), wave(1);
        down.body = [] {};
#else
        // its workers end each half in any order, and the second half can be first
        down.body = [&] {
            const uint32_t first = rng()%4 == 0;
            for (uint32_t k = 0; k < 2; ++k) {
                const uint32_t half = first^k;
                for (uint32_t n = rng()%60; n; --n) mock::yield();
                wave(half);
                for (uint32_t w = 0; w < 108; ++w) { count[4*half] = count[4*half]+1; ++mock::progress; mock::maybe_yield(); }
            }
        };
#endif
        assert(mock::run_all() && "nobody moves any more");
        for (auto& s : mock::sides) for (int i = 0; !s.writes.empty(); ++i) assert(i < 100000), mock::advance_noc();
        assert(channel_now == 1 && !count[0] && !count[4] && taken == packets);
        const uint32_t flag = board_at+4*(32+2*KIND+lane);
        assert(flags.size() == 1 && flags.count(flag) && flags[flag] == (fault ? 0x10001u : 1u));
        // what is there: the rows that live, of the pages of this lane, and the maps from lane 0
        std::vector<int> lives((6+owner)*batch, 0);
        for (uint32_t i = 0; i < live; ++i) lives[(6+owner)*(places[i]/6)+places[i]%6] = 1;
        for (uint32_t r = 0; owner && r < batch; ++r) lives[7*r+6] = 1;
        uint32_t want = 0;
        for (uint32_t row = 0; row < lives.size(); ++row) for (uint32_t j = 0; j < 10; ++j) {
            const auto* page = reinterpret_cast<const uint32_t*>(&other[at(TO, PAGE, 1+10*row+j)]);
            const bool here = lives[row] && j%2 == lane && !fault;
            want += here;
            for (uint32_t i = 0; i < PAGE/4; ++i) assert(page[i] == (here ? word(row, j, i) : 0x55555555u));
        }
        const bool map_here = !lane && !fault;
        for (uint32_t r = 0; r < batch; ++r) for (uint32_t i = 0; i < 16; ++i)
            assert(reinterpret_cast<const uint32_t*>(&other[at(TO, PAGE, 0)])[16*r+i] == (map_here ? maps[16*r+i] : 0x55555555u));
        assert(landed == want+map_here);
        ++frames;
    }
    std::printf("%u packets of rows arrived whole\n", frames);
}
