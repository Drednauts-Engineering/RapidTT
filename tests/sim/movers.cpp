// One data movement kernel of rapidtt/kernels on the host (tests/test_v41_parallel_movers.py): -DKERNEL='"v41_kv_delta.cpp"' and the
// defines of one side of its program. A transfer lands at its barrier, in random order. The scratch buffer has the size
// that the program gives it and starts with garbage. A kernel passes only with the barriers, alignments and buffer sizes
// that it also needs on a card.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

struct Buffer { uint64_t address, pages, pitch; uint8_t *data; uint64_t written; };
struct Move { uint8_t *to; const uint8_t *from; uint32_t bytes; std::vector<uint8_t> held; };
constexpr uint32_t MEM_ZEROS_BASE = 64, MEM_ZEROS_SIZE = 1024, L1_BYTES = 1 << 20;
constexpr uint64_t OFFSET = (1ull << 48)-1;         // a NoC address: number of the buffer from 1 on, offset; 0: the zeros

static const uint32_t *args;
static Buffer *buffers;
static uint32_t arg_count, buffer_count, room;
static std::vector<Move> reads, writes;
static std::mt19937 dice(1214);
static uint8_t zeros[MEM_ZEROS_SIZE];
static uint8_t *const l1 = (uint8_t *)mmap(nullptr, L1_BYTES, PROT_READ|PROT_WRITE,
                                           MAP_PRIVATE|MAP_ANONYMOUS|MAP_32BIT, -1, 0);

static void require(bool ok, const char *what) { if (!ok) throw std::runtime_error(std::string(KERNEL)+": "+what); }

template <class T> T get_arg_val(uint32_t i) { require(i < arg_count, "missing argument"); return T(args[i]); }
template <int> struct TensorAccessorArgs {};
struct TensorAccessor {
    uint32_t id = 0;
    TensorAccessor(TensorAccessorArgs<0>, uint32_t address, uint32_t pitch) {
        while (id < buffer_count && buffers[id].address != address) ++id;
        require(id < buffer_count && buffers[id].pitch == pitch, "no buffer with this address and page size");
    }
    uint64_t get_noc_addr(uint32_t page, uint32_t offset = 0) const {
        require(page < buffers[id].pages && offset < buffers[id].pitch, "page outside of the buffer");
        return uint64_t(id+1) << 48 | (page*buffers[id].pitch+offset);
    }
};
constexpr uint64_t SCRATCH = 1ull << 63;
uint64_t get_noc_addr(uint32_t address) { return address == MEM_ZEROS_BASE ? 0 : SCRATCH | address; }
uint32_t get_write_ptr(uint32_t cb) {
    require(cb == GRAPH_SIDE, "scratch buffer of the other side");
    return uint32_t(uintptr_t(l1));
}
void invalidate_l1_cache() {}

static uint8_t *local(uint32_t address, uint32_t bytes);
static uint8_t *remote(uint64_t noc, uint32_t bytes) {
    const uint64_t id = noc >> 48, at = noc & OFFSET;
    if (noc & SCRATCH) return local(at, bytes);
    if (!id) return require(at+bytes <= MEM_ZEROS_SIZE, "read past the zeros"), zeros+at;
    const auto &b = buffers[id-1];
    require(at/b.pitch < b.pages && at%b.pitch+bytes <= b.pitch, "transfer past the end of a page");
    return b.data+at;
}
static uint8_t *local(uint32_t address, uint32_t bytes) {
    auto *p = (uint8_t *)uintptr_t(address);
    require(p >= l1 && p+bytes <= l1+room, "transfer outside of the scratch buffer");
    return p;
}
static void start(std::vector<Move> &moves, uint8_t *to, const uint8_t *from, uint32_t bytes) {
    for (const auto &m : moves) require(m.to+m.bytes <= to || to+bytes <= m.to, "two transfers on their way to one place");
    moves.push_back({to, from, bytes, {}});
}
static void land(std::vector<Move> &moves) {
    std::shuffle(moves.begin(), moves.end(), dice);
    for (const auto &m : moves) std::memcpy(m.to, m.held.empty() ? m.from : m.held.data(), m.bytes);
    moves.clear();
}
void noc_async_read(uint64_t from, uint32_t to, uint32_t bytes) {
    require(((from & OFFSET) | to | bytes)%64 == 0, "unaligned read");
    start(reads, local(to, bytes), remote(from, bytes), bytes);
}
void noc_async_write(uint32_t from, uint64_t to, uint32_t bytes) {
    require(to >> 48 && ((to & OFFSET) | from | bytes)%64 == 0, "unaligned write");
    start(writes, remote(to, bytes), local(from, bytes), bytes);
    buffers[(to >> 48)-1].written += bytes;
}
void noc_async_read_barrier() { land(reads); }
void noc_async_write_barrier() { land(writes); }
void noc_async_writes_flushed() { for (auto &m : writes) if (m.held.empty()) m.held.assign(m.from, m.from+m.bytes); }

#include KERNEL

extern "C" const char *run(const uint32_t *words, uint32_t n, Buffer *b, uint32_t count, uint32_t bytes) {
    static std::string error;
    args = words, arg_count = n, buffers = b, buffer_count = count, room = bytes;
    try {
        require(l1 != MAP_FAILED && bytes <= L1_BYTES, "no room for the scratch buffer");
        for (uint32_t i = 0; i < bytes; ++i) l1[i] = uint8_t(dice());
        kernel_main();
        require(reads.empty() && writes.empty(), "it ends before its transfers do");
        return nullptr;
    } catch (const std::exception &e) {
        error = e.what();
        reads.clear(), writes.clear();
        return error.c_str();
    }
}
