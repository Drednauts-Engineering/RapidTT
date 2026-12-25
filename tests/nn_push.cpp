// Letter::push() of rapidtt/kernels/nn_push.hpp without its processor: tests/test_nn_ahead.py puts the lines of that struct in the place of LETTER. Reads of the
// GDDR and posted writes happen as early or as late as they may, so a buffer that is used again too soon is seen.
//     push KIND LATE PAGE DEEP ADDRESS WORDS...      a letter behind its first line's address and flag. Prints `core address value` for every page that comes to the cores, and the flags
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <vector>
#define NOC_UNICAST_WRITE_VC 2
constexpr uint32_t noc_index = 0, chunk = 2*8704, base = 4096, mail = base+3*chunk, mail_lines = 9, facts = mail+16*mail_lines;
constexpr uint32_t cores = 110, facts_words = 2+cores, flags = 1 << 19;
static uint32_t memory[(facts+4096)/4], bank, side;
static bool blocks, columns, posted_state = true, overlapped;
static uint32_t late, tag, sent, slots, delay;
constexpr uint32_t write_cmd_buf = 0, CQ_NOC_mkP = 4;
struct Block { uint32_t id; uint64_t flag; std::function<void()> arrive; };
static std::vector<Block> pending;                       // in flag order, even when the answers come in another order
static std::map<uint64_t, uint32_t> there;                 // of the cores: (core, address) -> what has come
static std::vector<std::function<void()>> reads, writes;
using Word = volatile uint32_t;
static Word* words(uint32_t address) { return memory+address/4; }
static void stop(uint32_t error, uint32_t value) { std::printf("stopped: %u, %u\n", error, value), std::exit(1); }
template <class T> T get_arg_val(uint32_t) { return bank; }
inline void invalidate_l1_cache() {}
inline uint64_t get_noc_addr_helper(uint32_t xy, uint32_t address) { return uint64_t(xy) << 32 | address; }
static void finish(std::vector<std::function<void()>>& some, size_t left) {
    while (some.size() > left) some.front()(), some.erase(some.begin());
}
namespace experimental {
// Every 64 bytes begin with where they were: bank and address
template <bool> void dma_async_read(uint8_t, uint64_t from, uint32_t to, uint32_t bytes) {
    if (bytes > chunk || reads.size() > 2) std::puts("too much"), std::exit(1);
    for (auto& b : pending) if (b.arrive && to == base+(b.id-1)*(3*chunk/slots)) std::puts("slot still in use"), std::exit(1);
    reads.push_back([=] { for (uint32_t i = 0; i < bytes; i += 64) memory[(to+i)/4] = bank << 28 | uint32_t(from+i); });
    if (!late) finish(reads, 0);
}
inline void dma_async_read_wait_n(uint8_t, uint32_t n) { finish(reads, n); }
inline void dma_async_read_barrier(uint8_t) { finish(reads, 0); }
}
static void deliver(uint32_t from, uint64_t to, uint32_t bytes) {
    for (uint32_t i = 0; i < bytes; i += 64) if (!there.emplace(to+i, memory[(from+i)/4]).second) std::puts("twice"), std::exit(1);
}
inline bool noc_cmd_buf_ready(uint32_t, uint32_t) {
    if (!delay) return true;
    --delay;
    return false;
}
static void answer(Block& b) { b.arrive(); b.arrive = {}; }
template <bool count, bool posted> void noc_async_write_one_packet_with_trid(uint32_t from, uint64_t to, uint32_t bytes, uint32_t id, uint8_t, uint8_t, uint32_t) {
    while (!noc_cmd_buf_ready(noc_index, write_cmd_buf)) {}
    if (!(blocks || columns) || posted || !count || id != 1+sent%slots || from != base+(id-1)*(3*chunk/slots) || bytes > 3*chunk/slots) std::puts("wrong block write"), std::exit(1);
    const uint32_t receivers = (((words(mail)[1] >> 8 & 255)/8)+1-side)/2;
    const uint64_t flag = get_noc_addr_helper(to >> 32, flags+(columns ? 0 : 4*(sent/receivers%2)));
    ++sent;
    pending.push_back({id, flag, [=] { deliver(from, to, bytes); }});
    tag = id, posted_state = false, delay = 2*late;
    if (!late) answer(pending.back());
}
inline bool ncrisc_noc_nonposted_write_with_transaction_id_flushed(uint32_t, uint32_t id) {
    if (delay && id == tag) return true;                // nothing counted yet
    if (pending.size() == slots-1 && !reads.empty()) overlapped = true;
    for (auto& b : pending) if (b.id == id && b.arrive) {
        // At the first poll the answer can come for the newer block instead.
        answer(late == 2 && !delay && pending.back().arrive ? pending.back() : b);
        return false;
    }
    return true;
}
inline void noc_async_write_set_trid(uint32_t id) { tag = id; }
template <uint32_t buf, uint32_t mode> void noc_write_init_state(uint32_t, uint32_t vc) {
    posted_state = buf == write_cmd_buf && mode == CQ_NOC_mkP && vc == NOC_UNICAST_WRITE_VC;
}
template <bool, bool posted> void noc_async_write_one_packet(uint32_t from, uint64_t to, uint32_t bytes, uint8_t, uint32_t) {
    if (blocks || columns || !posted) std::puts("wrong write mode"), std::exit(1);
    writes.push_back([=] { deliver(from, to, bytes); });
    if (!late) finish(writes, 0);
}
inline void noc_async_posted_writes_flushed() { finish(writes, 0); }
template <bool> void noc_semaphore_inc(uint64_t to, uint32_t by, uint8_t, uint32_t) {
    if (blocks || columns) {
        if (pending.empty() || pending.front().flag != to || pending.front().arrive) std::puts("early or out of order flag"), std::exit(1);
        pending.erase(pending.begin());
    }
    there[to] += by;
}
inline void noc_async_atomic_barrier(uint8_t) {}

LETTER

int main(int n, char** a) {
    const uint32_t kind = std::atoi(a[1]);
    blocks = (kind&15) == 3, columns = (kind&15) == 2;
    late = std::atoi(a[2]);
    // Seven of the ten matrices of a step are needed earlier than what a letter asks for: with room for one of the four before the eighth it waits.
    for (uint32_t at = 0; at < 10; ++at) {
        words(mail)[0] = 1+16*7;
        if (Letter::now(at, 10, true) != (at < 3 || at > 6) || !Letter::now(at, 10, false)) return std::puts("not in its turn"), 1;
        words(mail)[0] = 0;
        if (Letter::now(at, 10, true) || Letter::now(at, 10, false)) return std::puts("there is no letter"), 1;
    }
    for (bank = 0; bank < 8; ++bank)
        for (side = 0; side < 2; ++side) {
            const auto line = words(mail), fact = words(facts);
            fact[0] = std::atoi(a[3]);                                                  // statements, not a comma: GCC 13 refuses
            fact[1] = std::atoi(a[4]);                                                  // a volatile assignment as a value
            for (uint32_t i = 0; i < cores; ++i) fact[2+i] = 1000+i;                    // the place of core number i
            line[0] = kind; line[1] = std::atoi(a[6]); line[2] = std::atoi(a[5]); line[3] = flags;
            for (int i = 7; i < n; ++i) { line[4+(i-7)/3*4] = kind; line[5+(i-7)/3*4+(i-7)%3] = std::strtoul(a[i], nullptr, 10); }
            sent = 0, overlapped = false;
            slots = 4;
            for (uint32_t i = 1; blocks && i <= (line[1]&15); ++i) if ((line[4*i+2]&0xffff) > 3*chunk/4) slots = 3;
            Letter::push(side);
            if (late && sent >= slots && !overlapped) return std::puts("no read behind the writes"), 1;
            if (tag || !posted_state || delay || !pending.empty()) return std::puts("not ready for the ring"), 1;
            for (uint32_t i = 0; i < mail_lines; ++i) if (line[4*i]) return std::puts("a line of the letter still has its kind"), 1;
            if (writes.size() || reads.size()) return std::puts("something is under way"), 1;
        }
    for (auto [to, value] : there) std::printf("%u %u %u\n", uint32_t(to >> 32), uint32_t(to), value);
}
