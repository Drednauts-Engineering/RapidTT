// One data mover of a program with v41_graph.hpp, on the host: its tensors are plain memory, and the pages of its circular
// buffer an array. Buffers from 24 on are its scratch. KERNEL is the source. Every access is checked; run() returns the
// first error, or 0.
#include <cstdint>
#include <cstring>
#include <sys/mman.h>

#define tt_l1_ptr
struct Tensor { uint8_t* data; uint64_t pages, pitch; };
static const Tensor* tensors;
static const uint32_t* runtime;
static uint32_t words, page_bytes, page_count, page;
static uint8_t *l1, *circular;

static void need(bool ok, int error) { if (!ok) throw error; }

// ---- what a kernel takes from api/dataflow/dataflow_api.h
template <class T> T get_arg_val(int i) { need(uint32_t(i) < words, 1); return runtime[i]; }
template <int> struct TensorAccessorArgs {};
struct TensorAccessor {
    TensorAccessorArgs<0> args;
    uint32_t base, pitch;                                   // tensor i is at address 64*(i+1)
    uint64_t get_noc_addr(uint32_t id, uint32_t offset = 0) const {
        const Tensor& t = tensors[base/64 - 1];
        need(base && base%64 == 0 && pitch == t.pitch && id < t.pages && offset < pitch, 2);
        return uint64_t(t.data) + uint64_t(id)*pitch + offset;
    }
};
static void in_l1(uint64_t at, uint32_t bytes) { need(at >= uint64_t(l1) && at+bytes <= uint64_t(l1)+2*page_bytes, 3); }
static void noc_async_read(uint64_t from, uint64_t to, uint32_t bytes) { in_l1(to, bytes); memcpy((void*)to, (void*)from, bytes); }
static void noc_async_write(uint64_t from, uint64_t to, uint32_t bytes) { in_l1(from, bytes); memcpy((void*)to, (void*)from, bytes); }
static void noc_async_read_barrier() {}
static void noc_async_write_barrier() {}
static void invalidate_l1_cache() {}
static uint32_t get_write_ptr(int buffer) { return uint32_t(uint64_t(l1)) + (buffer >= 24)*page_bytes; }
static uint32_t get_read_ptr(int) { return uint32_t(uint64_t(l1)); }
static void cb_reserve_back(int, int) { need(page < page_count, 4); }
static void cb_push_back(int, int) { memcpy(circular + uint64_t(page++)*page_bytes, l1, page_bytes); }
static void cb_wait_front(int, int) { need(page < page_count, 4); memcpy(l1, circular + uint64_t(page)*page_bytes, page_bytes); }
static void cb_pop_front(int, int) { ++page; }

#include KERNEL

extern "C" int run(const Tensor* t, const uint32_t* args, uint32_t count, uint8_t* pages, uint32_t bytes, uint32_t number) {
    constexpr uint32_t room = 1 << 20;                      // below 4 GiB: an address in L1 has 32 bits
    if (!l1) l1 = (uint8_t*)mmap(nullptr, room, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (l1 == MAP_FAILED || 2*bytes > room) return 5;
    memset(l1, 0xee, room);
    tensors = t; runtime = args; words = count; circular = pages; page_bytes = bytes; page_count = number; page = 0;
    try { kernel_main(); } catch (int error) { return error; }
    return page == number ? 0 : 6;
}
