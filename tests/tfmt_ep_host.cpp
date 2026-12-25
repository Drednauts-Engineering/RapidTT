// Host model of kernels/v41_expert_products_io.cpp (DM0 + DM1) and kernels/v41_expert_products_compute.cpp for one program (Gate or
// Down), every worker in turn: three threads with real CB credits, NoC reads delayed until their barrier /
// transaction-id flush (random), writes delayed until the write barrier, tagged weight pages and outputs
// instead of arithmetic, XCAST / XONE emulated for the other workers. The kernels are compiled as the engine does it
// (expert_products._VARIANT); EP_EARLY adds the two sender cores that a Down of card 1 signals after each wave.
// Input (stdin, u32): batch, count, seed, then per job: gu, dn, kind, n, rows[n], coeff[n]; Down also
// reads the Gate run's mid. kind: 0 GDDR, 1 RAM, 2 RAM fill, 3 invalid GDDR home, 4 RAM truncated segment, 5 brought: other cores put the
// packets of RAM into its home meanwhile (EXPERT_ASIDE), 6 refused by them. With EXPERT_FILL_TB a compact expert (format 1) fills a compact home.
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <thread>
#include <vector>
#include <stdint.h>
#include "noc_address.hpp"

#ifndef EXPERT_ASIDE
#define EXPERT_ASIDE 0
#endif
constexpr unsigned GATEP = TEST_GATE, BLOCKS = GATEP ? 20 : 9, XT = BLOCKS*8, K = BLOCKS*256, M = RAPIDTT_ROWS;
constexpr unsigned STRIPES = RAPIDTT_STRIPES, WORKERS = RAPIDTT_WORKERS, SLOTS = RAPIDTT_JOB_SLOTS;
constexpr unsigned STRIDE = BLOCKS, OPS = GATEP ? 2 : 1, BURST = RAPIDTT_BURST;
constexpr unsigned capacity[32] = {CAPS}, psize[32] = {PSIZE};
constexpr uint64_t DRAM = 1ull << 40, RAM = 2ull << 40, ASIDE = 4ull << 40;
std::atomic<uint32_t> pace_clock{0};
#ifndef TEST_PACE_STEP
#define TEST_PACE_STEP 211
#endif
#define EP_PACE_TICK() (pace_clock.fetch_add(TEST_PACE_STEP) + TEST_PACE_STEP)

// ---------------------------------------------------------------- memory
alignas(64) uint8_t l1[1u << 21];
alignas(64) uint32_t mailbox[128];
alignas(64) uint8_t zeros[512];
struct Region { uint32_t base; std::vector<uint8_t> data; };
std::vector<Region> dram;
std::vector<std::vector<uint8_t>> ram;
uint32_t dram_next = 0x10000000u;
uint32_t dram_alloc(size_t bytes) {
    const uint32_t base = dram_next;
    dram.push_back({base, std::vector<uint8_t>(bytes)});
    dram_next += (uint32_t(bytes) + 0xfffu) & ~0xfffu;
    return base;
}
alignas(16) uint32_t arrived_line[4];            // how far the borrowed cores are: in the L1 of the first of them
uint8_t* host(uint64_t a, unsigned n) {
    if (a & ASIDE) { assert(n == 16 && uint32_t(a) == 0x2000); return reinterpret_cast<uint8_t*>(arrived_line); }
    if (a & RAM) {
        const unsigned seg = (a >> 32) & 0xff; const uint64_t off = a & 0xffffffffu;
        assert(seg < ram.size() && off + n <= ram[seg].size());
        return ram[seg].data() + off;
    }
    if (a & DRAM) {
        const uint32_t v = uint32_t(a);
        for (auto& r : dram) if (v >= r.base && v + n <= r.base + r.data.size()) return r.data.data() + (v - r.base);
        std::fprintf(stderr, "bad DRAM address %08x+%u\n", v, n); std::abort();
    }
    auto* p = reinterpret_cast<uint8_t*>(uintptr_t(a));
    const bool ok = (p >= l1 && p + n <= l1 + sizeof l1) || (p >= (uint8_t*)mailbox && p + n <= (uint8_t*)(mailbox+128)) ||
                    (p >= zeros && p + n <= zeros + sizeof zeros);
    if (!ok) { std::fprintf(stderr, "bad L1 address %lx+%u\n", (unsigned long)a, n); std::abort(); }
    return p;
}
uint32_t laddr(const void* p) { return uint32_t(uintptr_t(p)); }

// ---------------------------------------------------------------- watchdog
std::atomic<long> progress{0};
std::atomic<bool> stop_all{false};
void tick() { progress.fetch_add(1, std::memory_order_relaxed); }
thread_local unsigned noc_index;
thread_local std::mt19937 rng;
template<class F> void spin(F ready, const char* what, unsigned id) {
    auto last = progress.load(); auto t0 = std::chrono::steady_clock::now();
    while (!ready()) {
        std::this_thread::yield();
        if (progress.load() != last) { last = progress.load(); t0 = std::chrono::steady_clock::now(); }
        else if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(4)) {
            std::fprintf(stderr, "DEADLOCK: thread %u waits on %s %u\n", noc_index, what, id); std::abort();
        }
    }
}

// ---------------------------------------------------------------- CBs
struct CB { std::atomic<unsigned> in{0}, out{0}; uint32_t base = 0; };
CB cbs[32];
void cb_layout() {
    uint32_t at = laddr(l1);
    int alias[32] = {};
    alias[4] = 1; alias[10] = 7; alias[11] = 7; alias[9] = 8; alias[14] = 6;
    alias[18] = alias[19] = 17; alias[21] = 20;
    for (unsigned i = 0; i < 32; ++i) {
        if (!capacity[i]) continue;
        if (alias[i]) { cbs[i].base = cbs[alias[i]].base; continue; }
        cbs[i].base = at;
        at += (capacity[i]*psize[i] + 63) & ~63u;
        assert(at <= laddr(l1) + sizeof l1);
    }
}
std::atomic<unsigned> x_armed{0};   // TEST_X_EARLY: X arrives while DM1 still polls for it (0 before, 1 polling, 2 done)
void cb_reserve_back(unsigned i, unsigned n) {
    if (i == 0 && noc_index == 1 && x_armed.load() == 0) x_armed = 1;
    assert(capacity[i] && n && n <= capacity[i]);
    spin([&]{ return cbs[i].in.load() - cbs[i].out.load() + n <= capacity[i]; }, "reserve", i);
}
bool cb_pages_reservable_at_back(unsigned i, unsigned n) {
    assert(capacity[i]); return cbs[i].in.load() - cbs[i].out.load() + n <= capacity[i];
}
thread_local unsigned rd_open;
void cb_push_back(unsigned i, unsigned n) {
    assert(cbs[i].in.load() - cbs[i].out.load() + n <= capacity[i] && cbs[i].in%capacity[i]+n<=capacity[i]);
    cbs[i].in.fetch_add(n); tick();
}
void cb_wait_front(unsigned i, unsigned n) {
    assert(capacity[i] && n <= capacity[i]);
    spin([&]{ return cbs[i].in.load() - cbs[i].out.load() >= n; }, "wait", i);
}
void cb_pop_front(unsigned i, unsigned n) {
    assert(cbs[i].in.load() - cbs[i].out.load() >= n);
    cbs[i].out.fetch_add(n); tick();
}
uint32_t get_write_ptr(unsigned i) { return cbs[i].base + (cbs[i].in.load() % capacity[i])*psize[i]; }
uint32_t get_read_ptr(unsigned i) { return cbs[i].base + (cbs[i].out.load() % capacity[i])*psize[i]; }

// ---------------------------------------------------------------- NoC
struct Xfer { uint64_t src, dst; unsigned n, trid; };
thread_local std::vector<Xfer> reads, writes;
thread_local unsigned trid_now, state_bytes, uncounted, counted;
void land(const Xfer& x) { std::memcpy(host(x.dst, x.n), host(x.src, x.n), x.n); }
void bring_more();
void issue_read(uint64_t src, uint64_t dst, unsigned n) {
    assert(noc_index < 2 && n && n <= 16384);
    src = noc_address::use(src, noc_index);
    host(src, n); host(dst, n);
    if (src & ASIDE) bring_more();
    reads.push_back({src, dst, n, trid_now});
}
constexpr unsigned read_cmd_buf = 0;
constexpr int noc_mode = 0;
enum CQNocFlags { CQ_NOC_SNDL }; enum CQNocSend { CQ_NOC_SEND }; enum CQNocWait { CQ_NOC_WAIT };
constexpr unsigned NOC_MAX_BURST_SIZE = 16384, MEM_ZEROS_SIZE = 512;
const uint32_t MEM_ZEROS_BASE = laddr(zeros);
#define NOC_DRAM_READ_ALIGNMENT_BYTES 64
#define NOC_L1_READ_ALIGNMENT_BYTES 16
uint64_t get_noc_addr(uint32_t l1addr) { return l1addr; }
bool noc_cmd_buf_ready(unsigned, unsigned) { return true; }
template<unsigned> void noc_read_init_state(unsigned noc) { assert(noc == 0 && noc_index == 0); }
template<auto...> void noc_read_with_state(unsigned noc, unsigned xy, uint64_t src, uint32_t dst, uint32_t n) {
    assert(noc == 0 && noc_index == 0 && xy == 7 && (src & RAM) && !(src & 63) && !(dst & 63));
    issue_read(src, dst, n);
}
void noc_async_read_clear_pcie_state(unsigned noc, unsigned) { assert(noc == 0); }
void noc_async_read(uint64_t src, uint32_t dst, unsigned n) {
    assert(!((src ^ dst) & 15));
    for (unsigned at = 0; at < n; at += 16384) issue_read(src+at, dst+at, std::min(16384u, n-at));
}
void noc_async_read_one_packet(uint64_t src, uint32_t dst, unsigned n) { assert(!((src ^ dst) & 15)); issue_read(src, dst, n); }
void noc_async_read_set_trid(unsigned t = 0, unsigned = 0) { assert(t < 16); trid_now = t; }
void land_trid(int t) {
    std::vector<Xfer> keep;
    for (auto& x : reads) if (t < 0 || x.trid == unsigned(t)) land(x); else keep.push_back(x);
    reads.swap(keep);
}
void noc_async_read_barrier() { assert(counted == uncounted); counted = uncounted = 0; land_trid(-1); tick(); }
void noc_async_read_barrier_with_trid(unsigned t, unsigned = 0) { land_trid(int(t)); tick(); }
bool ncrisc_noc_read_with_transaction_id_flushed(unsigned, unsigned t) {
    bool any = false;
    for (auto& x : reads) any = any || x.trid == t;
    if (!any) return true;
    if (rng() % 3) return false;
    land_trid(int(t)); tick();
    return true;
}
void invalidate_l1_cache();
void noc_async_read_one_packet_set_state(uint64_t, unsigned n) { state_bytes = n; }
template<bool account> void noc_async_read_one_packet_with_state(uint32_t src, uint32_t dst) {
    assert(!((src ^ dst) & 15)); issue_read(src, dst, state_bytes); uncounted += !account;
}
void noc_async_read_inc_num_issued(unsigned n) { counted += n; }
void noc_async_write(uint32_t src, uint64_t dst, unsigned n) {
    assert(noc_index < 2 && n && n <= 16384 && !((src ^ dst) & 15));
    dst = noc_address::use(dst, noc_index);
    host(src, n); host(dst, n); writes.push_back({src, dst, n, 0});
}
void noc_async_write_one_packet(uint32_t src, uint64_t dst, unsigned n) { noc_async_write(src, dst, n); }
thread_local std::vector<std::vector<uint8_t>> sent;
void noc_async_writes_flushed() {
    sent.resize(writes.size());
    for (size_t i = 0; i < writes.size(); ++i)
        if (sent[i].empty()) { const auto* p = host(writes[i].src, writes[i].n); sent[i].assign(p, p + writes[i].n); }
    tick();
}
void noc_async_write_barrier() {
    for (size_t i = 0; i < writes.size(); ++i) {
        if (i < sent.size() && !sent[i].empty()) std::memcpy(host(writes[i].dst, writes[i].n), sent[i].data(), writes[i].n);
        else land(writes[i]);
    }
    writes.clear(); sent.clear(); tick();
}

template<unsigned N> struct TensorAccessorArgs {
    static constexpr unsigned next_compile_time_args_offset() { return N+1; }
};
struct TensorAccessor {
    uint32_t base, page;
    template<unsigned N> TensorAccessor(TensorAccessorArgs<N>, uint32_t b, uint32_t p = 320) : base(b), page(p) {}
    uint64_t get_noc_addr(uint32_t i, uint32_t off = 0, unsigned noc = noc_index) const {
        return noc_address::resolve(DRAM | (uint64_t(base) + uint64_t(i)*page + off), noc);
    }
};
void noc_async_read_page(uint32_t i, const TensorAccessor& t, uint32_t dst) { issue_read(t.get_noc_addr(i), dst, t.page); }

// ---------------------------------------------------------------- the scenario
#ifndef TEST_XBAD
#define TEST_XBAD 0
#endif
struct Spec { unsigned gu, dn, kind, n, rows[8]; uint32_t coeff[8]; };
unsigned batch, count, worker;
std::vector<Spec> spec;
uint32_t reply_addr, maps_addr, common_addr, remote_addr;
uint32_t jobs_addr, x_addr, mid_addr, y_addr, pages_addr, h_addr, flag_addr;
uint32_t table[SLOTS][80];
std::vector<uint32_t> matrix(3*64);
std::vector<uint32_t> slot_addr(3*64);
unsigned order_[64], hot_;
unsigned pitch_of(unsigned f) { return f == 1 ? 1792 : f == 2 ? 2560 : 4608; }
unsigned fmt_of(const Spec& s) { return GATEP ? s.gu : s.dn; }
bool is_bad(const Spec& s) { return s.kind == 3 || s.kind == 4 || s.kind == 6 || TEST_XBAD; }
uint32_t page_tag(unsigned j, unsigned op, unsigned p) { return 0x40000000u | (j << 20) | (op << 18) | p; }
uint32_t out_word(unsigned j, unsigned s, unsigned lane, unsigned h, bool rot) {
    return 0x80000000u | (j << 22) | (s << 10) | (lane << 6) | (h << 5) | (rot ? 1 : 0);
}
uint16_t rot16(uint16_t v) { return v ^ 0x3c3c; }
uint16_t xval(unsigned r, unsigned c) { return uint16_t(0x1000 + r*7919 + c*31); }
#if EXPERT_FILL_TB
constexpr bool fills_tb = true;
#else
constexpr bool fills_tb = false;
#endif
uint32_t* jobw(unsigned j) { return reinterpret_cast<uint32_t*>(host(DRAM | (uint64_t(jobs_addr) + j*320), 320)); }

// ---------------------------------------------------------------- compute model (one thread)
struct Item { unsigned e, orig, stripe; bool cold; };
std::vector<Item> items;
unsigned item_at, srcA, k_seen, op_seen, b_seen;
bool rot_staged, rotated, glu;
constexpr unsigned SrcOrderReverse = 0;
enum class SrcOrder { Reverse };
enum class VectorMode { None, C, R, RC };
enum class p_dim_stride_target { IGNORE };
#define UNPACK(x) x
#define MATH(x) x
#define DST_ACCUM_MODE true
unsigned unpack_dst_format[32];
struct CbIf { unsigned fifo_page_size, fifo_wr_tile_ptr; } cbif[32];
CbIf& get_local_cb_interface(unsigned id) { cbif[id].fifo_page_size=psize[id]; return cbif[id]; }
#define PACK(x) x
unsigned get_operand_id(unsigned cb) { return cb; }
unsigned get_operand_face_r_dim(unsigned) { return 16; }
unsigned get_operand_num_faces(unsigned) { return 4; }
template<bool, p_dim_stride_target, bool> void _llk_unpack_reconfig_data_format_srca_impl_(unsigned f, unsigned, unsigned page, unsigned, unsigned) {
    assert(f == 15 && page == 320 && srcA == 4); srcA = 2;
}
unsigned declared(unsigned cb) { return cb == 20 ? 32 : cb == 24 ? 16 : 4; }
template<SrcOrder> void compute_kernel_hw_startup(unsigned a, unsigned b, unsigned c) { assert(!a && b == 1 && c == 16); srcA = 4; }
void reconfig_data_format_srca(unsigned cb) { srcA = declared(cb); }
void reconfig_data_format_srca(unsigned old, unsigned cb) { if (declared(old) != declared(cb) || srcA != declared(cb)) srcA = declared(cb); }
unsigned mm_in0, mm_in1;
void matmul_init(unsigned a, unsigned b, unsigned t) { mm_in0 = a; mm_in1 = b; (void)t; }
void clamped_silu_glu_tile_init() {}
void tile_regs_acquire() {} void tile_regs_commit() {} void tile_regs_wait() {} void tile_regs_release() {}
uint32_t read_tile_value(unsigned cb, unsigned i, unsigned w) {
    assert(cbs[cb].in.load() - cbs[cb].out.load() > i && w < psize[cb]/4);
    return reinterpret_cast<const uint32_t*>(uintptr_t(get_read_ptr(cb) + i*psize[cb]))[w];
}
uintptr_t get_tile_address(unsigned cb, unsigned i) { return get_read_ptr(cb) + i*psize[cb]; }
uint32_t expected_x(unsigned lane, unsigned f, unsigned w);
void check_x(const Item& it) {
    const auto* cb0 = reinterpret_cast<const uint32_t*>(uintptr_t(get_read_ptr(0)));
    if (GATEP) {
        unsigned mask = 0;
        for (unsigned j = 0; j < count; ++j) for (unsigned r = 0; r < spec[j].n; ++r) mask |= 1u << spec[j].rows[r];
        for (unsigned l = 0; l < M; ++l) if (mask >> l & 1)
            for (unsigned f = 0; f < 2*XT; ++f) for (unsigned w = 0; w < 8; ++w)
                if (cb0[(f*M+l)*8+w] != expected_x(l, f, w)) {
                    std::fprintf(stderr, "X mismatch worker %u lane %u face %u\n", worker, l, f); std::abort();
                }
    } else {
        const uint32_t* job = table[it.orig];
        const unsigned window = job[14], span = job[15];
        const auto* mid = reinterpret_cast<const uint32_t*>(host(DRAM | (uint64_t(mid_addr) + window*4608ull), span*4608));
        for (unsigned l = 0; l < span; ++l) for (unsigned f = 0; f < 2*XT; ++f) for (unsigned w = 0; w < 8; ++w)
            if (cb0[(f*M+l)*8+w] != mid[(f*span+l)*8+w]) {
                std::fprintf(stderr, "Mid window mismatch worker %u job %u lane %u face %u\n", worker, it.orig, l, f); std::abort();
            }
    }
}
void pack_tile(unsigned, unsigned);
#include "ti_sim.hpp"
void matmul_tiles(unsigned a, unsigned b, unsigned i0, unsigned i1, unsigned d) {
    if (b == 24) {
        assert(srcA == 16 && !i1 && !d && a == mm_in0 && b == mm_in1);
        if (a == 26) { assert(rot_staged && !rotated); rotated = true; }
        else assert(a == 25 && i0 < 2);
        return;
    }
    assert(item_at < items.size() && !a && mm_in0 == 0);
    const Item& it = items[item_at];
    const Spec& s = spec[it.orig];
    const bool ti = fmt_of(s) == 1;
    const unsigned fmt = ti ? 2 : fmt_of(s), pitch = pitch_of(fmt);
    assert(srcA == fmt);
    const unsigned want = ti ? 19 : it.cold ? (fmt == 2 ? 13 : 12) : (fmt == 2 ? 6 : 1);
    if (b != want) { std::fprintf(stderr, "weight CB %u != %u (job %u cold %d)\n", b, want, it.orig, it.cold); std::abort(); }
    assert(cbs[0].in.load() - cbs[0].out.load() >= XT);
    if (!k_seen && !op_seen && !b_seen) check_x(it);
    assert(d == op_seen && i0 == k_seen && i1 == k_seen%(BURST*8));
    const auto* page = reinterpret_cast<const uint32_t*>(uintptr_t(get_read_ptr(b) + (i1/8)*pitch));
    const unsigned p = it.stripe*STRIDE + i0/8;
    const bool bad = is_bad(s);
#ifndef EP_KNOCK
#if EXPERT_WARM == 2
    if (!bad && ti && i1%8==0) (it.cold ? check_ti : check_tb)((const uint8_t*)page,it.orig,op_seen,p);
#else
    if (!bad && ti && i1%8==0) check_ti((const uint8_t*)page,it.orig,op_seen,p);
#endif
#endif
    // Check word 0 (DM0), midpoint (DM0/DM1), and tail word (always DM1 even under 60/40 asymmetric Down split).
    if (!bad && !ti && (page[0] != page_tag(it.orig, op_seen, p) || page[pitch/8] != ~page_tag(it.orig, op_seen, p) ||
                        page[pitch/4 - 1] != (page_tag(it.orig, op_seen, p) ^ 0x55aa55aau))) {
        std::fprintf(stderr, "weight tag job %u op %u page %u: %08x %08x %08x\n",
                     it.orig, op_seen, p, page[0], page[pitch/8], page[pitch/4 - 1]);
        std::abort();
    }
    if (++k_seen == XT) { k_seen = 0; ++op_seen; }
}
// What the kernel says once for up to 16 tiles (v41_unpack_run.hpp), and the sums of the phases (v41_phase_sums.hpp): here every tile is a product again.
#define tiles tiles_on_a_card
#include "v41_unpack_run.hpp"
#include "v41_phase_sums.hpp"
#undef tiles
struct { unsigned x, m, at, first, inputs; } told;
unsigned summed;                    // a bit for every sum that has its phases together
namespace run {
void tiles(unsigned x, unsigned m, unsigned at, unsigned first, unsigned inputs) {
    assert(!told.inputs && inputs && inputs <= MOST);
    told = {x, m, at, first, inputs};
}
}
namespace sums {
template <uint32_t rows, uint32_t phases, uint32_t more> void begin() { static_assert(rows == M && phases == 2 && more == 2); }
template <uint32_t, uint32_t> void add(uint32_t to, uint32_t n) {
    assert(n == told.inputs && !summed);
    for (unsigned i = 0; i < n; ++i) matmul_tiles(told.x, told.m, told.at+i, told.first+i, to);
    told.inputs = 0;
}
template <uint32_t, uint32_t> void end(uint32_t tile) { assert(op_seen == OPS && tile < OPS && !(summed >> tile & 1)); summed |= 1u << tile; }
}
void clamped_silu_glu_tile(unsigned, unsigned, unsigned, VectorMode v) { assert(GATEP && v == VectorMode::R && op_seen == 2 && summed == 3); glu = true; }
// The DST tile: these models have one pair of products at a time, so it is always the first one.
void scale_gate_rows(const volatile uint32_t* coeff, uint32_t dst_idx = 0) {
    const Item& it = items[item_at];
    assert(!dst_idx && glu && coeff == reinterpret_cast<const volatile uint32_t*>(get_tile_address(10, 0)) + 80*it.orig + 5);
    for (unsigned l = 0; l < M; ++l) assert(coeff[l] == table[it.orig][5+l]);
}
void pack_tile(unsigned i, unsigned cb) {
    if (cb == 20) {                 // tb_pack(): the packet in DST goes behind the page that the weights came from
        assert(EXPERT_COLD && i < BURST);
        memcpy(host(get_read_ptr(20) + 4096*i + 2048, 1792), dst + 64, 1792);
        return;
    }
    if (cb == 17) {
        auto &offset = cbif[17].fifo_wr_tile_ptr;
        assert(i<8 && offset*16%320==64 && psize[17]==320);
        memcpy(host(get_write_ptr(cb)+offset*16,256),dst+512*i,256);
        offset+=psize[17]/16;
        return;
    }
    assert(!i);
    if (cb == 27) {
        static thread_local unsigned t = 0;
        const auto* in = reinterpret_cast<const uint16_t*>(uintptr_t(get_read_ptr(25) + t*psize[25]));
        auto* out = reinterpret_cast<uint16_t*>(uintptr_t(get_write_ptr(27)));
        for (unsigned v = 0; v < psize[27]/2; ++v) out[v] = rot16(in[v]);
        t = (t+1) % 2;
        return;
    }
    if (cb == 26) { assert(GATEP && glu && !rot_staged); rot_staged = true; return; }
    assert(cb == 16 && item_at < items.size() && op_seen == OPS && summed == (1u << OPS)-1 && !told.inputs);
    const Item& it = items[item_at];
    const bool rot = GATEP && spec[it.orig].dn != 4;
    assert(rotated == rot && rot_staged == rot && glu == bool(GATEP));
    auto* out = reinterpret_cast<uint32_t*>(uintptr_t(get_write_ptr(16)));
    const unsigned words = GATEP ? 8 : 16;
    for (unsigned h = 0; h < 2; ++h) for (unsigned l = 0; l < M; ++l) for (unsigned w = 0; w < words; ++w)
        out[(h*M + l)*words + w] = out_word(it.orig, it.stripe, l, h, rot);
    ++item_at; op_seen = summed = 0; rotated = rot_staged = glu = false;
}

// ---------------------------------------------------------------- XCAST / XONE emulation
#define tt_l1_ptr
struct VCoord { unsigned x, y; };
VCoord get_virtual_coord_from_worker_logical_coord(unsigned x, unsigned y) { return {x, y}; }
uint64_t get_noc_multicast_addr(unsigned x0, unsigned y0, unsigned x1, unsigned y1, uint32_t a) {
#ifdef EXPERT_XCAST
    if (noc_index == 1) {
        assert(x0 == RAPIDTT_GRID_X - 1 && y0 == RAPIDTT_GRID_Y - 1 && x1 == 0 && y1 == 0);
        return a;
    }
    assert(noc_index == 0 && x0 == 0 && y0 == 0 && x1 == RAPIDTT_GRID_X - 1 && y1 == RAPIDTT_GRID_Y - 1);
    return a;
#else
    (void)x1; (void)y1;
    assert(!x0 && !y0); return a;
#endif
}
uint64_t get_noc_addr(unsigned x, unsigned y, uint32_t a) {
    if (x == 12) { assert(y == 4 && a == 0x2000 && !noc_index); return ASIDE | a; }
    if (a>=remote_addr && a<remote_addr+16384) {
        assert(x<11 && y<10);
        return DRAM | (a + (x+y*11)*16384);
    }
#ifdef EXPERT_XCAST
    if (x == RAPIDTT_GRID_X - 1 && y == RAPIDTT_GRID_Y - 1) return a;
#endif
#ifdef EP_EARLY
    if (y == 1 && (x == 0 || x == 5) && a >= laddr(mailbox) && a <= laddr(mailbox)+16) return (uint64_t(x+y*11) << 32) | a;
#endif
    assert(!x && !y); return a;
}
std::atomic<unsigned> arrived{0};
unsigned mb(volatile uint32_t* p) { return unsigned(reinterpret_cast<volatile uint8_t*>(p) - reinterpret_cast<volatile uint8_t*>(mailbox)); }
void fill_slice(unsigned w);
std::atomic<unsigned> arrived1{0};
void invalidate_l1_cache() {
#if defined(TEST_X_EARLY) && defined(EXPERT_XCAST)
    if (noc_index == 1 && worker > 0 && worker < WORKERS - 1 && x_armed.load() == 1 && mailbox[16] == 0 && mailbox[24] == 0) {
        if (worker >= 80 || (worker < 40 ? arrived.load() : arrived1.load()) == 1) {
            for (unsigned w = 0; w < 80; ++w) fill_slice(w);
            mailbox[16] = mailbox[24] = 1;
            x_armed = 2;
        }
    }
#endif
}
unsigned w3_mcast0_bytes = 0, w3_mcast1_bytes = 0;
#ifdef EP_EARLY
unsigned early_signals[4];          // of this worker: wave 0 and 1, to the cores (0,1) and (5,1)
#endif
void noc_semaphore_inc(uint64_t a, unsigned v) {
#ifdef EP_EARLY
    if (noc_index == 1) {
        assert(writes.empty() && v == 1);
        const unsigned which = unsigned(a >> 32), off = unsigned(a) - laddr(mailbox);
        assert((which == 11 || which == 16) && (off == 0 || off == 16));
        assert(!early_signals[off/16*2 + (which == 16)]++);
        return;
    }
#endif
    assert(noc_index == 0 && worker && v == 1);
#ifdef EXPERT_XCAST
    if (uint32_t(a) == laddr(mailbox) + 48) { assert(worker > 0 && worker < 40); arrived = 1; }
    else if (uint32_t(a) == laddr(mailbox) + 80) { assert(worker >= 40 && worker < 80 && worker != WORKERS - 1); arrived1 = 1; }
    else assert(uint32_t(a) == laddr(mailbox));
#else
    if (uint32_t(a) == laddr(mailbox) + 48) { assert(worker < 80); arrived = 1; }
    else assert(uint32_t(a) == laddr(mailbox));
#endif
}
void noc_async_atomic_barrier() {}
void noc_semaphore_set(volatile uint32_t* p, uint32_t v) { assert(mb(p) % 16 == 0); *p = v; }
void noc_semaphore_wait(volatile uint32_t* p, uint32_t v) {
    const unsigned o = mb(p);
    if (o == 0) { assert(!worker && v == WORKERS-1); return; }
    if (o == 16) { assert(worker && v == 1); *p = 1; return; }
#ifdef EXPERT_XCAST
    if (o == 48) {
        assert(!worker && noc_index == 0 && v == 39);
        for (unsigned w = 1; w < 40; ++w) fill_slice(w);
        return;
    }
    if (o == 112) {
        assert(worker == WORKERS - 1 && WORKERS == 80 && noc_index == 1 && v == 1);
        spin([&]{ return *p == v; }, "one1", worker);
        return;
    }
    if (o == 80) {
        assert(worker == WORKERS - 1 && noc_index == 1 && v == (WORKERS == 80 ? 39u : 40u));
        for (unsigned w = 40; w < 80; ++w) if (w != worker) fill_slice(w);
        return;
    }
    if (o == 64) {
        x_armed = 2;
        assert(v == 1 && noc_index == 1);
        if (!worker) { spin([&]{ return *p == v; }, "ready0", 0); return; }
        if (worker > 0 && worker < 40) spin([&]{ return arrived.load() == 1; }, "arrive0", worker);
        for (unsigned w = 0; w < 40; ++w) fill_slice(w);
        *p = v;
        return;
    }
    assert(o == 96 && v == 1 && noc_index == 1);
    if (worker == WORKERS - 1) { spin([&]{ return *p == v; }, "ready1", worker); return; }
    if (worker >= 40 && worker < 80) spin([&]{ return arrived1.load() == 1; }, "arrive1", worker);
    for (unsigned w = 40; w < 80; ++w) fill_slice(w);
    *p = v;
    return;
#else
    if (o == 48) { assert(!worker && v == 79); for (unsigned w = 1; w < 80; ++w) fill_slice(w); return; }
    assert(o == 64 && v == 1 && noc_index == 1);
    if (!worker) { spin([&]{ return *p == v; }, "ready", 0); return; }
#ifdef EXPERT_XONE
    for (unsigned w = 0; w < 80; ++w) fill_slice(w);
    *p = v;
    return;
#endif
    if (worker < 80) spin([&]{ return arrived.load() == 1; }, "arrive", worker);
    for (unsigned w = 0; w < 80; ++w) if (w != worker) fill_slice(w);
    *p = v;
#endif
}
#ifdef EXPERT_XONE
unsigned xone_sent = 0;
#endif
void noc_semaphore_set_multicast(uint32_t src, uint64_t dst, unsigned n) {
#ifdef EXPERT_XCAST
    assert(n == WORKERS - 1 && (src & 15) == 0 && (dst & 15) == 0);
    if (noc_index == 0) {
        assert(!worker);
        if ((uint32_t(dst) - laddr(mailbox)) == 64) assert(w3_mcast0_bytes == 40 * 1024);
    } else {
        assert(noc_index == 1 && worker == WORKERS - 1);
        assert((uint32_t(src) - laddr(mailbox)) == 112 && (uint32_t(dst) - laddr(mailbox)) == 96);
        assert(w3_mcast1_bytes == 40 * 1024);
    }
#else
    assert(noc_index == 0 && !worker && n == WORKERS-1 && (src & 15) == (dst & 15));
#ifdef EXPERT_XONE
    if ((uint32_t(dst) - laddr(mailbox)) == 64) assert(xone_sent == 160*64);
#endif
#endif
}
void noc_async_write_multicast(uint32_t src, uint64_t dst, unsigned bytes, unsigned n) {
#ifdef EXPERT_XCAST
    assert(src == dst && n == WORKERS - 1 && (bytes == 8192 || bytes == 16384));
    if (noc_index == 0) {
        assert(!worker && src == cbs[0].base + w3_mcast0_bytes && w3_mcast0_bytes + bytes <= 40 * 1024);
        w3_mcast0_bytes += bytes;
    } else {
        assert(noc_index == 1 && worker == WORKERS - 1 &&
               src == cbs[0].base + 40 * 1024 + w3_mcast1_bytes && w3_mcast1_bytes + bytes <= 40 * 1024);
        w3_mcast1_bytes += bytes;
    }
#else
#ifdef EXPERT_XONE
    assert(noc_index == 0 && !worker && src == dst && n == WORKERS-1 && src == cbs[0].base + xone_sent && xone_sent + bytes <= 160*64);
    xone_sent += bytes;
#else
    assert(noc_index == 0 && n == WORKERS-1 &&
           ((!worker && src == dst && (bytes == 8192 || bytes == 16384)) ||
            (worker < 80 && bytes == 1024)));
#endif
#endif
}

// ---------------------------------------------------------------- kernels
uint32_t get_arg_dm(unsigned i) {
    if (EXPERT_ASIDE && i == 13) return 12 | 4 << 16;
    if (EXPERT_ASIDE && i == 14) return 0x2000;
    const uint32_t a[13] = {GATEP ? x_addr : mid_addr, GATEP ? mid_addr : y_addr, jobs_addr, worker,
                           EXPERT_COLD ? pages_addr : 0u, EXPERT_COLD ? 2u : 0u, h_addr, laddr(mailbox), remote_addr, reply_addr, maps_addr, common_addr,batch};
    assert(i < 13); return a[i];
}
template<class T> T get_arg_val(unsigned i) { return noc_index == 2 ? (assert(!i), worker) : get_arg_dm(i); }
constexpr unsigned dm0_args[] = {0, BLOCKS, GATEP ? 1u : 2u}, dm1_args[] = {1, BLOCKS, GATEP ? 1u : 2u};
constexpr unsigned c_args[] = {BLOCKS, GATEP};
#define get_compile_time_arg_val(i) dm0_args[i]
#define kernel_main reader
#include "v41_expert_products_io.cpp"
#undef kernel_main
#undef get_compile_time_arg_val
#define get_compile_time_arg_val(i) dm1_args[i]
#define kernel_main writer
#include "v41_expert_products_io.cpp"
#undef kernel_main
#undef get_compile_time_arg_val
#define get_compile_time_arg_val(i) c_args[i]
#define kernel_main compute
#include "v41_expert_products_compute.cpp"
#undef kernel_main

// ---------------------------------------------------------------- expectations
uint32_t expected_x(unsigned lane, unsigned f, unsigned w) {
    uint16_t a = xval(lane, 16*f + 2*w), b = xval(lane, 16*f + 2*w + 1);
#ifdef EXPERT_XROT
    a = rot16(a); b = rot16(b);
#endif
    return a | (uint32_t(b) << 16);
}
void fill_slice(unsigned w) {
    unsigned mask = table[0][13];
    auto* cb0 = reinterpret_cast<uint32_t*>(uintptr_t(cbs[0].base));
    for (unsigned l = 0; l < 8; ++l) if (mask >> l & 1)
        for (unsigned f = 4*w; f < 4*w+4; ++f) for (unsigned v = 0; v < 8; ++v) cb0[(f*M+l)*8+v] = expected_x(l, f, v);
}


// ---------------------------------------------------------------- the borrowed cores
// What they bring, by its record: a matrix as it is in RAM, each packet in its page of the home. Before a record is done nothing is there that
// this worker could use.
struct Brought { unsigned j, op; uint32_t home; std::vector<uint8_t> pages; };
std::vector<Brought> brought;
constexpr uint32_t FIRST = 0xfffffff0u;         // their count goes over the end of 32 bits
void show(const Brought& b, bool here) {
    const auto put = [&](unsigned page) {
        auto* to = host(DRAM | (b.home + uint64_t(page)*1920), 1920);
        if (here) std::memcpy(to, &b.pages[page*1920u], 1920); else std::memset(to, 0xee, 1920);
    };
    bool mine = false;
    for (const Item& it : items) if (it.orig == b.j) {
        for (unsigned k = 0; k < BLOCKS; ++k) put(bank_index(it.stripe*STRIDE + k));
        mine = true;
    }
    for (unsigned k = 0; mine && k < 8; ++k) put(1440 + k);
}
uint32_t least_done() {
    uint32_t n = ~0u;
    for (unsigned k = 0; k < EXPERT_ASIDE+0u; ++k) n = std::min(n, arrived_line[k] - FIRST);
    return n;
}
void begin_bringing() {
    const bool all = worker % 4 == 3;           // some come late, and find everybody there
    for (unsigned k = 0; k < 3; ++k) arrived_line[k] = FIRST + (all && k < EXPERT_ASIDE+0u ? brought.size() : 0);
    arrived_line[3] = 0;
    for (const auto& s : spec) arrived_line[3] |= s.kind == 6;
    for (const auto& b : brought) show(b, all);
}
void bring_more() {
    const uint32_t before = least_done();
    auto& core = arrived_line[rng() % (EXPERT_ASIDE+0u)];
    core = FIRST + std::min<uint32_t>(core - FIRST + rng() % 3, brought.size());
    for (uint32_t r = before; r < least_done(); ++r) show(brought[r], true);
}

int main() {
    unsigned seed;
    assert(std::fread(&batch, 4, 1, stdin) && std::fread(&count, 4, 1, stdin) && std::fread(&seed, 4, 1, stdin));
    assert(count <= SLOTS && M == (batch <= 1 ? 1 : batch <= 2 ? 2 : batch <= 4 ? 4 : 8));
    spec.resize(count);
    for (auto& s : spec) {
        assert(std::fread(&s, 16, 1, stdin) && s.n <= M);
        assert(std::fread(s.rows, 4, s.n, stdin) == s.n && std::fread(s.coeff, 4, s.n, stdin) == s.n);
    }
    unsigned row_slots[8] = {};
    unsigned mask = 0, first = 0;
    for (auto& s : spec) for (unsigned r = 0; r < s.n; ++r) mask |= 1u << s.rows[r];
    std::memset(table, 0, sizeof table);
    for (unsigned j = 0; j < count; ++j) {
        auto* t = table[j];
        t[3] = first; t[4] = spec[j].n; first += spec[j].n;
        for (unsigned r = 0; r < spec[j].n; ++r) { t[5+spec[j].rows[r]] = spec[j].coeff[r]; t[37+r] = spec[j].rows[r]; t[17+r] = row_slots[t[37+r]]++; assert(t[17+r]<6); }
        t[13] = mask;
        t[69] = spec[j].gu; t[70] = spec[j].dn;
    }
    for (unsigned j = 0; j < count; ) {
        const unsigned base = table[j][3];
        unsigned end = j+1, rows = spec[j].n;
        while (end < count && rows + spec[end].n <= M) rows += spec[end++].n;
        for (; j < end; ++j) { table[j][14] = base; table[j][15] = rows; }
    }
    if (count) table[0][77] = count;
    jobs_addr = dram_alloc(SLOTS*320);
    x_addr = dram_alloc(8*10240);
    mid_addr = dram_alloc(6*8*4608 + 4608);
    y_addr = dram_alloc(6*8*20480);
    h_addr = dram_alloc(2048);
    flag_addr = dram_alloc(64);
    remote_addr = dram_alloc(110*16384);
    reply_addr = dram_alloc((1+70*batch)*2048);
    maps_addr = dram_alloc(64*batch);
    common_addr = dram_alloc(20480*batch);
    memset(host(DRAM|maps_addr,64*batch),0x37,64*batch);
    memset(host(DRAM|common_addr,20480*batch),0xc5,20480*batch);
    auto middle = [&](unsigned base, unsigned face, unsigned lane) {
        const unsigned row = base/3, core = base%3 + face/4*3;
        return host(DRAM | (remote_addr+core*16384+row*1024+32*((face%4)*M+lane)),32);
    };
    {
        auto* x = reinterpret_cast<uint16_t*>(host(DRAM | x_addr, 8*10240));
        for (unsigned r = 0; r < 8; ++r) for (unsigned c = 0; c < 5120; ++c) x[r*5120+c] = xval(r, c);
    }
    ram.resize(3);
    ram[0].resize(64);
    std::vector<uint32_t> ram_off(count*3);
    for (unsigned j = 0; j < count; ++j) {
        const auto& s = spec[j];
        const bool tb = EXPERT_WARM == 2 && fmt_of(s)==1 && (s.kind == 0 || s.kind == 3);
        const unsigned f = fmt_of(s), pitch = tb ? 1920 : pitch_of(f), bytes = (STRIPES*STRIDE+(f==1?8:0))*pitch;
        for (unsigned op = 0; op < OPS; ++op) {
            std::vector<uint8_t> m(bytes, 0xee);
            for (unsigned p = 0; p < STRIPES*STRIDE; ++p) {
                const unsigned id = (s.kind == 0 || s.kind == 3) ? bank_index(p) : p;
                auto* w = reinterpret_cast<uint32_t*>(&m[id*pitch]);
                if (tb) {
                    tb_encode(page_tag(j,op,p),&m[id*pitch]);
                } else if (f==1) {
                    for (unsigned i=0;i<pitch;i++) m[id*pitch+i]=encoded(page_tag(j,op,p),i);
                } else {
                    w[0] = page_tag(j, op, p); w[pitch/8] = ~page_tag(j, op, p);
                    w[pitch/4 - 1] = page_tag(j, op, p) ^ 0x55aa55aau;
                }
            }
            if (f==1) for (unsigned i=0;i<8;i++) {
                auto* lut = reinterpret_cast<uint32_t*>(&m[(1440+i)*pitch]);
                for (unsigned k=0;k<256;k++) lut[k]=table_word(j,op,k);
            }
            if (s.kind >= 5) {
                assert(EXPERT_ASIDE && fills_tb && f == 1);
                Brought b{j, op, dram_alloc(1448*1920), std::vector<uint8_t>(1448*1920, 0x77)};
                for (unsigned p = 0; p < 1440; ++p) std::memcpy(&b.pages[bank_index(p)*1920], &m[p*1792], 1792);
                for (unsigned i = 0; i < 8; ++i) std::memcpy(&b.pages[(1440+i)*1920], &m[(1440+i)*1792], 1024);
                slot_addr[3*j+op] = table[j][GATEP ? op : 2] = table[j][GATEP ? 72+op : 79] = b.home;
                table[j][71] = 256;
                table[j][78] = flag_addr;
                if (!op) table[j][GATEP ? 28 : 29] = FIRST + brought.size();
                brought.push_back(std::move(b));
            } else if (s.kind == 0 || s.kind == 3) {
                const uint32_t a = dram_alloc(bytes);
                std::memcpy(host(DRAM | a, bytes), m.data(), bytes);
                table[j][GATEP ? op : 2] = s.kind == 3 ? 0 : a;
            } else {
                auto& seg = ram[s.kind == 4 ? 2 : 1];
                const uint32_t off = uint32_t(seg.size());
                seg.insert(seg.end(), m.begin(), m.end());
                table[j][GATEP ? op : 2] = off;
                table[j][71] = s.kind == 4 ? 2 : 1;
                if (s.kind == 2) {
                    const uint32_t slot = dram_alloc(f != 1 ? bytes : fills_tb ? 1448*1920 : 1440*2560);
                    slot_addr[3*j+op] = slot;
                    if (GATEP) table[j][72+op] = slot; else table[j][79] = slot;
                    table[j][78] = flag_addr;
                }
            }
        }
    }
    pages_addr = dram_alloc(2*64);
    for (unsigned s = 1; s <= 2; ++s) {
        auto* row = reinterpret_cast<uint32_t*>(host(DRAM | (pages_addr + (s-1)*64ull), 64));
        const uint64_t base = RAM | (uint64_t(s) << 32);
        row[0] = uint32_t(base); row[1] = uint32_t(base >> 32); row[2] = 7;
        row[3] = s == 2 ? 64u : uint32_t(ram[1].size());
        ram[s].resize(ram[s].size() + 64);
    }
    for (unsigned j = 0; j < count; ++j) {
        table[j][74] = x_addr + (TEST_XBAD ? 64u : 0u); table[j][75] = mid_addr; table[j][76] = y_addr;
        std::memcpy(jobw(j), table[j], 320);
    }
    if (!GATEP) {
        auto* mid = host(DRAM | mid_addr, 6*8*4608);
        assert(std::fread(mid, 6*8*4608, 1, stdin));
#if EXPERT_L1_MID
        for (unsigned j=0;j<count;++j) {
            const auto* t=table[j];
            for (unsigned r=0;r<t[4];++r) for (unsigned f=0;f<144;++f) {
                const unsigned lane=t[3]+r-t[14];
                memcpy(middle(t[14],f,lane),mid+t[14]*4608+(f*t[15]+lane)*32,32);
            }
        }
#endif
    }
    hot_ = 0;
#if RAPIDTT_ROWS > 1
#ifndef EP_EARLY
    if constexpr (true) {
        for (unsigned want_f : {4u, 2u, 1u}) {
            for (unsigned j = 0; j < count; ++j) {
                if (EXPERT_COLD && table[j][71]) continue;
                const unsigned raw = table[j][GATEP ? 69 : 70];
                const unsigned f = raw == 1 ? 1u : raw == 2 ? 2u : 4u;
                const unsigned eff = !EXPERT_WARM && f == 1 ? 4u : f;
                if (eff == want_f) order_[hot_++] = j;
            }
        }
    } else
#endif
    if constexpr (GATEP) {
        for (unsigned want_f : {4u, 2u, 1u}) {
            for (unsigned j = 0; j < count; ++j) {
                if (EXPERT_COLD && table[j][71]) continue;
                const unsigned raw = table[j][69];
                const unsigned f = raw == 1 ? 1u : raw == 2 ? 2u : 4u;
                const unsigned eff = !EXPERT_WARM && f == 1 ? 4u : f;
                if (eff == want_f) order_[hot_++] = j;
            }
        }
    } else
#endif
    {
        for (unsigned j = 0; j < count; ++j) if (!(EXPERT_COLD && table[j][71])) order_[hot_++] = j;
    }
    for (unsigned j = 0, c = hot_; j < count; ++j) if (EXPERT_COLD && table[j][71]) order_[c++] = j;
    if (!EXPERT_COLD) for (unsigned j = 0; j < count; ++j) assert(!table[j][71]);
    cb_layout();
    unsigned stripes_done = 0;
    for (worker = 0; worker < WORKERS; ++worker) {
        for (auto& c : cbs) { c.in = 0; c.out = 0; }
        std::memset(l1, 0xa5, sizeof l1);
        std::memset(mailbox, 0, sizeof mailbox);
        arrived = 0; arrived1 = 0; x_armed = 0; w3_mcast0_bytes = 0; w3_mcast1_bytes = 0;
#ifdef EP_EARLY
        for (auto& n : early_signals) n = 0;
#endif
#ifdef EXPERT_XONE
        xone_sent = 0;
#endif
        items.clear(); item_at = 0; k_seen = op_seen = b_seen = 0; rotated = rot_staged = glu = false;
#if RAPIDTT_ROWS > 1
        {
            uint32_t dtmp[SLOTS * 80] = {};
            for (unsigned j = 0; j < count; ++j)
                std::memcpy(dtmp + j * 80, table[j], 320);
            for (unsigned e = 0; e < count; ++e) {
                const unsigned j = order_[e];
                const bool cold_j = e >= hot_;
                const unsigned raw = table[j][GATEP ? 69 : 70];
                const unsigned f = raw == 1 ? 1u : raw == 2 ? 2u : 4u;
                const unsigned eff = !EXPERT_WARM && !cold_j && f == 1 ? 4u : f;
                dtmp[e * 80 + 16] = j | (eff << 8) | ((table[j][70] != 4) << 12) | (table[j][14] << 16);
            }
#ifdef EP_EARLY
            if (count) {
                const auto* last = dtmp + (dtmp[(count - 1u) * 80 + 16] & 255u) * 80;
                const uint32_t cut = (last[3] + last[4] + 1u) / 2u;
                uint32_t split = count;
                for (uint32_t e = 0; e < count; ++e) {
                    const auto* info = dtmp + (dtmp[e * 80 + 16] & 255u) * 80;
                    if (info[3] >= cut) { split = e; break; }
                }
                tep::fill_plan_seg<GATEP>(dtmp, 0u, split, split, worker, false);
                tep::fill_plan_seg<GATEP>(dtmp, split, count, count, worker, false);
            }
#else
            if (count) {
#if EXPERT_ASIDE
                tep::fill_plan_seg<GATEP>(dtmp, 0u, hot_, hot_, worker, true);
                tep::plan_turns(dtmp, hot_, count, worker);
#else
                tep::fill_plan_seg<GATEP>(dtmp, 0u, count, hot_, worker, true);
#endif
            }
#endif
            for (unsigned e = 0; e < count; ++e) {
                const uint32_t rng = dtmp[e * 80 + 25];
                const unsigned s_lo = rng & 0xffffu, s_hi = rng >> 16;
                if (e < hot_ && s_lo < s_hi) {
                    const unsigned cnt = s_hi - s_lo;
                    unsigned s = s_lo + tep::stripe_off(worker, cnt);
                    for (unsigned si = 0; si < cnt; ++si) {
                        items.push_back({e, order_[e], s, false});
                        if (++s == s_hi) s = s_lo;
                    }
                    continue;
                }
                for (unsigned s = s_lo; s < s_hi; ++s)
                    items.push_back({e, order_[e], s, e >= hot_});
            }
        }
#else
        StripeSchedule<WORKERS, STRIPES> cur{worker};
        for (unsigned e = 0; e < count; ++e) {
            const unsigned s0 = cur.next();
            for (unsigned s = s0; s < STRIPES; s += WORKERS) items.push_back({e, order_[e], s, e >= hot_});
        }
#endif
        begin_bringing();
        std::thread r([&]{ noc_index = 0; rng.seed(seed*977+worker); reader(); assert(reads.empty() && writes.empty()); }),
                    w([&]{ noc_index = 1; rng.seed(seed*131+worker); writer(); assert(reads.empty() && writes.empty()); }),
                    c([&]{ noc_index = 2; rng.seed(seed*7+worker); compute(); });
        r.join(); w.join(); c.join();
        assert(item_at == items.size());
#ifdef EP_EARLY
        for (auto n : early_signals) assert(n == 1);
#endif
        stripes_done += items.size();
        for (unsigned i : {15u,17u,18u,19u,20u,21u,23u,1u, 4u, 6u, 14u, 12u, 13u, 16u, 5u, 7u, 11u, 2u, 3u, 8u, 9u, 25u, 27u})
            if (capacity[i] && (count || i!=2)) assert(cbs[i].in.load() == cbs[i].out.load() || (i == 10));
        for (unsigned mi = 0; mi < 128; ++mi) assert(mailbox[mi] == 0);
    }
    assert(stripes_done == count*STRIPES);
#if EXPERT_REPLY && !defined(EP_EARLY)
    assert(!memcmp(host(DRAM|reply_addr,batch*64),host(DRAM|maps_addr,batch*64),batch*64));
    for (unsigned r=0;r<batch;++r)
        assert(!memcmp(host(DRAM|(reply_addr+2048+(r*7+6)*20480),20480),
                       host(DRAM|(common_addr+r*20480),20480),20480));
#endif
    unsigned checked = 0, poisoned = 0;
    for (unsigned j = 0; j < count; ++j) {
        const auto* t = table[j];
        const bool bad = is_bad(spec[j]);
        for (unsigned r = 0; r < t[4]; ++r) {
            const unsigned c = t[3] + r, lane = c - t[14], span = t[15];
            for (unsigned s = 0; s < STRIPES; ++s) for (unsigned h = 0; h < 2; ++h) {
                const uint32_t* got;
                unsigned words;
                if (GATEP) {
                    const unsigned off = (2*s+h)*span + lane;
                    got = reinterpret_cast<const uint32_t*>(host(DRAM | (mid_addr + t[14]*4608ull + off*32ull), 32));
#if EXPERT_L1_MID
                    memcpy((void*)got,middle(t[14],s*2+h,lane),32);
#endif
                    words = 8;
                } else {
                    got = reinterpret_cast<const uint32_t*>(host(DRAM | (y_addr + c*20480ull + s*128ull + h*64ull), 64));
#if EXPERT_REPLY
                    const unsigned rslot = t[37+r]*7 + t[17+r];
                    got = (const uint32_t*)host(DRAM|(reply_addr+2048+rslot*20480+s*128+h*64),64);
#endif
                    words = 16;
                }
                const uint32_t want = bad ? 0x7fc17fc1u : out_word(j, s, GATEP ? t[37+r] : lane, h, GATEP && spec[j].dn != 4);
                for (unsigned w = 0; w < words; ++w) if (got[w] != want) {
                    std::fprintf(stderr, "output job %u row %u stripe %u half %u: %08x != %08x\n", j, r, s, h, got[w], want);
                    return 2;
                }
                ++checked; poisoned += bad;
            }
        }
        if (spec[j].kind == 2 || spec[j].kind == 5) {
            const unsigned f = fmt_of(spec[j]), pitch = f == 1 && fills_tb ? 1920 : pitch_of(f==1 ? 2 : f);
            if (f == 1 && fills_tb) for (unsigned op = 0; op < OPS; ++op) for (unsigned row = 1440; row < 1448; ++row) {
                const auto* w = reinterpret_cast<const uint32_t*>(host(DRAM | (slot_addr[3*j+op] + uint64_t(row)*pitch), pitch));
                for (unsigned k = 0; k < 256; ++k) assert(w[k] == table_word(j, op, k));
            }
            for (unsigned op = 0; op < OPS; ++op) for (unsigned s = 0; s < STRIPES; ++s) for (unsigned b = 0; b < BLOCKS; ++b) {
                const unsigned p = s*STRIDE + b;
                const auto* w = reinterpret_cast<const uint32_t*>(host(DRAM | (slot_addr[3*j+op] + uint64_t(bank_index(p))*pitch), pitch));
                if (f == 1) {
                    (fills_tb ? check_filled : check_ti)((const uint8_t*)w,j,op,p);
                } else if (w[0] != page_tag(j, op, p) || w[pitch/8] != ~page_tag(j, op, p) ||
                           w[pitch/4 - 1] != (page_tag(j, op, p) ^ 0x55aa55aau)) {
                    std::fprintf(stderr, "slot job %u op %u page %u\n", j, op, p); return 3;
                }
            }
        }
    }
    const uint32_t flag = *reinterpret_cast<uint32_t*>(host(DRAM | flag_addr, 4));
    unsigned counts[4] = {checked, poisoned, flag, hot_};
    assert(std::fwrite(counts, sizeof counts, 1, stdout));
    if (GATEP) assert(std::fwrite(host(DRAM | mid_addr, 6*8*4608), 6*8*4608, 1, stdout));
    return 0;
}
