// Brings weights into the L1 of the cores that will multiply by them, while the program beside it in this launch waits for other cards or sends, for which the GDDR has nothing to do
// (rapidtt/v41/weight_prefetch.py). It ends when it has all of them, or STASH_MOST pages, or with STASH_TOLD as soon as the core that waits says that the wait is over (v41_direct_wait.cpp). What is still
// missing then the products read themselves. Both processors run it.
#include "api/dataflow/dataflow_api.h"
#include "internal/tt-1xx/cache.h"
#include "v41_weight_prefetch.hpp"
#ifdef STASH_SHARED
#include "v41_expert_shared.hpp"
#endif

namespace {
using word = volatile tt_l1_ptr uint32_t;
constexpr uint32_t side = get_compile_time_arg_val(0), depth = 2, matrices = STASH_MATRICES;
#ifdef STASH_SHARED
// The two programs of the shared expert, one behind the other: the pages in the order in which v41_expert_shared_io.cpp has them. Arguments for all: the matrices, and the places of the lines. A core
// has an argument of its own: which worker it is there.
enum : uint32_t { ALONE, ADDRESS, AT = ADDRESS+3 };
template<class Table>
inline uint32_t sum(uint32_t w) {
    uint32_t n = 0;
    for (uint32_t t = 0; t < Table::tasks(w); ++t) n += Table::task(w, t).pages;
    return n;
}
template<class Table>
inline uint32_t find(uint32_t w, uint32_t n, uint32_t& matrix) {
    for (uint32_t t = 0;; ++t) {
        const auto task = Table::task(w, t);
        if (n < task.pages) return matrix = task.op, task.stripe*Table::pitch+task.start+n;
        n -= task.pages;
    }
}
inline uint32_t worker() { return get_arg_val<uint32_t>(0); }
inline uint32_t at(uint32_t i) { return get_common_arg_val<uint32_t>(AT+i); }
constexpr uint32_t bytes(uint32_t) { return 4608; }
using Up = shared_pool::Table<true, 38>;
using Down = shared_pool::Table<false, 38>;
inline uint32_t pages(uint32_t i) { return i ? sum<Down>(worker()) : sum<Up>(worker()); }
inline uint32_t page(uint32_t i, uint32_t n, uint32_t& address) {
    uint32_t matrix;
    const uint32_t p = i ? find<Down>(worker(), n, matrix) : find<Up>(worker(), n, matrix);
    address = get_common_arg_val<uint32_t>(ADDRESS+matrix);
    return p;
}
#else
// Of every matrix: its address, the pages of a stripe, how many others lie between two stripes, whether stripe s has page s, modulo their number, as its first one (fpu_products._pages), the
// bytes of a page, the place of its line, and how many pages have room behind that.
// ALONE, ahead of them: clocks that the cores which need nothing of the first matrix leave the GDDR to the others. A core has an argument of its own for every matrix: its first stripe,
// and in the upper half their number.
enum : uint32_t { ALONE, MATRICES };
enum : uint32_t { ADDRESS, BLOCKS, SKIP, TURNED, BYTES, AT, MOST, WORDS };
inline uint32_t of(uint32_t i, uint32_t what) { return get_common_arg_val<uint32_t>(MATRICES+i*WORDS+what); }
inline uint32_t at(uint32_t i) { return of(i, AT); }
inline uint32_t bytes(uint32_t i) { return of(i, BYTES); }
inline uint32_t pages(uint32_t i) {
    const uint32_t all = (get_arg_val<uint32_t>(i) >> 16)*of(i, BLOCKS), most = of(i, MOST);
    return all < most ? all : most;
}
inline uint32_t page(uint32_t i, uint32_t n, uint32_t& address) {
    const uint32_t blocks = of(i, BLOCKS), stripe = (get_arg_val<uint32_t>(i) & 0xffff)+n/blocks, k = of(i, TURNED) ? n+stripe : n;
    address = of(i, ADDRESS);
    return stripe*(blocks+of(i, SKIP))+k%blocks;
}
#endif
inline word* words(uint32_t address) { return reinterpret_cast<word*>(address); }
inline uint32_t clock() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
}  // namespace

void kernel_main() {
    const uint32_t base = get_write_ptr(STASH_CB), start = clock(), alone = pages(0) ? 0 : get_common_arg_val<uint32_t>(ALONE);
    uint32_t there[matrices], last[matrices];                       // pages
    invalidate_l1_cache();
    for (uint32_t i = 0; i < matrices; ++i) last[i] = pages(i), there[i] = STASH_GOES_ON && last[i] ? words(base+at(i))[side] : 0;
    uint32_t whose[depth], asked = 0, landed = 0;
    // the matrix and the page of this core that come next
    uint32_t i = 0, next = there[0];
    const auto settle = [&] { while (i < matrices && next == last[i]) next = ++i < matrices ? there[i] : 0; };
    settle();
    for (;;) {
        if (landed != asked && noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+landed%depth)) {
            ++there[whose[landed%depth]];
            ++landed;
        }
        bool over = i == matrices || asked == STASH_MOST;
#ifdef STASH_TOLD
        invalidate_l1_cache();
        over |= *words(get_semaphore(0)) != 0;
#endif
        if (over) {
            if (landed == asked) break;
        } else if (asked-landed < depth && clock()-start >= alone) {
            uint32_t address;
            const uint32_t size = bytes(i), half = size/2, p = page(i, next, address);
            noc_async_read_set_trid(1+asked%depth);
            noc_async_read_one_packet(get_noc_addr_from_bank_id<true>(p%NUM_DRAM_BANKS, address+p/NUM_DRAM_BANKS*size+half*side),
                                      base+at(i)+stash::LINE+next*size+half*side, half);
            whose[asked%depth] = i;
            ++asked;
            ++next;
            settle();
        }
    }
    noc_async_read_set_trid(0);
    for (uint32_t i = 0; i < matrices; ++i)
        if (last[i]) words(base+at(i))[side] = there[i];
}
