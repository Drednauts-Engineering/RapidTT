#include "nn_io.hpp"
#include "mcast.hpp"  // one: the root
#include "nn_streams.hpp"
#if NN_PREFIX
#include "nn_sum.hpp"
#endif

// On NoC 0. The line is on the cores 0 to root-1. The cores behind the root are there for the multicast alone.
using namespace streams;

namespace {
constexpr uint32_t face = 1024;                         // bytes, in FP32
constexpr uint32_t mark = (blocks-1)*face+4*64;         // row 4 of the last face

inline void at_root() {
    const auto arrived = nn::words(get_semaphore(0));
    // All 16 rows of a face are added up. Those behind the last part have what an earlier program left there.
    for (uint32_t b = 0; b < blocks; ++b)
        for (uint32_t part = parts; part < 16*faces; ++part)
            for (uint32_t i = 0; i < 16; ++i) nn::words(get_write_ptr(cb_parts)+(32*b*pairs+part)*64)[i] = 0;
    // Those that stand behind this core send to each other, too (nn_sum.hpp): no two multicasts at a time
#ifdef NN_BESIDE
    nn::until(arrived, nn::sum::cores-1);
#else
    nn::until(arrived, root);
#endif
    nn::mark(8);
    cb_reserve_back(cb_parts, blocks*pairs);
    cb_push_back(cb_parts, blocks*pairs);
    // Send straight from the packer. The mark in each of the four streams ends the very same packet as the numbers (nn_sum.hpp).
    cb_wait_front(cb_inverses, blocks);
    const uint32_t out = get_read_ptr(cb_inverses);
    nn::mark(9);
    constexpr uint32_t last = root/NN_WIDE*NN_WIDE+(root < NN_WIDE ? root : NN_WIDE-1);
    mcast::write(out, nn::over(0, last, out), mark+64, nn::count(0, last)-1);
    noc_async_write_barrier();
}
}  // namespace

void kernel_main() {
    const uint32_t index = nn::me();
    if (index >= root) {
#if NN_PREFIX
        nn::sum::move();                                // only to count it, or for what goes beside the line
#ifdef NN_BESIDE
        if (index > root && index < nn::sum::cores) {
            nn::raise(root, get_semaphore(0));
            noc_async_atomic_barrier();
        }
#endif
#endif
        if (index == root) at_root();
        return;
    }
    nn::mark(0);
    const auto end = nn::words(get_write_ptr(cb_inverses)+mark);
    end[0] = end[4] = end[8] = end[12] = 0;
#if !NN_START
    cb_push_back(cb_state, count*each);
#endif
#if !NN_PREFIX
    cb_push_back(cb_update, each);
#endif
    // The scales of the norms: they come while the streams are mixed.
    cb_reserve_back(cb_scale, reads*each);
    for (uint32_t r = 0; r < reads; ++r)
        for (uint32_t e = 0; e < each; ++e)
            noc_async_read(nn::page(get_common_arg_val<uint32_t>(NN_PREFIX+r), face, index*each+e), get_write_ptr(cb_scale)+(r*each+e)*face, face);
#if NN_PREFIX
    nn::sum::move();
    nn::mark(4);
#endif
    const uint64_t at_root = nn::at(root, 0);
    const uint32_t parts_at = get_write_ptr(cb_parts);
    for (uint32_t e = 0; e < each; ++e) {
        cb_wait_front(cb_sums, halves);
        nn::mark(1);
        if constexpr (big) invalidate_l1_cache();
        const uint32_t part = index*each+e;
        for (uint32_t b = 0; b < blocks; ++b) {
            uint32_t from = get_read_ptr(cb_sums);         // one page per part: it stays there until the write barrier below
            if constexpr (big) {
                const auto sums = nn::words(from+b%halves*face)+b/halves;
                from = parts_at+64*(e*blocks+b);
                for (uint32_t r = 0; r < 16; ++r) nn::words(from)[r] = sums[16*r];
                nn::settle(from+60);
            }
            noc_async_write_one_packet(from, at_root | (parts_at+(32*b*pairs+part)*64), 64);
        }
        cb_pop_front(cb_sums, halves);
    }
    noc_async_write_barrier();                          // nothing says that a flag does not overtake what was sent before it
    nn::raise(root, get_semaphore(0));
    nn::mark(2);
    noc_async_read_barrier();
    cb_push_back(cb_scale, reads*each);
    while (!(end[0] && end[4] && end[8] && end[12])) invalidate_l1_cache();
    nn::mark(3);
    cb_reserve_back(cb_inverses, blocks);
    cb_push_back(cb_inverses, blocks);
    noc_async_atomic_barrier();
}
