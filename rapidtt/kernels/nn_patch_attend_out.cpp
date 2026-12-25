// What nn_patch_attend.cpp makes goes to GDDR, on NoC 1. A core that finds an ALARM there leaves a word in the page of the layer.
#include "nn_io.hpp"

namespace {
constexpr uint32_t cb_told = 9, cb_out = 16;
constexpr uint32_t heads = NN_HEADS, head = NN_HEAD, line = head*NN_SMALL;              // bytes of a page: the tiles of a head for a row, in BFP8
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }
}  // namespace

void kernel_main() {
    const uint32_t out = common(3);
    uint32_t alarm = 0;
    for (;;) {
        cb_wait_front(cb_told, 1);
        invalidate_l1_cache();
        const nn::word* const job = nn::words(get_read_ptr(cb_told));   // a head, the first of some rows of it, how many
        const uint32_t h = job[0], row = job[1], rows = job[2];
        cb_pop_front(cb_told, 1);
        if (!rows) break;
        for (uint32_t r = row; r < row+rows; ++r) {
            cb_wait_front(cb_out, head);
            const uint32_t from = get_read_ptr(cb_out);
            invalidate_l1_cache();
            for (uint32_t i = 0; i < 16; ++i) {                         // an exponent whose first three bits are 1: 2^97 or more
                const uint32_t four = nn::words(from)[i];
                alarm |= four & four << 1 & four << 2 & 0x80808080;
            }
            noc_async_write(from, nn::page(out, line, r*heads+h), line);
            noc_async_writes_flushed();
            cb_pop_front(cb_out, head);
        }
    }
    noc_async_write_barrier();
    if (alarm) {
        const uint32_t to = 4*nn::me(), from = (get_read_ptr(cb_told)+63)/64*64+to%64;  // both ends stand alike among 64 bytes
        *nn::words(from) = 1;
        nn::settle(from);
        noc_async_write(from, nn::page(common(7), NN_ALARM, common(8), to), 4);
        noc_async_write_barrier();
    }
}
