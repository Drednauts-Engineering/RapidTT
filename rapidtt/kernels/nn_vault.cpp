#include "nn_mail.hpp"

// Copies between planes in GDDR and the memory of the host: nn/vault.py. The table has 16 words for every move: the address of a part in the first page of
// a plane, the bytes of the part, the first page that has it, how many pages, the bytes of a page, and in two words where the parts of these pages stand on
// the host, one behind the other. A core takes some pages that follow each other, for one large request there, and then every NN_COUNT-th such group.
// Common arguments: the table, and its moves.
void kernel_main() {
    const uint32_t moves = get_common_arg_val<uint32_t>(1), table = get_write_ptr(0), data = table+64*NN_MOVES;
    for (uint32_t at = 0; at < 64*moves; at += NN_PAGE) noc_async_read(nn::page(get_common_arg_val<uint32_t>(0), NN_PAGE, at/NN_PAGE), table+at, NN_PAGE);
    noc_async_read_barrier();
    invalidate_l1_cache();
    uint32_t group = nn::me();                                          // the next one of this core, counted from the first page of a move
    for (uint32_t m = 0; m < moves; ++m) {
        const auto w = nn::words(table+64*m);
        const uint32_t plane = w[0], size = w[1], first = w[2], pages = w[3], wide = w[4], together = NN_ROOM/size, groups = (pages+together-1)/together;
        const uint64_t host = uint64_t(w[6]) << 32 | w[5];
        for (; group < groups; group += NN_COUNT) {
            const uint32_t i = group*together, n = pages-i < together ? pages-i : together;
            if (NN_SAVE) {
                for (uint32_t k = 0; k < n; ++k) noc_async_read(nn::page(plane, wide, first+i+k), data+k*size, size);
                noc_async_read_barrier();
                nn::mail::write(data, host+i*size, n*size);
            } else {
                nn::mail::read(host+i*size, data, n*size);
                noc_async_read_barrier();
                for (uint32_t k = 0; k < n; ++k) noc_async_write(data+k*size, nn::page(plane, wide, first+i+k), size);
            }
            noc_async_writes_flushed();                                 // the next group takes the same room
        }
        group -= groups;
    }
    noc_async_write_barrier();
}
