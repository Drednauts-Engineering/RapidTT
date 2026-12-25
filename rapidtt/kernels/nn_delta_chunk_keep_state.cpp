#include "nn_delta_chunk_io.hpp"

// What a keeper needs, on NoC 1: its columns of the state of the slot, with the rows that the last step has left, and then the packets of the blocks in
// their order. The next keeper of the head fetches them here.
using namespace delta;

namespace {
inline void tell(uint32_t what, uint32_t x = 0, uint32_t y = 0, uint32_t z = 0, uint32_t block = 0) {
    cb_reserve_back(cb_task, 1);
    const auto words = nn::words(get_write_ptr(cb_task));
    words[0] = what, words[1] = x, words[2] = y, words[3] = z, words[4] = block;
    nn::settle(words+4);
    cb_push_back(cb_task, 1);
}
}  // namespace

void kernel_main() {
    const uint32_t head = get_arg_val<uint32_t>(0), part = get_arg_val<uint32_t>(1), first = part*wide;
    const uint32_t matrix = get_common_arg_val<uint32_t>(4), weights = get_common_arg_val<uint32_t>(5), ready = get_common_arg_val<uint32_t>(6);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(1);
    invalidate_l1_cache();
    const uint32_t n = table[0], page = table[2]*heads+head, start = table[3];
    const auto at = [&](uint32_t offset) { return nn::page(matrix, page_bytes, page, offset); };
    const uint32_t scratch = get_write_ptr(cb_some);
    const auto left = nn::words(scratch);
    if constexpr (split == 1 && !NN_NORM_FIRST) {
        cb_reserve_back(cb_norm, 1);
        noc_async_read(nn::page(weights, constants, head, scale_at), get_write_ptr(cb_norm), 2048);
    }
    cb_reserve_back(cb_s, key*wide);
    if (start) {
        noc_async_read(at(0), scratch, head_bytes);
        for (uint32_t k = 0; k < key; ++k) noc_async_read(at(state_at+4096*(k*value+first)), get_write_ptr(cb_s)+4096*wide*k, 4096*wide);
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    cb_push_back(cb_s, key*wide);
    if constexpr (split == 1 && !NN_NORM_FIRST) cb_push_back(cb_norm, 1);
    if (!start || !left[0]) tell(task_clear);
    const uint32_t old = start ? (start-left[0])*updates : 0;
    for (uint32_t i = 0, before = 0; i < old; i += 32) {
        const uint32_t some = old-i < 32 ? old-i : 32;
        uint32_t c[32], b[32] = {};
        cb_reserve_back(cb_left, key+wide);
        for (uint32_t face = 0; face < 4*(key+wide); ++face) {   // the rows that nobody has kept can be anything, also not a number: they become 0
            const uint32_t top = face%4/2*16, there = some <= top ? 0 : some-top < 16 ? some-top : 16, to = get_write_ptr(cb_left)+1024*face;
            if (there) noc_async_read(at(kept_at(i)+1024*(face < 4*key ? face : face+4*first)), to, 64*there);
            for (uint32_t b = 64*there, n; b < 1024; b += n) {
                n = 1024-b < MEM_ZEROS_SIZE ? 1024-b : MEM_ZEROS_SIZE;
                noc_async_read(get_noc_addr(MEM_ZEROS_BASE), to+b, n);
            }
        }
        for (uint32_t j = 0; j < some; ++j) c[j] = left[16+i+j]-before;
        before = left[16+i+some-1];
        noc_async_read_barrier();
        cb_push_back(cb_left, key+wide);
        decays(c, b, some);
        tell(task_fold, floating(c[some-1]));
    }

    Packets packets(head, part, ready);
    const uint32_t all = blocks_of(n), open = last_row(n)*blocks;       // from this one on they can be taken back
    uint32_t a = 0, asked = 0;
    // To read a packet takes longer than the compute kernel does. So some are on their way at a time, each a transaction with its place in the buffer.
    constexpr uint32_t some = 2;
    static_assert(some <= delta::packets);
    const auto ask = [&] {
        const uint32_t i = asked, before = i-packets.done;
        if (i == all || before == some || !*packets.flag(i) || !cb_pages_reservable_at_back(cb_packet, (before+1)*packet)) return;
        if (part+1 < split && *nn::words(get_semaphore(sem_taken(i%delta::packets))) < i/delta::packets) return;     // the next one still needs its place
        noc_async_read_set_trid(1+i%some);
        const uint32_t to = packets.there+i%delta::packets*packet*4096;
        const auto fetch = [&](uint32_t tile, uint32_t tiles) { noc_async_read(packets.at(i, tile), to+4096*tile, 4096*tiles); };
        static_assert(at_m == 0 && at_z == 3*key && at_y == at_z+value && at_gate == at_y+value);
        if constexpr (joined) fetch(at_m, key), fetch(at_w, key+value);
        else if (!first) fetch(0, split == 1 ? packet : at_gate);
        else fetch(0, at_z), fetch(at_z+first, value-first), fetch(at_y+first, value-first);           // the columns of the keepers before this one are missing
        ++asked;
    };
    for (uint32_t i = 0; i < all; ++i) {
        if (i == open) tell(task_state, floating(a)), a = 0;
        stamp(1);
        do {
            invalidate_l1_cache();
            ask();
        } while (asked == i || !noc_cmd_buf_ready(noc_index, read_cmd_buf) || !ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1+i%some));
        cb_reserve_back(cb_packet, packet);
        const uint32_t own = packets.take(), after = a+own;
        if (part+1 < split) nn::raise(reader(head, part+1), ready+4*(i%flags), own+1);
        const uint32_t what = i+1 == all ? the_end : i >= open ? beside : own > enough ? forgotten : after > most_decay ? taken_up : stays;
        cb_push_back(cb_packet, packet);
        tell(task_block, floating(a), floating(after), what, i%blocks);
        a = what == stays ? after : 0;
        stamp(4);
    }
    noc_async_read_set_trid(0);
    tell(task_end);
    noc_async_atomic_barrier();
}
