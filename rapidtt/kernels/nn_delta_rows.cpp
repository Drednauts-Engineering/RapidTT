#include "nn_delta_io.hpp"
#include "nn_room.hpp"

// A step of a value head, on NoC 1: its part of the projections from the line to the core, and its output to the line. Of what is in GDDR it
// reads the constants of the decays and half of S. The rest belongs to nn_delta_state.cpp.
using namespace delta;

namespace {
constexpr uint32_t of_rows = 2, of_state = 3;                               // transactions
constexpr uint32_t each = NN_EACH, out_each = NN_OUT_EACH;
constexpr bool tall = rows > 8;
constexpr uint32_t line_tile = tall ? 2048 : 512;

// Where 16 columns of a row are in a tile of a line
inline uint32_t inside(uint32_t row, uint32_t half) { return tall ? within(row, half, 32) : 256*half+32*row; }

// Rows r..r+m-1 of `count` tiles of the projections, from `tile` on. to: for the first of them. In the core a row is 64 bytes for every tile.
inline void bring(uint32_t line, uint32_t tile, uint32_t count, uint32_t r, uint32_t m, uint32_t to) {
    while (count) {
        const uint32_t first = tile%each, some = each-first < count ? each-first : count;
        noc_async_read_one_packet_set_state(nn::at(tile/each, line), 32);
        for (uint32_t t = 0; t < some; ++t) {
            nn::room_for(of_rows, 2*m);
            for (uint32_t i = 0; i < m; ++i)
                for (uint32_t half = 0; half < 2; ++half)
                    noc_async_read_one_packet_with_state(line+(first+t)*line_tile+inside(r+i, half), to+i*wide*piece_bytes+64*t+32*half);
        }
        tile += some, count -= some, to += 64*some;
    }
}

// A spare lane gets the pieces and pair coefficients at the same addresses as on lane 0. It returns only X, not W.
inline void get_keys(uint32_t n) {
    const uint32_t flag = get_semaphore(key_lane-1), owner = peer(0), parts = get_write_ptr(cb_parts), pairs = get_write_ptr(cb_pairs);
    nn::until(nn::words(flag), 1);
    stamp(8);
    noc_async_read(nn::at(owner, parts), parts, (n*wide+31)/32*4096);
    nn::until(nn::words(flag), 2);
    noc_async_read(nn::at(owner, pairs), pairs, 4096);
    noc_async_read_barrier();
    stamp(9);
    cb_reserve_back(cb_parts, 4), cb_push_back(cb_parts, 4);
    cb_reserve_back(cb_pairs, 1), cb_push_back(cb_pairs, 1);
    cb_wait_front(cb_coefs, key);
    stamp(10);
    const uint32_t x = get_read_ptr(cb_coefs);
    if constexpr (updates == 1) {                       // cb_xw takes only the first two faces of each tile
        const uint64_t to = nn::at(owner, x);
        for (uint32_t t = 0; t < key; ++t) noc_async_write_one_packet(x+4096*t, to+4096*t, 2048);
    } else noc_async_write(x, nn::at(owner, x), key*4096);
    nn::tell(owner, flag);
    noc_async_atomic_barrier();
    stamp(11);
}

// Both buffers live until finish(). The unpacker, not this reader, pops them. With no second run, cb_again is free to signal X.
inline void ask_for_keys() {
    const uint32_t flag = get_semaphore(key_lane-1), helper = peer(key_lane);
    cb_wait_front(cb_parts, 4);
    nn::raise(helper, flag);
    cb_wait_front(cb_pairs, 1);
    nn::raise(helper, flag);
    nn::until(nn::words(flag), 1);
    stamp(12);
    cb_reserve_back(cb_again, 1), cb_push_back(cb_again, 1);
    noc_async_atomic_barrier();
}
}  // namespace

void kernel_main() {
    const uint32_t line = get_common_arg_val<uint32_t>(0), out = get_common_arg_val<uint32_t>(1);
    const uint32_t matrix = get_common_arg_val<uint32_t>(4), weights = get_common_arg_val<uint32_t>(5), states = get_write_ptr(cb_state_exact);
    stamps(0), stamp(1);
    invalidate_l1_cache();
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    const uint32_t head = my_head();
    Runs brought(table), now(table);
    if (!brought.next()) {
        if (my_lane() == key_lane && sharing_keys(table)) get_keys(table[0]);
        return;
    }

    // The page begins with the number of the head among those of all cards, 64 bytes, and exp(A) and the bias. These belong to the rows 4..7 of
    // the tile, whose rows 0..3 are written later.
    const uint32_t rates = get_write_ptr(cb_rates), raw = get_write_ptr(cb_raw), pieces = get_write_ptr(cb_piece);
    noc_async_read_set_trid(1);
    noc_async_read(nn::page(weights, NN_WEIGHTS, head), rates+192, 320);
    uint32_t number = 0, asked = 0;
    // a and b of the head: the 16 columns that have them, for a row of the k-th run
    const auto column = [&](uint32_t i) { return i ? number*updates+i-1 : number; };
    const auto part = [&](uint32_t k, uint32_t row, uint32_t i) { return pieces+32*((k%ahead*rows+row)*(1+updates)+i); };
    const auto fetch = [&] {                                    // the run where `brought` is
        const uint32_t k = asked++, r = brought.row, m = brought.tokens, to = raw+(k%ahead*raw_pages+(taps-1)*wide)*piece_bytes;
        noc_async_read_set_trid(of_rows);
        if (k >= ahead) {                                       // the core is done with the run whose place it takes
            cb_wait_front(cb_again, 1);
            cb_pop_front(cb_again, 1);
        }
        if (together) {
            static_assert(nn::counted(4*value+2));
            first_rows<1>(line, source(head, 0, 2*key), value, to+2*key*piece_bytes);
            first_rows<1>(line, NN_AT_Z+head*value, value, to+record*piece_bytes);
        } else if (brought.five()) {
            static_assert(nn::counted(8*(4*value+2)));
            first_rows_n(m, line, source(head, 0, 2*key), value, to+2*key*piece_bytes);
            first_rows_n(m, line, NN_AT_Z+head*value, value, to+record*piece_bytes);
        } else if (brought.four()) {
            static_assert(nn::counted(8*(updates*value+key+value)+4*(1+updates)));
            for (uint32_t u = 0; u < updates; ++u)
                first_rows<4>(line, source(head, u, 2*key), value, to+(u*record+2*key)*piece_bytes);
            first_rows<4>(line, source(head, 0, 0), key, to+(updates-1)*record*piece_bytes);
            first_rows<4>(line, NN_AT_Z+head*value, value, to+updates*record*piece_bytes);
        } else {
            for (uint32_t u = 0; u < updates; ++u) {
                bring(line, source(head, u, key), key, r, m, to+(u*record+key)*piece_bytes);
                bring(line, source(head, u, 2*key), value, r, m, to+(u*record+2*key)*piece_bytes);
            }
            bring(line, source(head, 0, 0), key, r, m, to+(updates-1)*record*piece_bytes);
            bring(line, NN_AT_Z+head*value, value, r, m, to+updates*record*piece_bytes);
        }
        if (!k) {
            noc_async_read_barrier_with_trid(1);
            invalidate_l1_cache();
            number = nn::words(rates)[48];
        }
        for (uint32_t i = 0; i < 1+updates; ++i) {
            const uint32_t c = column(i), tile = (i ? NN_AT_B : NN_AT_A)+c/32;
            if constexpr (!together) nn::room_for(of_rows, m);
            noc_async_read_one_packet_set_state(nn::at(tile/each, line), 32);
            for (uint32_t row = 0; row < m; ++row)
                noc_async_read_one_packet_with_state(line+tile%each*line_tile+inside(r+row, c/16%2), part(k, row, i));
        }
        // A long reply from GDDR on this NoC can hold up the last 32 bytes of a row for microseconds.
        const bool first = updates == 1 && m > 2;
        if (first) noc_async_read_barrier_with_trid(of_rows);
        if (brought.position()) {                               // both NoCs bring S. From one alone the cores at the far end wait for long
            const uint32_t at = 4096*(state-half_state);
            noc_async_read_set_trid(of_state+k%ahead);
            noc_async_read(nn::page(matrix, page_bytes, brought.slot()*heads+head, state_at+at), states+k%ahead*4096*state+at, 4096*half_state);
        }
        stamp(2);
        if (!first) noc_async_read_barrier_with_trid(of_rows);
        cb_reserve_back(cb_here, 1);
        cb_push_back(cb_here, 1);
        stamp(3);
    };
    fetch();
    for (uint32_t k = 0; now.next(); ++k) {
        const uint32_t m = now.tokens;
        for (uint32_t done = 0; done < m; done += tokens_of_pass) {
            const uint32_t some = m-done < tokens_of_pass ? m-done : tokens_of_pass;
            invalidate_l1_cache();
            delta::rates(some*updates, [&](uint32_t t, uint32_t i) {                    // in FP32
                return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(part(k, done+t, i))[column(i)%16]) << 16;
            });
            if (!done && brought.next()) fetch();
            if (!done) {
                noc_async_read_barrier_with_trid(of_state+k%ahead);
                stamp(7);
                cb_reserve_back(cb_half, 1);
                cb_push_back(cb_half, 1);
            }
            if (sharing_keys(table)) ask_for_keys();
            cb_wait_front(cb_out, value);
            stamp(4);
            const uint32_t from = get_read_ptr(cb_out);
            for (uint32_t v = 0; v < value; ++v) {
                const uint32_t tile = head*value+v;
                const uint64_t to = nn::at(tile/out_each, out+tile%out_each*line_tile);
                for (uint32_t t = 0; t < some; ++t)
                    for (uint32_t half = 0; half < 2; ++half)
                        noc_async_write_one_packet(from+2048*v+within((t+1)*span-1, half, 32), to+inside(now.row+done+t, half), 32);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, value);
            stamp(5);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    stamp(6);
}
