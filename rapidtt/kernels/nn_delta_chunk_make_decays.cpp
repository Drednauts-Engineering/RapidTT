#include "nn_delta_chunk_io.hpp"

// The rest for a maker, on NoC 1: the constants of a head, and its decays, which this kernel adds up. And it shows the packets to the cores of the head
// that fetch them, and say when they are done. Then its place is free.
using namespace delta;

void kernel_main() {
    const uint32_t me = get_arg_val<uint32_t>(0), weights = get_common_arg_val<uint32_t>(5);
    const uint32_t ready = get_common_arg_val<uint32_t>(6);
    const auto table = nn::words(get_common_arg_val<uint32_t>(2));
    stamps(1);
    invalidate_l1_cache();
    const uint32_t n = table[0], all = pieces(n);
    cb_reserve_back(cb_count, 1);
    nn::words(get_write_ptr(cb_count))[0] = n;
    nn::settle(nn::words(get_write_ptr(cb_count)));
    cb_push_back(cb_count, 1);
    cb_reserve_back(cb_one, 1);
    const auto one = nn::words(get_write_ptr(cb_one));
    for (uint32_t i = 0; i < 1024; ++i) one[i] = 0;
    for (uint32_t i = 0; i < 256; i += 17) one[i] = one[768+i] = nn::bits(1.f);
    nn::settle(one+255);
    cb_push_back(cb_one, 1);

    // a and b of small row j, and what the compute kernel makes of them. Only the first small row of a token decays.
    const auto rate = [](uint32_t tile, uint32_t j) { return nn::words(tile)+j/8*16+j%8*2; };
    constexpr uint32_t width = heads/together;
    const auto small = [n](uint32_t i, uint32_t b) {            // so many of them has block b of piece i
        const uint32_t before = i/width*32+b*tokens;
        return (n-before < tokens ? n-before : tokens)*updates;
    };
    const auto fetch = [&](uint32_t i) {
        constexpr uint32_t a_tiles = (NN_HEADS_OF_ALL+31)/32, b_tiles = (NN_HEADS_OF_ALL*updates+31)/32;
        const uint32_t number_at = get_write_ptr(cb_ab), ab = number_at+64*together, row = i/width;
        const auto constant = [&](uint32_t f, uint32_t offset) { return nn::page(weights, constants, i%width*together+f, offset); };
        const uint32_t some = blocks_of(row, n);
        cb_reserve_back(cb_filter, mixes), cb_reserve_back(cb_rate, together*some);
        for (uint32_t g = 0; g < mixes; ++g) {                  // of the other heads the last matrix, v
            const uint32_t f = g < groups ? 0 : g-groups+1;
            noc_async_read(constant(f, taps_at+1024*(f ? groups-1 : g)), get_write_ptr(cb_filter)+2048*g, 1024);
        }
#if NN_NORM_FIRST
        cb_reserve_back(cb_norm, together);
        for (uint32_t f = 0; f < together; ++f) noc_async_read(constant(f, scale_at), get_write_ptr(cb_norm)+4096*f, 2048);
#endif
        const uint32_t rates = get_write_ptr(cb_rate);
        for (uint32_t f = 0; f < together; ++f) {
            for (uint32_t b = 0; b < some; ++b) noc_async_read(constant(f, factors_at), rates+4096*(f*some+b)+256, 256);
            noc_async_read(constant(f, 0), number_at+64*f, 64);
        }
        for (uint32_t t = 0; t < a_tiles+b_tiles; ++t)
            noc_async_read(projection(row, t < a_tiles ? NN_AT_A+t : NN_AT_B+t-a_tiles), ab+2048*t, 2048);
        noc_async_read_barrier();
        invalidate_l1_cache();
        cb_push_back(cb_filter, mixes);
#if NN_NORM_FIRST
        cb_push_back(cb_norm, together);
#endif
        const auto number_of = [&](uint32_t tile, uint32_t r, uint32_t column) {        // in FP32
            return static_cast<uint32_t>(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ab+2048*tile+within(r, column/16%2, 32))[column%16]) << 16;
        };
        for (uint32_t f = 0; f < together; ++f) {
            const uint32_t number = *nn::words(number_at+64*f);
            for (uint32_t b = 0; b < some; ++b)
                for (uint32_t j = 0; j < small(i, b); ++j) {
                    const auto x = rate(rates+4096*(f*some+b), j);
                    const uint32_t column = number*updates+j%updates, r = b*tokens+j/updates;
                    x[0] = j%updates ? nn::bits(-1e4f) : number_of(number/32, r, number);
                    x[1] = number_of(a_tiles+column/32, r, column);
                    nn::settle(x+1);
                }
        }
        cb_push_back(cb_rate, together*some);
    };

    // The places of packets that all who fetch them have
    const uint32_t first = get_read_ptr(cb_packet);
    uint32_t shown = 0, freed = 0;
    const auto free = [&] {
        invalidate_l1_cache();
        while (freed < shown && *nn::words(get_semaphore(sem_taken(freed%packets))) == takers*(freed/packets+1)) cb_pop_front(cb_packet, packet), ++freed;
    };
    if (me < all) fetch(me);
    for (uint32_t i = me; i < all; i += makers) {
        const uint32_t row = i/width, some = blocks_of(row, n), all_blocks = together*some;
        uint32_t c[together*blocks][32], b[together*blocks][32];
        cb_wait_front(cb_factor, all_blocks);
        stamp(1);
        invalidate_l1_cache();
        for (uint32_t k = 0; k < all_blocks; ++k)
            for (uint32_t j = 0; j < small(i, k%some); ++j) {
                const auto x = rate(get_read_ptr(cb_factor)+4096*k, j);
                c[k][j] = fixed(x[0])+(j ? c[k][j-1] : 0);
                b[k][j] = x[1];
            }
        cb_pop_front(cb_factor, all_blocks);
        for (uint32_t k = 0; k < all_blocks; ++k) decays(c[k], b[k], small(i, k%some));
        if (i+makers < all) fetch(i+makers);
        for (uint32_t k = 0; k < all_blocks; ++k, ++shown) {
            while (!cb_pages_available_at_front(cb_packet, (shown-freed+1)*packet)) free();
            if constexpr (joined) {
                const uint32_t here = first+4096*packet*(shown%packets);
                const auto join = [&](uint32_t to, uint32_t from, uint32_t count) {
                    for (uint32_t t = 0; t < count; ++t)
                        for (uint32_t h = 0; h < 2; ++h)
                            noc_async_read(get_noc_addr(here+4096*(from+t)+within(k*tokens, h, 64)),
                                           here+4096*(to+t)+within(updates*tokens, h, 64), tokens*64);
                };
                join(at_m, at_n, key), join(at_z, at_y, value);
                noc_async_read_barrier();
            }
            stamp(2);
            for (uint32_t r = 0; r < takers; ++r) {                 // the decay of the block, and never 0
#ifdef NN_LATE                                                      // tests/test_nn_delta.py: so many clocks before the finisher hears of it, too
                for (const uint32_t start = nn::clock(); r && nn::clock()-start < NN_LATE;) {}
#endif
                nn::raise(reader(i%width*together+k/some, r*split), ready+4*((row*blocks+k%some)%flags), c[k][small(i, k%some)-1]+1);
            }
        }
        if (row != last_row(n)) continue;
        // The decays since the first token of the tile, for the slot. When the keepers have the packets, nobody reads any more what it had before.
        while (freed < shown) free();
        cb_reserve_back(cb_sums, 1);
        for (uint32_t f = 0; f < together; ++f) {
            auto to = nn::words(get_write_ptr(cb_sums))+32*updates*f;
            for (uint32_t b = 0, before = 0; b < some; ++b) {
                const auto its = c[f*some+b];
                for (uint32_t j = 0; j < small(i, b); ++j) *to++ = before+its[j];
                before += its[small(i, b)-1];
            }
            nn::settle(to-1);
        }
        cb_push_back(cb_sums, 1);
    }
    while (freed < shown) free();
    noc_async_atomic_barrier();
}
