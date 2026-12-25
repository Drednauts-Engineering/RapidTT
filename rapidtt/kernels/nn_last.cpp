#include "nn_rows.hpp"

// The last row of a chunk as the first one of a line, whose other rows are zeros: nn/last.py. The chunk is in tiles in GDDR, all of it, or on every card
// its own NN_ROWS: then the line is zeros on the other cards. Or only the NN_TALL rows of tiles there with the last one. A core makes NN_EACH tiles of the line.
// Common arguments: the area of the cores, the table of the chunk, its rows.
using namespace rows;

namespace {
constexpr uint32_t faces = NN_EXPONENTS ? 64 : 0;                       // bytes before the first number: BFP8 has an exponent for each 16 numbers there
constexpr uint32_t bytes = NN_EXPONENTS ? 16 : NN_PAGE/64;              // of 16 numbers

// 16 numbers in BF16.
void give(uint32_t to, uint32_t from, uint32_t exponent) {
    const auto out = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(to);
#if NN_EXPONENTS
    // A sign, and 7 bits that count units of 2^(exponent-127-6)
    const auto in = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(from);
    for (uint32_t i = 0; i < 16; ++i) {
        uint32_t x = in[i], size = x & 0x7f, e = exponent;
        while (size && size < 0x40) size <<= 1, --e;
        out[i] = size && static_cast<int32_t>(e) > 0 ? (x & 0x80) << 8 | e << 7 | (size & 0x3f) << 1 : 0;
    }
#else
    if (bytes == half) return copy(to, from, half);
    const auto in = nn::words(from);                                    // FP32, to the nearest, of two to the even one
    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t x = in[i];
        out[i] = (x+0x7fff+(x >> 16 & 1)) >> 16;
    }
#endif
}
}

void kernel_main() {
    const uint32_t room = get_write_ptr(0), out = get_write_ptr(16), from = get_common_arg_val<uint32_t>(2);
    invalidate_l1_cache();
    const uint32_t row = *nn::words(get_common_arg_val<uint32_t>(1))-1, card = *nn::words(get_common_arg_val<uint32_t>(0));
    for (uint32_t i = 0; i < NN_EACH*NN_HEIGHT*whole/4; ++i) nn::words(out)[i] = 0;
    if (!NN_DIVIDED || row/NN_ROWS == card) {
        const uint32_t first = row%NN_ROWS/32%NN_TALL*NN_COLUMNS, line = row%32, at = faces+(line/16*32+line%16)*bytes;
        const auto page = [&](uint32_t e) { return first+nn::me()*NN_EACH+e; };
        // GDDR gives 64 bytes at a time.
        for (uint32_t e = 0; e < NN_EACH; ++e) {
            if (page(e) >= first+NN_COLUMNS) continue;
            for (uint32_t right = 0; right < 2; ++right)
                noc_async_read(nn::page(from, NN_PAGE, page(e), (at+right*16*bytes) & ~63u), room+192*e+64*right, 64);
            if (faces) noc_async_read(nn::page(from, NN_PAGE, page(e)), room+192*e+128, 64);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t e = 0; e < NN_EACH; ++e) {
            if (page(e) >= first+NN_COLUMNS) continue;
            for (uint32_t right = 0; right < 2; ++right) {
                const uint32_t exponent = faces ? reinterpret_cast<volatile tt_l1_ptr uint8_t*>(room+192*e+128)[line/16*32+line%16+16*right] : 0;
                give(out+e*NN_HEIGHT*whole+right*rows::face(NN_HEIGHT), room+192*e+64*right+(at+right*16*bytes)%64, exponent);
            }
        }
    }
    nn::settle(out+NN_EACH*NN_HEIGHT*whole-4);
}
