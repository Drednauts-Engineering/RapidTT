#pragma once
// What the kernels that carry the patches share (nn_patch.hpp says how a program works).
#include "nn_io.hpp"
#include "nn_patch_args.hpp"

using namespace patch;
constexpr uint32_t tile = 2048, together = NN_ROWS, cb_rows = 7;

// Tells the compute kernel how many tiles of patches it has in the next pass, or that it has nothing to do at all.
constexpr uint32_t none = 0xffffffff;
inline void tell(uint32_t rows) {
    cb_reserve_back(cb_rows, 1);
    nn::words(get_write_ptr(cb_rows))[0] = rows;
    nn::settle(get_write_ptr(cb_rows));
    cb_push_back(cb_rows, 1);
}

// The part of this core of all tiles of patches: the first ones of every core stand behind those of the core before.
struct Share {
    uint32_t group, passes, first, count;
    Share() : group(group_of(nn::me())), passes(common(PASSES)) {
        const uint32_t i = worker(nn::me()), cores = common(ACTIVE), all = common(ROWS);
        first = common(BEFORE)+i*all/cores;
        count = i < cores ? (i+1)*all/cores-i*all/cores : 0;
        if (!count) tell(none);
    }
    uint32_t rows(uint32_t pass) const {
        const uint32_t before = pass*together;
        return count <= before ? 0 : count-before < together ? count-before : together;
    }
};

// 1 in the first two columns of a tile in BF16, the inputs that belong to the bias of a matrix
inline void one(uint32_t at) {
    nn::word* w = nn::words(at);
    for (uint32_t i = 0; i < tile/4; ++i) w[i] = 0;
    for (uint32_t face = 0; face < 4; face += 2)
        for (uint32_t row = 0; row < 16; ++row) w[face*128+row*8] = 0x3f803f80;
}

// A tile in BF16 with ones on its diagonal
inline void diagonal(uint32_t at) {
    nn::word* w = nn::words(at);
    for (uint32_t i = 0; i < tile/4; ++i) w[i] = 0;
    for (uint32_t i = 0; i < 32; ++i) reinterpret_cast<volatile tt_l1_ptr uint16_t*>(at)[i/16*3*256+i%16*17] = 0x3f80;
}

// A tile in BFP8 with ones: none, on the diagonal, everywhere, or in the first two columns. First come the exponents of the rows of the faces.
enum Ones : uint8_t { NONE, DIAGONAL, ALL, TWO };
inline void small_ones(uint32_t at, Ones where) {
    nn::word* w = nn::words(at);
    for (uint32_t i = 0; i < 16; ++i) w[i] = 0x7f7f7f7f;
    for (uint32_t i = 0; i < 256; ++i) w[16+i] = where == ALL ? 0x40404040 : where == TWO && i%4 == 0 && i/64%2 == 0 ? 0x4040 : 0;
    for (uint32_t i = 0; i < 32 && where == DIAGONAL; ++i) reinterpret_cast<volatile tt_l1_ptr uint8_t*>(at)[64+i/16*3*256+i%16*17] = 0x40;
}

// The cores of the other groups with the same rows. Each of them computes some columns of a buffer, which is at the same address on all cores, and
// gives them to the others. All do the same exchanges in the same order, and count them.
struct Others {
#ifdef NN_ASKED
    static constexpr uint32_t cb_part = 6, cb_whole = 8, cb_sums = 10, number = groups-1;
    uint32_t done = 0, core[number];
    Others() {
        for (uint32_t j = 0; j < number; ++j) core[j] = (nn::me()+(j+1)*NN_APART)%(groups*NN_APART);
    }
    // The buffer is free for the next exchange. Of the others of core[j], this one is number-1-j.
    void ask() const {
        for (uint32_t j = 0; j < number; ++j) nn::raise(core[j], get_semaphore(NN_ASKED+number-1-j));
    }
    // The columns [from, to) of `rows` rows of the buffer `at` are done. Returns when the other columns are there, too.
    void exchange(uint32_t at, uint32_t stride, uint32_t from, uint32_t to, uint32_t rows, uint32_t size = tile) {
        ++done;
        for (uint32_t j = 0; j < number; ++j) {
            nn::until(nn::words(get_semaphore(NN_ASKED+j)), done);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t here = at+(r*stride+from)*size;
                noc_async_write(here, nn::at(core[j], here), (to-from)*size);
            }
        }
        for (uint32_t j = 0; j < number; ++j) nn::tell(core[j], get_semaphore(NN_CAME+number-1-j));
        for (uint32_t j = 0; j < number; ++j) nn::until(nn::words(get_semaphore(NN_CAME+j)), done);
    }
    // The same when the compute kernel meets the others there (nn_patch.hpp).
    void meet(uint32_t at, uint32_t stride, uint32_t from, uint32_t to, uint32_t rows, uint32_t size = tile) {
        ask();
        cb_wait_front(cb_part, 1);
        cb_pop_front(cb_part, 1);
        exchange(at, stride, from, to, rows, size);
        cb_reserve_back(cb_whole, 1);
        cb_push_back(cb_whole, 1);
    }
    // Of the squares and the numbers of every row, for a norm
    void sums(uint32_t group, uint32_t rows) { meet(get_write_ptr(cb_sums), groups, group, group+1, rows, 4096); }
#endif
};
