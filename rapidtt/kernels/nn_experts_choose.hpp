#pragma once
// While the router chooses on some of the cores, the first ones bring the weights of the shared expert. Cores count as for the units
// (experts::number). At most 16 of them have the shared one. The next nine have the columns of the router, the next ones the pairs of rows
// in each column. The cores before the last one choose among their offers, one core for each row. The last one makes the table.
#include "nn_room.hpp"
#include "nn_route.hpp"
#include "nn_route_pick.hpp"
#include "nn_route_table.hpp"

namespace route {
constexpr uint32_t side = NN_SIDE;
constexpr uint32_t picker(uint32_t c, uint32_t i) { return spread::core(::experts::swap(after+c*sets+i)); }
constexpr uint32_t home(uint32_t r) { return most == 1 ? root : spread::core(::experts::swap(root-1-r)); }

// Each mover brings one half of each page, as nn_column.hpp does for a router on its own.
inline void weights(uint32_t column, uint32_t ready) {
    constexpr uint32_t bytes = 2048*page, pages = inputs/page;
    static_assert(nn::counted(1) && pages <= 15);
    const uint32_t matrix = get_common_arg_val<uint32_t>(2), cb = cb_matrix+3*side;
    if constexpr (direct && !side) cb_reserve_back(cb_x, inputs);
    cb_reserve_back(cb, inputs);
    const uint32_t to = get_write_ptr(cb)+side*bytes/2;
    for (uint32_t i = 0; i < pages; ++i) {
        noc_async_read_set_trid(1+i);
        noc_async_read_one_packet(nn::page(matrix, bytes, column*(pages|1)+i, side*bytes/2), to+i*bytes, bytes/2);
        // Fetch this part of x straight from its line cores. The same transaction tracks both it and the weights.
        if constexpr (direct) {
            const uint32_t x = get_common_arg_val<uint32_t>(1), local = get_write_ptr(cb_x);
            constexpr uint32_t tile = rows*32*2;
            for (uint32_t j = side; j < page; j += 2) {
                const uint32_t k = i*page+j;
                noc_async_read_one_packet(nn::at(k, x), local+k*tile, tile);
            }
        }
    }
    for (uint32_t i = 0; i < pages; ++i) {
        noc_async_read_barrier_with_trid(1+i);
        cb_push_back(cb, page);
        if constexpr (direct && !side) {
            cb_push_back(cb_x, page);
            if (!i) nn::mark(14);
        } else if (side == 0 && !i) {
            nn::until(nn::words(ready), 1);
            cb_push_back(cb_x, first);
            nn::mark(14);
        }
    }
    noc_async_read_set_trid(0);
    nn::mark(8);
}

// The shared units can come before any decision, straight from their tensor.
inline void shared(uint32_t number) {
    if (number >= NN_UNITS) return;
    constexpr uint32_t bytes = NN_SHARED_PAGE, cb = ::experts::cb_shared+3*side;
    const uint32_t base = get_common_arg_val<uint32_t>(6)+number*::experts::deep*bytes+side*bytes/2;
    cb_reserve_back(cb, ::experts::tiles);
    const uint32_t to = get_write_ptr(cb)+side*bytes/2;
    for (uint32_t p = 0; p < ::experts::tiles/8; ++p)
        noc_async_read_one_packet(nn::bank((p+number)%nn::banks, base+p/nn::banks*bytes), to+p*bytes, bytes/2);
    noc_async_read_barrier();
    cb_push_back(cb, ::experts::tiles);
    nn::mark(12);
}

// For a single row both movers can pick at once. Bitonic merges: each block is ordered the other way than its neighbour.
// Fixed comparisons leave only min/max instructions on the two movers' path to the root.
struct Eight : Best {
    template <uint32_t block>
    __attribute__((always_inline)) void order() {
#pragma GCC unroll 4
        for (uint32_t gap = block/2; gap; gap /= 2) {
#pragma GCC unroll 8
            for (uint32_t k = 0; k < chosen; ++k) if (!(k & gap)) {
                const uint32_t i = k & block ? k+gap : k, j = i^gap;
                const int32_t a = key[i], b = key[j];
                key[i] = a > b ? a : b;
                key[j] = a < b ? a : b;
            }
        }
    }
    __attribute__((always_inline)) void sort(const nn::word* scores, uint32_t start) {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < chosen; ++k) key[k] = named(key_of(scores[word_of(0, start+k)]), start+k);
        order<2>();
        order<4>();
        order<8>();
    }
    __attribute__((always_inline)) void merge(const Eight& other) {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < chosen; ++k) {
            const int32_t b = other.key[chosen-1-k];
            if (b > key[k]) key[k] = b;
        }
        order<8>();
    }
};

inline void together(uint32_t c, uint32_t scores, uint32_t ready, uint32_t taken) {
    if (!*nn::words(get_common_arg_val<uint32_t>(3))) return;
    const uint32_t to = get_write_ptr(cb_offers);
    Eight a, b;
    a.sort(nn::words(scores), 16*side);
    b.sort(nn::words(scores), 16*side+8);
    a.merge(b);
    if constexpr (side) {
#pragma GCC unroll 8
        for (uint32_t k = 0; k < chosen; ++k) nn::words(to)[k] = a.key[k];
        nn::settle(to+4*(chosen-1));
        *nn::words(ready) = 1;
        nn::settle(ready);
    } else {
        nn::until(nn::words(ready), 1);
#pragma GCC unroll 8
        for (uint32_t k = 0; k < chosen; ++k) b.key[k] = nn::words(to)[k];
        a.merge(b);
        a.give(nn::words(scores), 0, 32*c, nn::words(to));
        nn::settle(to+(3*chosen-1)*4);
        noc_async_write_one_packet(to, nn::at(root, to+c*offer*4), offer*4);
        nn::tell(root, taken);
        nn::mark(10);
    }
}

inline void offers(uint32_t c, uint32_t pair) {
    const uint32_t taken = get_semaphore(7);
    const auto scores = nn::words(get_write_ptr(cb_scores));
    const uint32_t to = get_write_ptr(cb_offers), live = nn::words(get_common_arg_val<uint32_t>(3))[0];
    for (uint32_t r = 2*pair+side; r < live; r += 2*sets) {
        const uint32_t from = to+(columns+2*(r/(2*sets))+side)*offer*4;
        pick(scores, scores, r, 32*c, nn::words(from));
        nn::settle(from+(3*chosen-1)*4);
        noc_async_write_one_packet(from, nn::at(home(r), to+c*offer*4), offer*4);
    }
    noc_async_write_barrier();
    for (uint32_t r = 2*pair+side; r < live; r += 2*sets) nn::raise(home(r), taken);
    nn::mark(10);
}

inline void select(uint32_t number) {
    const uint32_t ready = get_semaphore(6), taken = get_semaphore(7), choices = get_write_ptr(cb_choices);
    if (number >= first && number < after) {
        const uint32_t c = number-first;
        cb_wait_front(cb_scores, 1);
        invalidate_l1_cache();
        nn::mark(9);
        const uint32_t scores = get_read_ptr(cb_scores);
        if (c == columns) {
            if constexpr (!side) {
                const uint32_t from = choices+most*choice*4;
                for (uint32_t r = 0; r < most; ++r) nn::words(from)[r] = nn::words(scores)[word_of(r, 0)];
                nn::settle(from+(most-1)*4);
                noc_async_write_one_packet(from, nn::at(root, from), most*4);
                nn::tell(root, taken);
            }
        } else if constexpr (most == 1) {
            together(c, scores, ready, taken);
        } else {
            for (uint32_t i = side; i < sets; i += 2) noc_async_write_one_packet(scores, nn::at(picker(c, i), scores), tile_words*4);
            noc_async_write_barrier();
            for (uint32_t i = side; i < sets; i += 2) nn::raise(picker(c, i), ready);
        }
    }
    if constexpr (most > 1) {
        if (number >= after && number < after+columns*sets) {
            nn::until(nn::words(ready), 1);
            offers((number-after)/sets, (number-after)%sets);
        }
        if (side == 0 && number < root && number >= root-most) {
            const uint32_t r = root-1-number, to = choices+r*choice*4;
            if (r >= nn::words(get_common_arg_val<uint32_t>(3))[0]) return;
            nn::until(nn::words(taken), columns);
            choose(nn::words(get_write_ptr(cb_offers)), nn::words(to));
            nn::settle(to+(2*chosen-1)*4);
            noc_async_write_one_packet(to, nn::at(root, to), choice*4);
            nn::tell(root, taken);
            nn::mark(11);
        }
    }
}
}  // namespace route
