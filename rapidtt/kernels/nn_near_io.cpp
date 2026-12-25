#include "mcast.hpp"  // one: the root, on each NoC
#include "nn_dense_input.hpp"
#include "nn_best.hpp"
#include "nn_order.hpp"
#include "nn_near.hpp"

// Both processors bring the input and read one half of each column. The one on NoC 0 also looks at the results, and is the home of a row.
using namespace near;

namespace {
constexpr uint32_t size = NN_SIZE, piece = dense::block*dense::columns*size;        // bytes of a tile of the matrix, and of a piece of it (nn_dense_io.cpp)
constexpr uint32_t first = noc_index ? half : 0, end = noc_index ? dense::total : half;     // the inputs that come on this NoC
constexpr uint32_t bars = 128;                          // bytes of the page that says how large a number has to be
using Mine = pick::Peaks<rows, dense::columns>;
enum : uint32_t { NUMBER, X, BARS, MATRIX, RESULT };    // the arguments that all cores have
inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// Which columns of this core are looked at again, and for which rows
struct Plan {
    int32_t bar[rows];
    uint32_t mask[dense::columns] = {}, count = 0;
    uint8_t column[dense::columns];

    void make(bool works) {
        const uint32_t room = get_write_ptr(cb_room)+noc_index*bars;
        noc_async_read(nn::bank(0, common(BARS)), room, bars);
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t r = 0; r < rows; ++r) bar[r] = pick::keys(room)[r];
        if (!works) return;
        const uint32_t peaks = get_read_ptr(cb_peaks);
        for (uint32_t r = 0; r < rows; ++r) {
            const int32_t low = bar[r];                 // larger ones count: none in a row that the step does not have
            if (pick::keys(peaks+Mine::high(r))[0] <= low) continue;
            const pick::Keys of = pick::keys(peaks)+Mine::of_row*r;
            for (uint32_t c = 0; c < dense::columns; ++c) {
                const int32_t a = of[4*c], b = of[4*c+1], d = of[4*c+2], e = of[4*c+3];
                if (std::max(std::max(a, b), std::max(d, e)) > low) mask[c] |= 1u << r;
            }
        }
        for (uint32_t c = 0; c < dense::columns; ++c) if (mask[c]) column[count++] = c;
    }
};

// The inputs of this NoC in a column of tiles of this core
inline void read(uint32_t self, uint32_t column) {
    cb_reserve_back(cb_w+noc_index, end-first);
    uint32_t to = get_write_ptr(cb_w+noc_index);
    for (uint32_t i = first; i < end; ++i, to += size) {
        const uint32_t p = i/dense::block*NN_SPAN+self;
        noc_async_read_one_packet(nn::bank(p%nn::banks, common(MATRIX)+p/nn::banks*piece+(i%dense::block*dense::columns+column)*size), to, size);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w+noc_index, end-first);
}

// The best word of every row so far
struct Found {
    int32_t key[rows];
    uint32_t word[rows];

    Found() { for (uint32_t r = 0; r < rows; ++r) key[r] = pick::least, word[r] = 0; }
    void see(uint32_t r, int32_t k, uint32_t w) {
        if (k > key[r] || (k == key[r] && w < word[r])) key[r] = k, word[r] = w;                // of equal ones the first
    }
    // What the words of a tile get. mask: the rows for which one of them counts
    void take(uint32_t mask, uint32_t tile) {
        const uint32_t before = 32*tile, words = NN_VOCABULARY-before < 32 ? NN_VOCABULARY-before : 32;
        const uint32_t from = NN_GAP && before >= NN_PREFIX ? before+NN_GAP : before;               // the words of a draft are two ranges
        const auto y = nn::words(get_read_ptr(cb_y));
        for (; mask; mask &= mask-1) {
            const uint32_t r = __builtin_ctz(mask);
            for (uint32_t c = 0; c < words; c += 8) {
                const auto at = y+(tall == 8 ? c/16*128+r*16 : (r/16*2+c/16)*256+r%16*16)+c%16;
                uint32_t x[8];
#pragma GCC unroll 8
                for (uint32_t i = 0; i < 8; ++i) x[i] = at[i];
                for (uint32_t i = 0; i < 8 && c+i < words; ++i)
                    see(r, static_cast<int32_t>(x[i] ^ (static_cast<int32_t>(x[i]) >> 31 & INT32_MAX)), from+c+i);
            }
        }
    }
};

inline uint32_t slot(uint32_t row, uint32_t core) { return get_write_ptr(cb_home)+row/homes*(16*busy+64)+16*core; }

// The best word of a row of all cores, to its page of the result. there: whether the step has this row
inline void finish(uint32_t row, bool there) {
    Found best;
    for (uint32_t c = 0; there && c < busy; ++c) best.see(0, pick::keys(slot(row, c))[0], pick::keys(slot(row, c))[1]);
    const uint32_t to = get_write_ptr(cb_home)+(rows+homes-1)/homes*(16*busy+64)+64*(row/homes);
    const auto out = nn::words(to);
    if (NN_CARDS == 1) out[0] = best.word[0];
    else out[0] = best.key[0], out[1] = best.word[0];
    pick::settle(out+(NN_CARDS > 1));
    noc_async_write(to, nn::page(common(RESULT), 64, row), NN_CARDS == 1 ? 4 : 8);
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const uint32_t self = nn::me(), ready = get_semaphore(noc_index), come = get_semaphore(2);
    const bool works = self < busy, home = noc_index == 0 && self < homes;
    if (self == NN_ROOT) dense::cast(get_write_ptr(cb_x+noc_index), ready);
    if (works || home) {
        Plan plan;
        plan.make(works);
        nn::mark(1);
        if (works && noc_index == 0) {
            *nn::words(get_write_ptr(cb_plan)) = plan.count;
            nn::settle(nn::words(get_write_ptr(cb_plan)));
            cb_push_back(cb_plan, 1);
        }
        Found found;
        const uint32_t card = NN_CARDS == 1 ? 0 : *nn::words(common(NUMBER));
        uint32_t told = 0;
        const auto take = [&] {                         // what the compute kernel has made of the next column
            cb_wait_front(cb_y, 1);
            invalidate_l1_cache();
            const uint32_t c = plan.column[told++];
            found.take(plan.mask[c], order::tile(card, self*dense::each+c));
            cb_pop_front(cb_y, 1);
        };
        for (uint32_t i = 0; i < plan.count; ++i) {
            read(self, plan.column[i]);
            if (i == 0) {
                nn::mark(2);
                nn::until(nn::words(ready), dense::pieces);
                cb_push_back(cb_x+noc_index, end-first);
                nn::mark(3);
            }
            if (noc_index == 0) while (cb_pages_available_at_front(cb_y, 1)) take();
        }
        if (works && noc_index == 0) {
            while (told < plan.count) take();
            const uint32_t out = get_write_ptr(cb_room)+2*bars;
            for (uint32_t r = 0; r < rows; ++r) nn::words(out+16*r)[0] = found.key[r], nn::words(out+16*r)[1] = found.word[r];
            nn::settle(nn::words(out+16*(rows-1))+1);
            for (uint32_t r = 0; r < rows; ++r) if (plan.bar[r] != INT32_MAX) noc_async_write_one_packet(out+16*r, nn::at(r%homes, slot(r, self)), 16);
            noc_async_write_barrier();                  // L1 can take an increment before the write that was sent ahead of it
            nn::mark(4);
            for (uint32_t h = 0; h < homes; ++h) nn::raise(h, come);
        }
        if (home) {
            nn::until(nn::words(come), busy);
            invalidate_l1_cache();
            for (uint32_t r = self; r < rows; r += homes) finish(r, plan.bar[r] != INT32_MAX);
            nn::mark(5);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(6);
}
