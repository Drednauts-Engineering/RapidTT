#include "mcast.hpp"  // one: the root, on each NoC
#include "nn_dense_input.hpp"
#include "nn_best.hpp"
#include "nn_again.hpp"

// Both processors bring the input and read one half of each column. The one on NoC 0 also says how many there are, and sends the results.
using namespace again;

namespace {
constexpr uint32_t list = (8*many+63)&~63u;             // bytes of a page of the lists
constexpr uint32_t size = NN_SIZE, piece = dense::block*dense::columns*size;        // bytes of a tile of the matrix, and of a piece of it (nn_dense_io.cpp)

constexpr uint32_t first = noc_index ? half : 0, end = noc_index ? dense::total : half;     // the inputs that come on this NoC

inline uint32_t common(uint32_t i) { return get_common_arg_val<uint32_t>(i); }

// A word of a list whose column may have to be read
struct Unit { uint32_t row, place, word; };

struct Plan {
    Unit unit[mine];
    uint32_t count = 0;                                 // that have to be computed. The others stand behind them
    uint32_t all = 0;

    // self: the number of a worker
    void make(uint32_t self) {
        const uint32_t room = get_write_ptr(cb_lists)+noc_index*mine*list;
        for (uint32_t u = self; u < units; u += workers) {
            unit[all] = {u%rows, u/rows, 0};
            noc_async_read(nn::page(common(2), list, u%rows), room+list*all++, list);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        const uint32_t live = common(5) ? *nn::words(common(5)) : rows;     // the step table, if we have it
        Unit left[mine];
        uint32_t others = 0;
        for (uint32_t i = 0; i < all; ++i) {
            const pick::Keys from = pick::keys(room+list*i);
            const int32_t first = from[0], key = from[2*unit[i].place];
            unit[i].word = from[2*unit[i].place+1];
            // Even a full list of ties in the copy can have a single winner in the original.
            const bool near = unit[i].row < live && key != pick::least && number(first)-number(key) <= __builtin_bit_cast(float, uint32_t(NN_REACH));
            if (near) unit[count++] = unit[i];
            else left[others++] = unit[i];
        }
        for (uint32_t i = 0; i < others; ++i) unit[count+i] = left[i];
    }
    static float number(int32_t key) { return __builtin_bit_cast(float, pick::bits(key)); }
};

// The inputs of this NoC in the column of tiles that has this word
inline void read(uint32_t word) {
    const uint32_t local = word-(NN_CARDS == 1 ? 0 : *nn::words(common(0))*NN_WORDS), column = local/32;
    const uint32_t core = column/dense::columns, at = column%dense::columns;
    cb_reserve_back(cb_w+noc_index, end-first);
    uint32_t to = get_write_ptr(cb_w+noc_index);
    for (uint32_t i = first; i < end; ++i, to += size) {
        const uint32_t p = i/dense::block*NN_SPAN+core;
        noc_async_read_one_packet(nn::bank(p%nn::banks, common(3)+p/nn::banks*piece+(i%dense::block*dense::columns+at)*size), to, size);
    }
    noc_async_read_barrier();
    cb_push_back(cb_w+noc_index, end-first);
}

// What the word of a unit gets, as a key
inline int32_t result(const Unit& u) {
    const uint32_t c = u.word%32, r = u.row;
    const uint32_t x = pick::keys(get_read_ptr(cb_y))[tall == 8 ? c/16*128+r*16+c%16 : (r/16*2+c/16)*256+r%16*16+c%16];
    return static_cast<int32_t>(x ^ (static_cast<int32_t>(x) >> 31 & INT32_MAX));
}

inline uint32_t slot(uint32_t row, uint32_t place) { return get_write_ptr(cb_room)+16*(row/homes*many+place); }

// The best word of row r, to its page of the result
inline void finish(uint32_t row) {
    const uint32_t from = slot(row, 0), to = get_write_ptr(cb_room)+16*((rows+homes-1)/homes*many)+64*(row/homes);
    int32_t best = pick::least;
    uint32_t word = 0;
    for (uint32_t i = 0; i < many; ++i) {
        const pick::Keys that = pick::keys(from+16*i);
        const int32_t key = that[0];
        const uint32_t w = that[1];
        if (key > best || (key == best && w < word)) best = key, word = w;             // of equal ones the first
    }
    if (NN_GAP && word >= NN_PREFIX) word += NN_GAP;    // the words of a draft are two ranges
    const auto out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
    if (NN_CARDS == 1) out[0] = word;
    else out[0] = best, out[1] = word;
    pick::settle(out+(NN_CARDS > 1));
    noc_async_write(to, nn::page(common(4), 64, row), NN_CARDS == 1 ? 4 : 8);
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const uint32_t self = nn::me(), room = get_write_ptr(cb_x+noc_index), ready = get_semaphore(noc_index), come = get_semaphore(2);
    if (self == NN_ROOT) dense::cast(room, ready);
    if (self%apart == 0 && self/apart < workers) {
        Plan plan;
        plan.make(self/apart);
        nn::mark(1);
        if (noc_index == 0) {
            *nn::words(get_write_ptr(cb_plan)) = plan.count;
            nn::settle(nn::words(get_write_ptr(cb_plan)));
            cb_push_back(cb_plan, 1);
        }
        // The answers of the words that are too far behind the first one are here now, the others come from the compute kernel.
        const uint32_t out = get_write_ptr(cb_lists)+2*mine*list;
        const auto answer = [&](uint32_t i, int32_t key) {
            const Unit& u = plan.unit[i];
            const auto to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out+16*i);
            to[0] = key, to[1] = u.word;
            pick::settle(to+1);
            noc_async_write_one_packet(out+16*i, nn::at(u.row%homes, slot(u.row, u.place)), 16);
        };
        if (noc_index == 0) for (uint32_t i = plan.count; i < plan.all; ++i) answer(i, pick::least);
        uint32_t told = 0;
        const auto take = [&] {                         // of the compute kernel
            cb_wait_front(cb_y, 1);
            invalidate_l1_cache();
            answer(told, result(plan.unit[told]));
            cb_pop_front(cb_y, 1);
            ++told;
        };
        bool there = false;
        const auto input = [&] {
            nn::until(nn::words(ready), dense::pieces);
            cb_push_back(cb_x+noc_index, end-first);
            there = true;
            nn::mark(3);
        };
        for (uint32_t i = 0; i < plan.count; ++i) {
            read(plan.unit[i].word);
            if (i == 0) nn::mark(2);
            if (!there) input();
            if (noc_index == 0) while (cb_pages_available_at_front(cb_y, 1)) take();
        }
        if (noc_index == 0) {
            while (told < plan.count) take();
            noc_async_write_barrier();                  // L1 can take an increment before the write that was sent ahead of it
            nn::mark(4);
            for (uint32_t i = 0; i < plan.all; ++i) nn::raise(plan.unit[i].row%homes, come);
        }
    }
    if (noc_index == 0 && self < homes) {
        const uint32_t here = (rows-self+homes-1)/homes;
        nn::until(nn::words(come), here*many);
        invalidate_l1_cache();
        for (uint32_t k = 0; k < here; ++k) finish(self+k*homes);
        nn::mark(5);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(6);
}
