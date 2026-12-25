#include "nn_route.hpp"
#include "nn_route_pick.hpp"
#if NN_TOLD
#include "nn_ring.hpp"
#endif

// A core with 32 experts, or with the shared one. Both movers read its column of the router. The first one also reads x, the second one the
// bias. Then they share out the rows. With NN_TOLD the memory that fills rings with weights stands still until a core has its column (nn_ring.hpp).
using namespace route;

namespace {
constexpr uint32_t side = NN_SIDE;
constexpr uint32_t x_bytes = rows*32*2;                 // of a tile, in BF16
}  // namespace

#ifdef NN_INPUT
// Tile i of the input of the experts, a product with the i-th column of its own matrix. NN_INPUT: the common argument that says where that line stands
void input(uint32_t matrix, uint32_t i) {
    if constexpr (side == 0) cb_reserve_back(cb_x, inputs);
    nn::column::read<cb_matrix+3*side, inputs, NN_PAGE>(matrix, i, [](uint32_t p) { if (side == 0) nn::column::give_x(cb_x, p); });
    if constexpr (side == 0) {
#if NN_TOLD
        nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);
        noc_async_atomic_barrier();
#endif
        cb_wait_front(cb_input, 1);
        nn::column::forget(matrix);
#ifdef NN_PARTS_OWN                                         // the other cards make the other tiles: Parts in nn/moe.py
        const uint32_t card = *nn::words(get_common_arg_val<uint32_t>(NN_INPUT+1)), core = NN_PARTS_FIRST+i/NN_PARTS_EACH, at = card*NN_PARTS_EACH+i%NN_PARTS_EACH;
#else
        const uint32_t core = i/NN_INPUT_EACH, at = i%NN_INPUT_EACH;
#endif
        noc_async_write_one_packet(get_read_ptr(cb_input), nn::at(core, get_common_arg_val<uint32_t>(NN_INPUT)+at*x_bytes), x_bytes);
        noc_async_write_barrier();
        nn::mark(4);
    }
}
#endif

void kernel_main() {
    nn::mark(0);
    invalidate_l1_cache();
    const uint32_t x = get_common_arg_val<uint32_t>(0), table = get_common_arg_val<uint32_t>(1), matrix = get_common_arg_val<uint32_t>(2);
    if constexpr (NN_LEAST != 0) if (few(table)) return;
#ifdef NN_INPUT
    if (const uint32_t i = nn::column::number(nn::me()); i < NN_OUTPUTS) return input(matrix, i);
    else if (i < NN_BEFORE) {                           // here only to fill the rectangle
#if NN_TOLD
        if constexpr (side == 0) nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);
        noc_async_atomic_barrier();
#endif
        return;
    }
#endif
    const uint32_t bias = get_common_arg_val<uint32_t>(3), column = me(nn::me()), arrived = get_semaphore(0);
    const bool biased = NN_BIAS && column < columns;
    if constexpr (side == 0) {
        cb_reserve_back(cb_x, inputs);
        nn::column::ask(x, get_write_ptr(cb_x), inputs, x_bytes, NN_X_EACH, column, last);
    } else if (biased) {
        cb_reserve_back(cb_bias, 1);
        noc_async_read_set_trid(nn::column::asked);
        noc_async_read_one_packet(nn::page(bias, 4096, column), get_write_ptr(cb_bias), 4096);
    }
    nn::column::read<cb_matrix+3*side, inputs, NN_PAGE>(matrix, column, [&](uint32_t p) {
        if (side == 0) nn::column::give_x(cb_x, p);
        else if (biased && !p) cb_push_back(cb_bias, 1);
    });
#if NN_TOLD
    if constexpr (side == 0) nn::ring::resume(nn::me(), NN_TOLD, NN_COMMONS-3*NN_TOLD);
#endif

    const auto position = nn::words(table)+4+most;
    if (column == columns) {                             // the weight of the shared expert, for every row
        if constexpr (side == 0) {
            cb_wait_front(cb_scores, 1);
            invalidate_l1_cache();
            const auto scores = nn::words(get_read_ptr(cb_scores));
            const uint32_t at = get_write_ptr(cb_choices)+most*choice*4;
            for (uint32_t r = 0; r < most; ++r) nn::words(at)[r] = scores[word_of(r, 0)];
            nn::settle(at+(most-1)*4);
            noc_async_write_one_packet(at, nn::at(place(root), at), most*4);
            noc_async_write_barrier();
            nn::raise(place(root), arrived);
            noc_async_atomic_barrier();
        }
        return;
    }
    cb_wait_front(cb_scores, 1+NN_SIGMOID);
    if constexpr (side == 0) nn::column::forget(matrix);
    nn::mark(4);
    invalidate_l1_cache();
    const auto scores = nn::words(get_read_ptr(cb_scores)), values = scores+(NN_SIGMOID ? tile_words : 0);
    const uint32_t offers = get_write_ptr(cb_offers);
    auto home = [](uint32_t r) { return place(most == 1 ? root : last+r); };             // of a row
    if constexpr (most == 1) {
        if (position[0] == none) return;
        // Of the flags `arrived` only the root has some to wait for
        pick_together<side>(scores, values, 32*column, nn::words(offers)+offer, nn::words(arrived), nn::words(offers));
        nn::mark(5);
        if constexpr (side == 0) {
            nn::settle(offers+(3*chosen-1)*4);
            noc_async_write_one_packet(offers, nn::at(home(0), offers+column*offer*4), offer*4);
            noc_async_write_barrier();
            nn::raise(home(0), arrived);
            noc_async_atomic_barrier();
            nn::mark(6);
        }
        return;
    }
    for (uint32_t r = side; r < most; r += 2) {
        if (position[r] == none) continue;
        const uint32_t mine = offers+r*offer*4;
        pick(scores, values, r, 32*column, nn::words(mine));
        nn::settle(mine+(3*chosen-1)*4);
        noc_async_write_one_packet(mine, nn::at(home(r), offers+column*offer*4), offer*4);
    }
    nn::mark(5);
    noc_async_write_barrier();
    for (uint32_t r = side; r < most; r += 2)
        if (position[r] != none) nn::raise(home(r), arrived);
    noc_async_atomic_barrier();
    nn::mark(6);
}
