#include "nn_io.hpp"
#include "mcast.hpp"  // ring: the cores of a column, each to all of it
#include "nn_gated_chunk.hpp"

// All that a core reads, in the lower half of the grid on NoC 0 and in the upper half on NoC 1: from GDDR the rows of the streams and of y, and once the weights, and from its neighbours what the cores of a line
// need of each other. The weights are the same for all cores of a column. Each of them reads its share and sends it to the others: a single core
// would wait four times as long for all of them, while the others read rows.
//
// Everything is asked for as soon as it can be, in any order, and counted in rows. This kernel waits for nothing alone, for its neighbours wait for its
// flags. Who has a part of row t says so to those that need it, and keeps it in half t%2 of its buffer.
//
// GDDR does not serve the cores in turn. While it is busy the last line of cores gets nearly all that it wants on NoC 0, which goes down, and the first one
// nothing: its first row had landed when the last line had six of them. So the upper lines read on NoC 1, which goes up and has doors of its own. And only
// the first row is asked for before all of the weights are there, for which everybody waits: the first step does not need them.
using namespace gated;

namespace {
constexpr uint32_t together = 8;                            // tiles of a page of down and up
enum : uint32_t { of_weights = 1, of_shares, of_factors, of_z, of_rows };       // transactions. The last ones are those of the groups of pages of rows
constexpr uint32_t group = NN_GROUP, groups = NN_GROUPS;    // pages, and how many groups are under way at most

inline void ask(uint32_t what) { noc_async_read_set_trid(what); }
inline bool arrived(uint32_t what) {
    return noc_cmd_buf_ready(noc_index, read_cmd_buf) && ncrisc_noc_read_with_transaction_id_flushed(noc_index, what);
}

// Are there so many pages behind the first `before`?
inline bool more(uint32_t cb, uint32_t before, uint32_t pages) { return cb_pages_available_at_front(cb, before+pages); }

// Flag i of those that begin with this semaphore
inline void tell(uint32_t core, uint32_t semaphore, uint32_t i) { nn::raise(core, get_semaphore(semaphore+i/4), 1u << 8*(i%4)); }
inline bool told(uint32_t semaphore, uint32_t first, uint32_t last, uint32_t row) {
    for (uint32_t i = first; i <= last; ++i)
        if ((*nn::words(get_semaphore(semaphore+i/4)) >> 8*(i%4) & 0xff) <= row) return false;
    return true;
}
}  // namespace

void kernel_main() {
    const uint32_t line = get_arg_val<uint32_t>(0), column = get_arg_val<uint32_t>(1), neighbours = NN_WIDE*line;
    const uint32_t first = first_place(column), places = first_place(column+1)-first, start = first_row(line), rows = first_row(line+1)-start;
    const auto buffer = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };

    // The weights: buffer, tiles of a page, and pages for each place. This core reads some of the pages.
    struct Matrix { uint32_t cb, from, tiles, each; };
    constexpr uint32_t each = rank*streams/together;
    constexpr Matrix matrices[] = {{cb_down, 3, together, each}, {cb_inject, 4, streams, takes}, {cb_up, 5, together, each}, {cb_scale, 6, 1, 1}};
    const auto my_pages = [&](auto f) {                     // f(matrix, first, count)
        const uint32_t all = places*(2*each+takes+1), begin = line*all/high, end = (line+1)*all/high;
        uint32_t before = 0;
        for (const auto& m : matrices) {
            const uint32_t n = places*m.each, a = begin > before ? begin-before : 0, b = end > before ? (end-before < n ? end-before : n) : 0;
            if (a < b) f(m, a, b-a);
            before += n;
        }
    };
    enum : uint32_t { wanted, coming, going, sent } weights = reads ? wanted : sent;    // this core's pages
    bool all_weights = !reads;

    // The buffers begin at the same address on all cores.
    const uint32_t squares_at = get_read_ptr(cb_squares), inverse_at = get_read_ptr(cb_inverse), parts_at = get_read_ptr(cb_parts);
    const uint32_t mixed_at = get_read_ptr(cb_mixed);
    const bool first_sum = column == 0, any_sum = reads && column <= sums, inject = takes && column == sums;

    // The pages of a row: of the streams, of y, and `take`
    constexpr uint32_t of_streams = begins ? 0 : streams;
    const uint32_t pages_of_row = places*(of_streams+ys)+adds*ys, groups_of_row = (pages_of_row+group-1)/group;
    const uint32_t h_at = get_write_ptr(cb_h), y_at = get_write_ptr(cb_y), take_at = get_write_ptr(cb_take);
    const auto ask_for_page = [&](uint32_t t, uint32_t i) {
        const uint32_t row = start+t, half = t%early;
        if (i < places*of_streams) {
            const uint32_t s = i/places, c = i%places;
            noc_async_read(nn::page(buffer(0), 2048, (s*tall+row)*parts+first+c), h_at+2048*(half*streams*places+streams*c+s), 2048);
        } else if (i < places*(of_streams+ys)) {
            const uint32_t c = i-places*of_streams, size = get_tile_size(cb_y);
            noc_async_read(nn::page(buffer(c < places ? 1 : 7), size, row*parts+first+c%places), y_at+size*(half*ys*places+c), size);
        } else {
            const uint32_t j = i-places*(of_streams+ys);
            noc_async_read(nn::page(buffer(j ? 8 : 2), 4096, row), take_at+4096*(half*ys+j), 4096);
        }
    };
    uint32_t asked_groups = 0, landed = 0;                  // of all rows

    // Rows of which this is done, and what is on its way
    uint32_t there = 0, squares = 0, shares = 0, results = 0, factors = 0, given = 0, mixes = 0;
    bool some_shares = false, some_factors = false, some_z = false;
    const uint32_t sum_rows = any_sum ? rows : 0, results_of_all = any_sum && !inject ? rows : 0, rows_read = reads ? rows : 0;
    const auto room_for = [&](uint32_t t) {
        const uint32_t ahead = t-there+1;
        return (begins || cb_pages_reservable_at_back(cb_h, ahead*streams*places)) && (!ys || cb_pages_reservable_at_back(cb_y, ahead*ys*places)) &&
            (!adds || cb_pages_reservable_at_back(cb_take, ahead*ys*pages));
    };
    nn::mark(7);
    while (there < rows || !all_weights || shares < sum_rows || results < results_of_all || mixes < rows_read) {
        invalidate_l1_cache();
        if (weights == wanted && asked_groups >= groups_of_row) {
            ask(of_weights);
            my_pages([&](const Matrix& m, uint32_t a, uint32_t n) {
                const uint32_t bytes = m.tiles*get_tile_size(m.cb);
                for (uint32_t i = a; i < a+n; ++i) noc_async_read(nn::page(buffer(m.from), bytes, first*m.each+i), get_write_ptr(m.cb)+i*bytes, bytes);
            });
            weights = coming;
        } else if (weights == coming && arrived(of_weights)) {
            nn::mark(8);
            if constexpr (high > 1)
                my_pages([&](const Matrix& m, uint32_t a, uint32_t n) {
                    const uint32_t bytes = m.tiles*get_tile_size(m.cb), from = get_write_ptr(m.cb)+a*bytes;
                    mcast::write(from, nn::over(column, NN_WIDE*(high-1)+column, from), n*bytes, high-1);
                });
            weights = going;
        } else if (weights == going && ncrisc_noc_nonposted_writes_flushed(noc_index)) {           // the flags could pass them
            for (uint32_t l = 0; l < high; ++l) nn::raise(NN_WIDE*l+column, get_semaphore(sem_weights));
            weights = sent;
            nn::mark(9);
        }
        if (!all_weights && *nn::words(get_semaphore(sem_weights)) == high) {
            for (const auto& m : matrices) if (m.each) cb_push_back(m.cb, places*m.each*m.tiles);
            all_weights = true;
            nn::mark(10);
        }
        // The streams and y
        if (landed < asked_groups && arrived(of_rows+landed%groups) && ++landed%groups_of_row == 0) {
            if constexpr (!begins) cb_push_back(cb_h, streams*places);
            if constexpr (ys != 0) cb_push_back(cb_y, ys*places);
            if constexpr (adds) cb_push_back(cb_take, ys*pages);
            note(0, there++);
        }
        if (asked_groups < (all_weights ? rows : 1)*groups_of_row && asked_groups-landed < groups) {
            const uint32_t t = asked_groups/groups_of_row, i = asked_groups%groups_of_row;
            if (i || room_for(t)) {
                ask(of_rows+asked_groups%groups);
                for (uint32_t p = i*group; p < (i+1)*group && p < pages_of_row; ++p) ask_for_page(t, p);
                ++asked_groups;
            }
        }
        if constexpr (!reads) continue;
        // The squares of a row, their sum, and the factors that are made of it
        if (squares < rows && more(cb_squares, squares-factors-some_factors, 1)) tell(neighbours, sem_squares, column), ++squares;
        if (some_factors) {
            if (arrived(of_factors)) {
                cb_push_back(cb_factors, pages);
                some_factors = false;
                ++factors;
            }
        } else if (factors < rows && told(sem_sums, 0, 0, factors)) {
            cb_reserve_back(cb_factors, pages);
            ask(of_factors);
            noc_async_read(nn::at(neighbours, inverse_at+factors%2*4096), get_write_ptr(cb_factors), 4096);
            cb_pop_front(cb_squares, 1);
            some_factors = true;
        }
        // The parts of the products with down and inject, and what is made of their sums
        if (given < rows && more(cb_parts, (given-mixes-some_z)*sums, sums)) {
            for (uint32_t q = 1; q <= sums; ++q) tell(neighbours+q, sem_parts, column);
            ++given;
        }
        if (some_z) {
            if (arrived(of_z)) {
                cb_push_back(cb_z, rank);
                some_z = false;
                ++mixes;
            }
        } else if (mixes < rows && told(sem_sums, 1, sums, mixes)) {
            cb_reserve_back(cb_z, rank);
            ask(of_z);
            for (uint32_t q = 0; q < rank; ++q) noc_async_read(nn::at(neighbours+1+q, mixed_at+mixes%2*2048), get_write_ptr(cb_z)+2048*q, 2048);
            cb_pop_front(cb_parts, sums);
            some_z = true;
        }
        if (!any_sum) continue;
        // The sum that this core makes: the tile of each neighbour, and the result. When all have a row, they are done with the result two rows before.
        if (some_shares) {
            if (arrived(of_shares)) {
                cb_push_back(cb_shares, NN_WIDE);
                some_shares = false;
                if (inject)                                 // nobody waits for its result, but now the parts can go
                    for (uint32_t i = 0; i < NN_WIDE; ++i) tell(neighbours+i, sem_sums, column);
                ++shares;
            }
        } else if (shares < rows && told(first_sum ? sem_squares : sem_parts, 0, NN_WIDE-1, shares)) {
            const uint32_t from = first_sum ? squares_at+shares%2*4096 : parts_at+(shares%2*sums+column-1)*4096;
            if (!inject && shares >= 2) cb_pop_front(first_sum ? cb_inverse : cb_mixed, 1);
            cb_reserve_back(cb_shares, NN_WIDE);
            ask(of_shares);
            for (uint32_t i = 0; i < NN_WIDE; ++i) noc_async_read(nn::at(neighbours+i, from), get_write_ptr(cb_shares)+4096*i, 4096);
            some_shares = true;
        }
        const uint32_t gone = shares+some_shares;           // results that are popped: all but two of these
        if (results < results_of_all && more(first_sum ? cb_inverse : cb_mixed, results-(gone > 2 ? gone-2 : 0), 1)) {
            for (uint32_t i = 0; i < NN_WIDE; ++i) tell(neighbours+i, sem_sums, column);
            ++results;
        }
    }
    ask(0);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    nn::mark(15);
}
