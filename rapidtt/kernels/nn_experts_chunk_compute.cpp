#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/pack_untilize.h"
#include "api/compute/tilize.h"
#include "api/compute/reconfig_data_format.h"
#include "internal/tt-1xx/cache.h"
#include "nn_clocks.hpp"
#include "nn_experts_chunk.hpp"
#define NN_PACKER_SFPU
#include "nn_experts_math.hpp"
#include "nn_bfp.hpp"
#include "nn_mxfp4.hpp"
#if NN_SPARSE
#include "nn_experts_chunk_turn.hpp"
#endif

// The part of a core in the pages of its block: tiles of x, h of its units, and y of its columns if that is wanted here. nn_experts_chunk_io.cpp
// says who waits for whom.
using namespace experts;

namespace {
ALWI void wait(uint32_t cb, uint32_t n) {
    cb_wait_front(cb, n);
    cb_wait_front(twin(cb), n);
}
template <uint32_t kind> struct Kind { using Format = TimesUpper<kind>; };
template <> struct Kind<1> { using Format = Mxfp4Whole<cb_made, cb_own_h, wait>; };
using Routed = Kind<NN_KIND>::Format;
#if NN_UP_TILE == 320
using Up = WeightsTimesUpper<false, 1>;
#else
using Up = Routed;
#endif
using Shared = Kind<NN_SHARED_KIND>::Format;
static_assert(Routed::per == 1 && Shared::per == 1);

struct Job { uint32_t what, units, rows, weights; };    // weights: where those of the pairs are
#ifdef TRISC_PACK
static_assert(bring(1, false, 5) == TT_OP_SFPLOADI(1, sfpi::SFPLOADI_MOD0_LOWER, 5) && bring(6, true, 7) == TT_OP_SFPLOADI(2, sfpi::SFPLOADI_MOD0_UPPER, 7));
#endif

// Job n is there when the unpacker says so. The other processors do not wait for buffers.
Job job(uint32_t base, uint32_t n, uint32_t behind) {
    cb_wait_front(cb_jobs, behind+1);
    get_tile_address(cb_jobs, 0);
    invalidate_l1_cache();
    const uint32_t at = base+n % jobs*job_bytes;
    const auto from = reinterpret_cast<const volatile uint32_t*>(at);
    return {from[0], from[1], from[2], at+128};
}

void tiles_of_x(uint32_t i) {
    reconfig_data_format_srca(cb_rows);
    pack_reconfig_data_format(cb_own_x);
    tilize_init(cb_rows, piece, cb_own_x);
    cb_wait_front(cb_rows, piece);
    cb_reserve_back(cb_own_x, width);
    tilize_block(cb_rows, piece, cb_own_x, 0, i*piece);
    cb_push_back(cb_own_x, width);
    cb_pop_front(cb_rows, piece);
    tilize_uninit(cb_rows, cb_own_x);
}

template <uint32_t cb>
ALWI void pop() {
    cb_pop_front(cb, slot);
    cb_pop_front(twin(cb), slot);
}

// Whether the weights are made once for all pages of an expert. Then nobody needs those in cb any more.
template <class Format, uint32_t cb>
constexpr bool makes = Format::used(cb) != cb;

template <class Format, uint32_t cb>
void middle(const Job& j, uint32_t i) {
    const uint32_t first = first_unit(i, j.units), end = first_unit(i+1, j.units);
    cb_wait_front(cb_x, width);
    cb_reserve_back(cb_own_h, given);
    if (first < end) {
        reconfig_data_format(Format::used(cb), cb_x);
        pack_reconfig_data_format(cb_own_h);
#if NN_UP_TILE == 320
        UNPACK((up2(cb)));
#endif
        Format::start(cb_x, cb, go_up);
        constexpr uint32_t some = go_up/(1+NN_GATED);   // columns at a time
        for (uint32_t u = first; u < end; ++u) {
            if constexpr (!makes<Format, cb>) wait(cb, (u-first+1)*up_tiles);            // they come unit by unit
            for (uint32_t o = 0; o < outs; o += go_up) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < width; k += 8) Format::times(cb_x, k, cb, (u-first)*up_tiles+k*outs+o, go_up, 8, outs);
                tile_regs_commit();
                PACK((await_math()));
                PACK((activate<some, Format::upper>(reinterpret_cast<const volatile uint32_t*>(j.weights), j.rows)));
                PACK((await_vectors()));
                for (uint32_t c = 0; c < some; ++c) pack_tile<true>(c, cb_own_h, (u-(with_down ? 0 : first))*columns+o/(1+NN_GATED)+c);
                tile_regs_release();
            }
        }
#if NN_UP_TILE == 320
        UNPACK(get_local_cb_interface(cb).fifo_page_size = mxfp4::tile_words);
#endif
    }
    cb_push_back(cb_own_h, given);
    cb_pop_front(cb_x, width);
}

template <class Format, uint32_t cb>
void result(const Job& j, uint32_t start) {
    cb_wait_front(cb_h, inner);
    cb_reserve_back(cb_y, piece);
    reconfig_data_format(Format::used(cb), cb_h);
    pack_reconfig_data_format(cb_y);
    pack_untilize_dest_init<go_down, piece, false, 32, false, false>(cb_y);
    Format::start(cb_h, cb, go_down);
    for (uint32_t part = 0; part < piece/go_down; ++part) {
        tile_regs_acquire();
        Format::times(cb_h, 0, cb, start+part*go_down, go_down, j.units*columns, piece);
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<go_down, piece>(cb_y, 1, part);
        tile_regs_release();
    }
    cb_push_back(cb_y, piece);
    pack_untilize_uninit(cb_y);
    cb_pop_front(cb_h, inner);
}

#if NN_SPARSE
// Mxfp4Whole needs the whole of cb_made for each pass, so that both the scratch tiles and the finished weights start at the base.
// For a single page we can reuse that space: by the time we make down we are done with up. Both sizes are multiples of eight tiles.
inline void made_room(uint32_t tiles) {
#if defined(TRISC_UNPACK) || defined(TRISC_PACK)
    auto& b = get_local_cb_interface(cb_made);
    const uint32_t base = b.fifo_limit-b.fifo_size;
    b.fifo_num_pages = tiles;
    b.fifo_size = tiles*b.fifo_page_size;
    b.fifo_limit = base+b.fifo_size;
#endif
}
#endif

// A page of pairs. The weights stay as long as pages of their expert come. begun: h of this page has been made with the one before (`ahead`).
template <class Format, uint32_t cb>
void compute(const Job& j, const Job& next, bool begun, uint32_t i) {
#if NN_UP_TILE == 320
    // Only down is made. All pages of this expert still need up, in the original buffer.
    if (j.what & NEW) {
        made_room(slot-down_at);
        Format::prepare(cb, down_at, slot-down_at);
        made_room(slot);
    }
    if (!begun) middle<Up, cb>(j, i);
    if (ahead && !(j.what & LAST)) middle<Up, cb>(next, i);
    result<Format, cb>(j, 0);
    if (j.what & LAST) pop<cb>();
#else
    uint32_t start = down_at;
    if constexpr (makes<Format, cb>) if (j.what & NEW) {
#if NN_SPARSE
        if (selective && (j.what & TRIM)) {
            made_room(slot-down_at);
            Format::prepare(cb, down_at, slot-down_at);
            made_room(slot);
            start = 0;
        } else
#endif
        Format::prepare(cb, 0, slot);                   // it waits for them itself
        pop<cb>();
    }
    if (!begun) middle<Format, cb>(j, i);
    if (ahead && !(j.what & LAST)) middle<Format, cb>(next, i);
    if constexpr (!makes<Format, cb>) wait(cb, slot);
    if constexpr (with_down) result<Format, cb>(j, start);
    if constexpr (!makes<Format, cb>) if (j.what & LAST) pop<cb>();
#endif
}
}  // namespace

void kernel_main() {
    const Seat me = seat();
    if (me.block == blocks) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_x, cb_weights, cb_own_h);
    if constexpr (with_down) MATH((llk_math_reconfig_remap(true)));         // for the rows of y, once: it waits for everybody
    PACK((activation_init()));
    cb_wait_front(cb_jobs, 1);
    const uint32_t base = get_tile_address(cb_jobs, 0);
    uint32_t made = 0;                                  // pages whose x is in tiles
    nn::Clocks clocks;                                  // 0: waiting for a job. 1: tiles of x. 2, 3: a page of an expert, or of the shared one
    bool stopped = false, last = false, begun = false;  // last: the next expert cannot come yet
    Job j{}, next{};
    for (uint32_t n = 0;; ++n) {
        while (!stopped && (made == n || (made < n+begun+depth && !last))) {
            const uint32_t what = job(base, made, made-n).what;
            clocks.to(0);
            stopped = what & STOP;
            // With separate rows the next job waits for a mover that itself waits for the compute kernel to turn these rows.
            last = (what & LAST) && (NN_SPARSE || (what & SHARED));
            if (!stopped) tiles_of_x(me.i), ++made;
            clocks.to(1);
        }
        if (n == made) break;
        if (!n) PACK((nn::mark(1)));
        j = begun ? next : job(base, n, 0);
        const bool more = ahead && !(j.what & LAST);
        if (more) next = job(base, n+1, 1);
#if NN_SPARSE
        if (j.what & NEW) {
            if (selective && (j.what & TRIM)) {
                if constexpr (makes<Up, cb_weights>) {
                    made_room(down_at);
                    Up::prepare(cb_weights, 0, down_at);
                }
                middle<Up, cb_weights>(j, me.i);
                clocks.to(5);                           // preparing up and making h before down
                begun = true;
            }
            const uint32_t count = first_unit(me.i+1, j.units)-first_unit(me.i, j.units);
            if (count) {
                tiles::turn(count);
                clocks.to(4, count);                    // including the wait for the rows
            }
        }
#endif
        if constexpr (NN_SHARED) if (j.what & SHARED) compute<Shared, cb_shared>(j, next, begun, me.i);
        if (!(j.what & SHARED)) compute<Routed, cb_weights>(j, next, begun, me.i);
        clocks.to(j.what & SHARED ? 3 : 2);
        cb_pop_front(cb_jobs, 1);
        begun = more;
    }
    cb_pop_front(cb_jobs, 1);
    PACK((nn::mark(2)));
    clocks.end();
}
