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
#include "nn_experts_sum.hpp"
#include "nn_bfp.hpp"

// What a core computes as a worker and as a home (nn_experts_sum.hpp). The unpacker sees what has come. It chooses what to do next, and tells the
// other two. It chooses only what needs nothing more to come, and for which there is room.
using namespace experts;

namespace {
using Routed = TimesUpper<NN_KIND>;
using Shared = TimesUpper<NN_SHARED_KIND>;

enum : uint32_t { NOTHING, PAGE, PAGE_SHARED, RUN, END };               // what to do. With a run, how many pairs it has. With a page, if it is the last
constexpr uint32_t kinds = 8;

#ifdef TRISC_UNPACK
// Pages of a buffer that have come
inline uint32_t here(uint32_t cb) {
    return uint16_t(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_received_ptr(cb)))-get_local_cb_interface(cb).tiles_acked);
}
inline uint32_t first_word(uint32_t cb) { return *reinterpret_cast<const volatile uint32_t*>(get_tile_l1_byte_address(cb, 0)); }

struct Choice {
    uint16_t begun = 0;                                 // tiles of y
    bool stopped = false, ended = false, turn = false;  // no more pages, no more runs, and the runs are next

    uint32_t page_of_y() {
        if (stopped || !here(cb_pages)) return NOTHING;
        const uint32_t what = first_word(cb_pages);
        if (what & STOP) {
            stopped = true;
            cb_pop_front(cb_pages, 1);
            return NOTHING;
        }
        const uint32_t cb = what & SHARED ? cb_shared : cb_weights;
        const uint16_t there = begun-uint16_t(reg_read(reinterpret_cast<uint32_t>(get_cb_tiles_acked_ptr(cb_y))));
        if (there > (pages_out-1)*piece || here(cb) < slot || here(twin(cb)) < slot) return NOTHING;
        return (what & SHARED ? PAGE_SHARED : PAGE) | (what & LAST ? kinds : 0);
    }
    uint32_t next() {
        for (;;) {
            ckernel::invalidate_data_cache();
            if (!ended && (turn || stopped) && here(cb_runs)) {
                const uint32_t pairs = first_word(cb_runs);
                turn = false;
                if (pairs) return RUN | pairs*kinds;
                ended = true;
                cb_pop_front(cb_runs, 1);
            }
            if (const uint32_t what = page_of_y()) {
                begun += piece;
                turn = true;
                return what;
            }
            turn = true;
            if (stopped && ended) return END;
        }
    }
};
#endif

#ifdef TRISC_PACK
// The pairs first.. of a run, of which DST has as many as it can, are added to the sums of their rows. row: these, in 16 bits
inline void add(const volatile uint16_t* row, uint32_t first, uint32_t pairs) {
    constexpr uint32_t length = 2*piece, bytes = 128*piece;             // what a pair has in DST: rows of 16 numbers. And its sums in FP32
    const uint32_t sums = get_local_cb_interface(cb_sums).fifo_wr_ptr-1, last = first+4*in_tile;
    for (uint32_t k = first, r = 0; k < pairs && k < last; ++k, r += length) {
        TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_W, r/64);
        TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Z, r/16 % 4);
        if constexpr (length < 16) TT_SETADC(p_setadc::PAC, p_setadc::CH_0, p_setadc::SET_Y, r % 16);
        ckernel::packer::program_packer_destination(sums+row[k]*(bytes/16));
        ckernel::ckernel_template::run();
    }
    TTI_SETADCZW(p_setadc::PAC, 0, 0, 0, 0, 0b0101);
}
#endif

// y for the pairs of a page, in rows
template <class Format, uint32_t cb, uint32_t cb_anchors>
void multiply(bool last) {
    cb_wait_front(cb_h, inner);
    cb_reserve_back(cb_y, piece);
    for (uint32_t part = 0; part < piece/go_down; ++part) {
        tile_regs_acquire();
        Format::times(cb_h, 0, cb, part*go_down, go_down, inner, piece);
        Format::times(cb_one, 0, cb_anchors, 0, go_down, 1, go_down);     // to whole steps of the grid
        Format::times(cb_one, 0, cb_anchors, go_down, go_down, 1, go_down);
        tile_regs_commit();
        tile_regs_wait();
        pack_untilize_dest<go_down, piece>(cb_y, 1, part);
        tile_regs_release();
    }
    cb_push_back(cb_y, piece);
    cb_pop_front(cb_h, inner);
    cb_pop_front(cb_pages, 1);
    if (last) {
        cb_pop_front(cb, slot);
        cb_pop_front(twin(cb), slot);
    }
}

void add_run(uint32_t pairs, uint32_t at) {
    const uint32_t tiles = (pairs+in_tile-1)/in_tile;
    cb_wait_front(cb_in, tiles);
    PACK((invalidate_l1_cache()));
    for (uint32_t t = 0; t < tiles; t += 4) {
        tile_regs_acquire();
        for (uint32_t i = 0; i < 4 && t+i < tiles; ++i) copy_tile(cb_in, t+i, i);
        tile_regs_commit();
        tile_regs_wait();
        PACK((add(reinterpret_cast<const volatile uint16_t*>(at+4), t*in_tile, pairs)));
        tile_regs_release();
    }
    cb_pop_front(cb_in, tiles);
    cb_pop_front(cb_runs, 1);
    cb_reserve_back(cb_added, 1);
    cb_push_back(cb_added, 1);
}

// Tiles of y in BF16 from the sums, one row of tiles after the other
void lay_out(uint32_t high) {
    if (!high) return;
    cb_reserve_back(cb_all, high*piece);                // the packer says so when the last run is added
    cb_push_back(cb_all, high*piece);
    cb_wait_front(cb_all, high*piece);
    pack_reconfig_l1_acc(0);
    for (uint32_t t = 0; t < high; ++t) {
        reconfig_data_format_srca(cb_all);
        pack_reconfig_data_format(cb_flat);
        copy_init(cb_all);
        pack_init(cb_flat);
        cb_reserve_back(cb_flat, piece);
        for (uint32_t k = 0; k < piece; k += go_down) {
            tile_regs_acquire();
            for (uint32_t i = 0; i < go_down; ++i) copy_tile(cb_all, t*piece+k+i, i);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < go_down; ++i) pack_tile(i, cb_flat);
            tile_regs_release();
        }
        cb_push_back(cb_flat, piece);

        reconfig_data_format_srca(cb_flat);
        pack_reconfig_data_format(cb_tiles);
        tilize_init(cb_flat, piece, cb_tiles);
        cb_wait_front(cb_flat, piece);
        cb_reserve_back(cb_tiles, piece);
        tilize_block(cb_flat, piece, cb_tiles);
        cb_push_back(cb_tiles, piece);
        tilize_uninit(cb_flat, cb_tiles);
        cb_pop_front(cb_flat, piece);
    }
}
}  // namespace

void kernel_main() {
    const Seat me = seat();
    if (me.block == blocks) return;
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_h, cb_weights, cb_y);
    pack_untilize_dest_init<go_down, piece>(cb_y);
    const uint32_t said = get_tile_address(cb_runs, 0);
    cb_wait_front(cb_one, 1);                           // the second mover has made it, and the anchors
    UNPACK(Choice choice);
    uint32_t before = NOTHING, nth = 0;                 // nth: of the runs
    nn::Clocks clocks;                                  // 0: nothing to do, or no word from the unpacker. 1 to 3: the work. 4: getting ready for another kind
    for (;;) {
        uint32_t what = 0;
        UNPACK(({
            what = choice.next();
            mailbox_write(ckernel::ThreadId::MathThreadId, what);
            mailbox_write(ckernel::ThreadId::PackThreadId, what);
        }))
        MATH((what = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        PACK((what = mailbox_read(ckernel::ThreadId::UnpackThreadId)));
        const uint32_t kind = what % kinds;
        clocks.to(0);
        if (kind == END) break;
        if (before == NOTHING) PACK((nn::mark(1)));
        if (kind != before && kind == RUN) {
            reconfig_data_format_srca(cb_in);
            copy_init(cb_in);
            pack_untilize_uninit(cb_sums);
            pack_reconfig_l1_acc(1);
        } else if (kind != before) {
            if (before == RUN) {
                pack_reconfig_l1_acc(0);
                pack_untilize_dest_init<go_down, piece, false, 32, false, false>(cb_y);
            }
            if (kind == PAGE) {
                reconfig_data_format_srca(cb_weights);
                Routed::start(cb_h, cb_weights, go_down);
            } else if constexpr (NN_SHARED) {
                reconfig_data_format_srca(cb_shared);
                Shared::start(cb_h, cb_shared, go_down);
            }
        }
        if (kind != before) clocks.to(4);
        before = kind;
        if (kind == RUN) {
            add_run(what/kinds, said+nth++ % runs*run_bytes);
        } else if (kind == PAGE) {
            multiply<Routed, cb_weights, cb_anchor>(what/kinds);
        } else if constexpr (NN_SHARED) {
            multiply<Shared, cb_shared, cb_shared_anchor>(what/kinds);
        }
        clocks.to(kind, kind == RUN ? what/kinds : 1);
    }
    PACK((nn::mark(2)));
    if (before != RUN) pack_untilize_uninit(cb_sums);
    const uint32_t high = first_of(me.block+1)-first_of(me.block);
    lay_out(high);
    PACK((nn::mark(3)));
    clocks.to(5, high);
    clocks.end();
}
