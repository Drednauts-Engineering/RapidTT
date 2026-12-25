#include "nn_lookup_math.hpp"
#include "nn_lookup_look.hpp"
#include "nn_mark.hpp"

using namespace lookup;

#ifdef TRISC_MATH
namespace {
// The logit of a position that a row does not see. Its weight is 0 also where the row sees nothing at all, for then the largest logit is
// taken for `none`. Where nothing was read the tiles have any bits, and as V some of them are infinite: a sign without a number, in BFP8.
constexpr float nothing = -1e10f, none = -1e9f;

// Keep two constants of exp in registers over the loop; sigmoid_tile_init set up 1/ln(2).
using ckernel::sfpu::EXP_21F_C0, ckernel::sfpu::EXP_21F_C1, ckernel::sfpu::EXP_21F_C2;
sfpi_inline vFloat power(vFloat x, vFloat c0, vFloat c1) { return ckernel::sfpu::_sfpu_exp_21f_bf16_prgm_<true>(x, c0, c1, EXP_21F_C2); }

// A piece and a tile of queries. DST tiles 0..n-1: the products with K, 32 positions in a tile. They become the weights relative to the
// largest logit of the row. Tile 7 gets this logit in the even columns on the left, and in the odd ones the sum of the weights. see: how
// many of the positions each row of the step sees. Only the rows of this list get a part, often one in a tile with seven others.
inline void weigh(uint32_t n, const int32_t* see, uint32_t first, uint32_t last) {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = first*(span/4); g < last*(span/4); ++g) {
        const int32_t seen = see[g/(span/4)];
        vFloat top = nothing;
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 4*n; ++i) {
            vFloat x = load(i/4, at(g, i%4))*(1.f/16);
            // Lane l has column 2l of 16, or 2l+1.
            const int32_t end = seen-int32_t(i/4*32+i%4/2*16+i%2);
            if (end < 16) {
                v_if ((sfpi::vConstTileId & 14) >= greatest<int32_t>(end, 0)) { x = nothing; }
                v_endif;
            }
            store(i/4, at(g, i%4), x);
            top = sfpi::max(top, x);
        }
        top = sfpi::max(highest(top), none);
        store(7, at(g, 0), top);
        vFloat sum = 0.f, c0 = EXP_21F_C0, c1 = EXP_21F_C1;
#pragma GCC unroll 1
        for (uint32_t i = 0; i < 4*n; ++i) {
            const vFloat y = power(load(i/4, at(g, i%4))-top, c0, c1);
            store(i/4, at(g, i%4), y);
            sum += y;
        }
        store(7, at(g, 1), across(sum));
    }
    end();
}

// The parts of a row and a KV head. DST tile 0: the sum of V so far, 1: the largest logit and the sum of the weights, 2: parts of sums of
// V, 3: logits and weights of twice as many parts. A part has span/4 groups of four rows.
constexpr uint32_t groups = span/4;

inline void largest(bool start, uint32_t n) {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        vFloat top = none;
        if (!start) top = load(1, at(g, 0));
#pragma GCC unroll 1
        for (uint32_t i = 0; i < n; ++i) top = sfpi::max(top, vFloat(load(3, at(i%stack*groups+g, i/stack*2))));
        store(1, at(g, 0), top);
    }
    end();
}

inline void add(bool start, uint32_t right, uint32_t n) {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        if (start) {
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(0, at(g, k), 0.f);
        }
        vFloat c0 = EXP_21F_C0, c1 = EXP_21F_C1, sum = 0.f, top = load(1, at(g, 0));
        if (!start) sum = load(1, at(g, 1));
#pragma GCC unroll 1
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t from = i*groups+g;
            const vFloat by = power(load(3, at(from, 2*right))-top, c0, c1);
            sum = load(3, at(from, 2*right+1))*by+sum;
#pragma GCC unroll 4
            for (uint32_t k = 0; k < 4; ++k) store(0, at(g, k), load(2, at(from, k))*by+load(0, at(g, k)));
        }
        store(1, at(g, 1), sum);
    }
    end();
}

inline void divide() {
    begin();
#pragma GCC unroll 1
    for (uint32_t g = 0; g < groups; ++g) {
        const vFloat inverse = ckernel::sfpu::sfpu_reciprocal_iter<2>(load(1, at(g, 1)));
#pragma GCC unroll 4
        for (uint32_t k = 0; k < 4; ++k) store(0, at(g, k), load(0, at(g, k))*inverse);
    }
    end();
}

// A tile of the line. DST tile 0: the first n rows of it, 1: the gates
inline void gate(uint32_t n) {
    begin();
#pragma GCC unroll 1
    for (uint32_t i = 0; i < line_rows; ++i) {
        const uint32_t g = i/4, place = at(g, i%4);
        vFloat x = load(0, place);
#if NN_GATE
        store(1, place, ckernel::sfpu::_sfpu_sigmoid_<true>(load(1, place)));
        x = load(0, place)*load(1, place);
#endif
        if (4*g+4 > n) {
            v_if (sfpi::vConstTileId >= 16*(int32_t(n)-int32_t(4*g))) { x = 0.f; }
            v_endif;
        }
        store(0, place, x);
    }
    end();
}
}  // namespace
#endif

namespace {
// x times w, or times the transposed tiles of w
inline void product_of(uint32_t x, uint32_t w, bool transposed) {
    reconfig_full_operand(w, x);
    matmul_init(x, w, transposed);
}

// A mover can reuse its scratch page as soon as all three threads have read it. The other two acknowledge their last store
// before the unpacker releases the pages or lets the FPU see the tiles.
inline void help(uint32_t n) {
    if constexpr (every == 4 && COMPILE_FOR_TRISC != 0) return;
    // For a quad only the unpacker is needed. For single positions divide the records among the three threads.
    constexpr uint32_t part = COMPILE_FOR_TRISC, threads = every == 1 ? 3 : 1;
    const uint32_t first = n*part/threads, end = n*(part+1)/threads;
    uint32_t last = 0;
    for (uint32_t v = 0; v < 2; ++v) {
        cb_wait_front(cb_scratch+v, 1);
        const auto address = [](uint32_t cb) {
#if NN_EVERY == 4
            uint32_t at = 0;
            UNPACK((at = get_local_cb_interface(cb).fifo_rd_ptr << cb_addr_shift));
            return at;
#else
            return get_tile_address(cb, 0);
#endif
        };
        const uint32_t room = address(cb_scratch+v), tile = address(v ? cb_values : cb_keys);
        invalidate_l1_cache();
        for (uint32_t i = first; i < end; ++i) {
            const uint32_t r = i*every, base = tile+r/32*tiles*tile_bytes;
            last = arrange<true, 1, by_hand>(room+record*i, base, r/16%2*32+r%16);
        }
    }
    if (last) {
        const uint32_t there = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(last/4*4);
        asm volatile("and x0, x0, %0" : : "r"(there) : "memory");
    }
    nn::mark(12);
    if constexpr (every == 1) {
        if constexpr (COMPILE_FOR_TRISC == 0) {
            (void)mailbox_read(ckernel::ThreadId::MathThreadId);
            (void)mailbox_read(ckernel::ThreadId::PackThreadId);
        } else mailbox_write(ckernel::ThreadId::UnpackThreadId, 1);
    }
    cb_pop_front(cb_scratch, 1), cb_pop_front(cb_scratch+1, 1);
}

inline void look(const Rows& rows, const Plan& plan, const Piece& piece) {
    const List& list = plan.list[piece.list];
    const uint32_t n = chunks == 1 ? 1 : piece.chunks(), end = list.first+list.count;
    help(piece.records(rows.position(plan.copies > 1 ? rows.n-1 : end-1)));
    cb_wait_front(cb_keys, chunks*tiles);
    nn::mark(1);
    for (uint32_t b = list.first/share; b*share < end; ++b) {
        [[maybe_unused]] int32_t see[share];
        const uint32_t first = greatest<uint32_t>(list.first, b*share), last = least(end, (b+1)*share);
        for (uint32_t r = first; r < last; ++r)
            see[r-b*share] = int32_t(least(sees(rows.position(r)), 4*piece.to))-int32_t(4*piece.from);
        product_of(cb_queries, cb_keys, true);
        tile_regs_acquire();
        for (uint32_t c = 0; c < n; ++c)
            for (uint32_t t = 0; t < tiles; ++t) matmul_tiles(cb_queries, cb_keys, (b*kv+piece.v)*tiles+t, c*tiles+t, c);
        MATH((weigh(n, see, first-b*share, last-b*share)));
        tile_regs_commit();
        cb_reserve_back(cb_weights, chunks), cb_reserve_back(cb_tops, 1);
        tile_regs_wait();
        for (uint32_t c = 0; c < n; ++c) pack_tile<true>(c, cb_weights, c);
        pack_tile<true>(7, cb_tops, 0);
        tile_regs_release();
        cb_push_back(cb_weights, chunks), cb_push_back(cb_tops, 1);

        cb_wait_front(cb_weights, chunks), cb_wait_front(cb_values, chunks*tiles);
        product_of(cb_weights, cb_values, false);
        tile_regs_acquire();
        for (uint32_t c = 0; c < n; ++c)
            for (uint32_t t = 0; t < tiles; ++t) matmul_tiles(cb_weights, cb_values, c, c*tiles+t, t);
        pack_to(cb_sums, 0, tiles);
        cb_pop_front(cb_weights, chunks);
    }
    cb_pop_front(cb_keys, chunks*tiles), cb_pop_front(cb_values, chunks*tiles);
    nn::mark(2);
}

// n parts, from tile `base` of cb_parts on
inline void add_up(uint32_t n, uint32_t base) {
    tile_regs_acquire();
    for (uint32_t i = 0; i < n; i += 2*stack) {
        copy_tile(cb_parts, base+deep+i/(2*stack), 3);
        MATH((largest(!i, least(n-i, 2*stack))));
    }
    for (uint32_t i = 0; i < n; i += stack) {
        if (n > 2*stack && i%(2*stack) == 0) copy_tile(cb_parts, base+deep+i/(2*stack), 3);
        copy_tile(cb_parts, base+i/stack, 2);
        MATH((add(!i, i/stack%2, least(n-i, stack))));
    }
    MATH((divide()));
    pack_to(cb_total, 0, 1);
}
}  // namespace

void kernel_main() {
    nn::mark(0);
    const uint32_t me = core();
    const Rows rows;
    if (!rows.n) return;
    const Plan plan(rows, me);
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_queries, cb_keys, cb_weights);
    sigmoid_tile_init();                                    // the constants of the reciprocal, too
    cb_wait_front(cb_queries, blocks*kv*tiles);
    for (uint32_t i = plan.begin(me); i < plan.begin(me+1); ++i) look(rows, plan, plan.piece(i));

    if (me < rows.n*kv*tiles) {
        copy_from(cb_parts);
        cb_wait_front(cb_parts, pairs*room);
        nn::mark(3);
        for (uint32_t i = me; i < rows.n*kv*tiles; i += cores) add_up(plan.parts_of(i), i/cores*room);
        nn::mark(4);
    }
    if (me*each < columns) {
        pack_reconfig_data_format<true>(cb_out);
        cb_wait_front(cb_rows, each);
        nn::mark(5);
        if (NN_GATE) cb_wait_front(cb_gates, each);
        cb_reserve_back(cb_out, each);
        for (uint32_t e = 0; e < least(each, columns-me*each); ++e) {
            tile_regs_acquire();
            copy_from(cb_rows);
            copy_tile(cb_rows, e, 0);
#if NN_GATE
            copy_from(cb_gates);
            copy_tile(cb_gates, e, 1);
#endif
            MATH((gate(rows.n)));
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_out, e);
            tile_regs_release();
        }
        cb_push_back(cb_out, each);
        nn::mark(6);
    }
}
