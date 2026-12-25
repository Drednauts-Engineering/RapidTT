#include "api/dataflow/dataflow_api.h"
#include "v41_stripes.hpp"
#ifdef RAPIDTT_HEAD_L1
#include "v41_attention_slab.hpp"
#endif
#ifndef RAPIDTT_CRUSH_LINEAR
#define RAPIDTT_CRUSH_LINEAR 0
#endif
#ifndef RAPIDTT_COMPRESS_STREAM
#define RAPIDTT_COMPRESS_STREAM 0
#endif
// 1: the weights come through the deep pipeline of v41_weight_stream_pipeline.hpp, with RAPIDTT_PROJ_* of weight_stream.py, and both movers
// turn rows into tiles. The reads of the activation are issued first: the weights queue behind them in DRAM.
#ifndef RAPIDTT_PROJ
#define RAPIDTT_PROJ 0
#endif
#ifndef RAPIDTT_LINEAR2
#define RAPIDTT_LINEAR2 0
#endif
#if RAPIDTT_PROJ
#include "v41_weight_stream_pipeline.hpp"
#else
#include "v41_weight_stream_pages.hpp"
#endif
// 1: the activation of this static projection is read once per core rectangle by its root and
// multicast into every CB0 (v41_input_cast.hpp, RAPIDTT_CAST_* in weight_stream.py). Needs RAPIDTT_PROJ.
#ifndef RAPIDTT_CAST
#define RAPIDTT_CAST 0
#endif
// Bursts of weights a peer publishes while it waits for the multicast activation (v41_weight_stream_pipeline.hpp ahead()).
#ifndef RAPIDTT_CAST_AHEAD
#define RAPIDTT_CAST_AHEAD 0
#endif
#if RAPIDTT_CAST
#include "v41_input_cast.hpp"
#endif

// The place of the first output stripe in the buffer of O_a, which can have those of several programs.
#ifndef RAPIDTT_OUT_STRIPE
#define RAPIDTT_OUT_STRIPE 0
#endif

// The same captured program accepts a new list of weight addresses and row
// maps every step. Dense GDDR pages contain eight native tiles.
// Odd pitches stagger the banks for simultaneous reads from successive stripes.
void kernel_main() {
    constexpr uint32_t side = get_compile_time_arg_val(0);
    constexpr uint32_t blocks = get_compile_time_arg_val(1);
    constexpr uint32_t mode = get_compile_time_arg_val(2);
    constexpr uint32_t groups = get_compile_time_arg_val(3);
    constexpr bool gate = mode == 1;
    constexpr bool down = mode == 2;
    constexpr bool intermediate = mode == 3;
    constexpr bool query = mode == 5;
    constexpr uint32_t stripe_bytes = down ? 128 : 64;
    constexpr uint32_t xt = blocks*8;
    constexpr uint32_t m = RAPIDTT_ROWS;
    static_assert(m && m <= 32 && (m & (m-1)) == 0);
    constexpr uint32_t face = m < 16 ? m : 16;
#if RAPIDTT_MIDTILES
    constexpr uint32_t per_page = RAPIDTT_MIDTILES;
    constexpr uint32_t tile_bytes = m*64;
    constexpr uint32_t mid_pitch = per_page*tile_bytes;
    static_assert(m > 1 && m <= 8);
    static_assert(bool(RAPIDTT_WORKERS) == (gate || down));
    static_assert(RAPIDTT_BF16_CB ? (query || intermediate || gate) : ((mode == 4 || down) && groups == 1));
    static_assert(mid_pitch % 64 == 0 && mid_pitch <= NOC_MAX_BURST_SIZE);
    static_assert((query ? 40u : RAPIDTT_BF16_CB ? RAPIDTT_STRIPES : xt) % per_page == 0);
#endif
    constexpr auto xa = TensorAccessorArgs<4>();
    constexpr auto ya = TensorAccessorArgs<decltype(xa)::next_compile_time_args_offset()>();
#if !RAPIDTT_JOB_KNOWN
    constexpr auto ja = TensorAccessorArgs<decltype(ya)::next_compile_time_args_offset()>();
#endif
#if !RAPIDTT_WORKERS
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(0));
    const auto y = TensorAccessor(ya, get_arg_val<uint32_t>(1));
#endif
#if !RAPIDTT_JOB_KNOWN
    const auto jobs = TensorAccessor(ja, get_arg_val<uint32_t>(2));
#endif
#if RAPIDTT_WORKERS
    StripeCursor cursor{get_arg_val<uint32_t>(3)};
    constexpr uint32_t stop = RAPIDTT_STRIPES;
    constexpr uint32_t step = RAPIDTT_WORKERS;
#else
    const uint32_t first_stripe = get_arg_val<uint32_t>(3);
    const uint32_t stop = first_stripe + get_arg_val<uint32_t>(4);
    constexpr uint32_t step = 1;
#endif
    const uint32_t group = get_arg_val<uint32_t>(5);
    constexpr bool input_side = side == 0;
#if !RAPIDTT_PROJ
    // Rows of the activation before they are tiles.
    [[maybe_unused]] const uint32_t staging = get_write_ptr(2);
#endif
#if !RAPIDTT_JOB_KNOWN
    const auto meta = get_write_ptr(7+side);
#endif
    const uint32_t count = get_arg_val<uint32_t>(6);
    for (uint32_t job = 0; job < count; ++job) {
#if RAPIDTT_WORKERS
        const uint32_t first_stripe = cursor.next();
        if (first_stripe >= stop) continue;
#endif
#if RAPIDTT_JOB_KNOWN
        static_assert(!RAPIDTT_WORKERS && !gate);
        const auto* info = reinterpret_cast<const volatile uint32_t*>(get_common_arg_addr(0));
#else
        noc_async_read_page(job, jobs, meta);
        noc_async_read_barrier();
        const auto* info = reinterpret_cast<const volatile uint32_t*>(meta);
#endif
        if constexpr (side == 1 && gate) {
            // Compute takes the coefficients of the rows from the writer's page of the job, which stays until the last output.
            cb_reserve_back(10, 1);
            cb_push_back(10, 1);
        }
        const uint32_t first = info[3], rows = info[4];
#if RAPIDTT_LINEAR2
        // Second matrix rows start gate_rows below the first in the joined
        // output; stripes 16..31 read info[1] instead of info[0].
        const uint32_t gate_rows = get_arg_val<uint32_t>(9);
        static_assert(mode == 0 && groups == 1 && RAPIDTT_STRIPES == 32 && RAPIDTT_WEIGHT_PAGE == 16384);
#endif
#if RAPIDTT_WORKERS && RAPIDTT_MIDTILES
        // Static shared buffers have their actual pitches in xa/ya. Keep
        // job addresses; word 75 is a tiled edge, not a row.
        const auto x = TensorAccessor(xa, info[down ? 75 : 74]);
        const auto y = TensorAccessor(ya, info[down ? 76 : 75]);
#elif RAPIDTT_WORKERS
        // One row: a page of these tensors is a row.
        const auto x = TensorAccessor(xa, info[down ? 75 : 74], xt*64);
        const auto y = TensorAccessor(ya, info[down ? 76 : 75], RAPIDTT_STRIPES*stripe_bytes);
#endif
#if RAPIDTT_PROJ
#if RAPIDTT_WORKERS
        // Static shared expert only. Idle workers skipped above. Keep the
        // native round-robin ownership, and Gate then Up on the same K row.
        static_assert((gate || down) && RAPIDTT_MIDTILES && RAPIDTT_PROJ_LAG == 0);
        ProjStream<blocks, side, gate, step> reader{info[down ? 2 : 0], first_stripe,
            (stop-first_stripe+step-1)/step, gate ? info[1] : 0};
#else
        static_assert(!gate && !down && (query || intermediate || mode == 4 || RAPIDTT_COMPRESS_STREAM || RAPIDTT_CRUSH_LINEAR));
#if RAPIDTT_LINEAR2
        // The two F32 outputs have distinct BF16 matrix bases. Exactly
        // 32 workers, each with one stripe, so no run can cross the join.
        ProjStream<blocks, side> reader{info[first_stripe/16], first_stripe%16, stop-first_stripe};
#else
        constexpr uint32_t matrix = mode == 4 ? 1 : 0;
        ProjStream<blocks, side> reader{info[matrix], first_stripe, stop-first_stripe};
#endif
#endif
        // Rows of the activation before they are tiles, for both movers.
        [[maybe_unused]] const uint32_t staging = get_write_ptr(2);
#else
        constexpr uint32_t matrix = down ? 2 : (mode == 4 ? 1 : 0);
        NativeStream<blocks, side, gate> reader{info[matrix], gate ? info[1] : 0};
        reader.prefetch(xa, first_stripe);
#endif
#if RAPIDTT_PROJ
        // Weights are already streaming: every read of the activation path carries its own transaction
        // id and barrier (a plain barrier would also wait for the weight bursts in flight).
#if RAPIDTT_CAST
        // One read of the activation per core rectangle, multicast into every CB0 (v41_input_cast.hpp). DM0
        // is the NoC 0 mover: it alone runs the protocol and publishes CB0; DM1 only streams weights.
        static_assert(noc_index == 0 || !input_side, "the activation multicast runs on NoC 0");
        if constexpr (!input_side) {
#ifdef RAPIDTT_CAST_DUAL_ROOT
            // Dual-NoC root activation read: root's side 1 (NoC1) reads the second half of the
            // tiled activation directly into CB0 in parallel with side 0 (NoC0), signaling CB3.
            if (get_arg_val<uint32_t>(11) == 0) {
                constexpr uint32_t image = xt*m*64;
                const uint32_t dst = get_write_ptr(0);
                noc_async_read_set_trid(proj::STAGE_TRID);
#if defined(TURBO_QA)
                static_assert(query && m==8 && image==16*5120);
                for (uint32_t i=8;i<16;++i) {
                    const auto c=get_virtual_coord_from_worker_logical_coord(i%11,i/11);
                    noc_async_read_one_packet(get_noc_addr(c.x,c.y,get_arg_val<uint32_t>(12)),dst+i*5120,5120);
                }
#elif defined(RAPIDTT_HEAD_L1) && RAPIDTT_BF16_CB
                static_assert(intermediate && blocks == 16 && groups == 2*dsa_l1::parts && image%8192 == 0);
                for (uint32_t p = image/2; p < image; p += 4096)
                    noc_async_read_one_packet(dsa_l1::middle(get_arg_val<uint32_t>(12), group*image+p), dst+p, 4096);
#elif RAPIDTT_MIDTILES && !RAPIDTT_BF16_CB
#ifdef RAPIDTT_TP_PAIR
                constexpr uint32_t half = xt/per_page/2;
                static_assert(half*2*per_page == xt && mid_pitch == 2048);
                const auto hi = TensorAccessor(xa, get_arg_val<uint32_t>(7), mid_pitch);
                for (uint32_t p = 0; p < half; ++p)
                    noc_async_read_one_packet(hi.get_noc_addr(p), dst+(half+p)*mid_pitch, mid_pitch);
#else
                constexpr uint32_t total_pages = xt/per_page, half_pages = total_pages/2;
                for (uint32_t p = half_pages; p < total_pages; ++p)
                    noc_async_read_one_packet(x.get_noc_addr(p), dst+p*mid_pitch, mid_pitch);
#endif
#endif
                reader.prime(xa);
                noc_async_read_barrier_with_trid(proj::STAGE_TRID);
                cb_reserve_back(3, 1);
                cb_push_back(3, 1);
            } else {
                reader.prime(xa);
            }
#else
            reader.prime(xa);
#endif
        } else {
            constexpr uint32_t W = RAPIDTT_CAST_W, H = RAPIDTT_CAST_H, image = xt*m*64;
            const uint32_t packed = get_arg_val<uint32_t>(10);
            const pcast::Cast<W, H> cast{get_arg_val<uint32_t>(9) + pcast::BASE + RAPIDTT_CAST_KIND*pcast::BLOCK,
                                         packed & 0xff, packed >> 8, get_arg_val<uint32_t>(11)};
            cb_reserve_back(0, xt);
            const uint32_t dst = get_write_ptr(0);
#ifdef RAPIDTT_CAST_DUAL_ROOT
            // The image is in tiles already: the root reads it, its other mover the second half, and multicasts it in parts as they come.
#if defined(TURBO_QA)
            static_assert(query && m==8 && image==16*5120);
            constexpr uint32_t piece = 5120, mine = 8;
            const auto from = [&](uint32_t i) {
                const auto c=get_virtual_coord_from_worker_logical_coord(i%11,i/11);
                return get_noc_addr(c.x,c.y,get_arg_val<uint32_t>(12));
            };
#elif defined(RAPIDTT_HEAD_L1) && RAPIDTT_BF16_CB
            static_assert(intermediate && blocks == 16 && groups == 2*dsa_l1::parts && image%8192 == 0);
            constexpr uint32_t piece = 4096, mine = image/2/piece;
            const auto from = [&](uint32_t i) { return dsa_l1::middle(get_arg_val<uint32_t>(12), group*image+i*piece); };
#else
            static_assert(RAPIDTT_MIDTILES && !RAPIDTT_BF16_CB);
#ifdef RAPIDTT_TP_PAIR
            static_assert(xt/per_page/2*2*per_page == xt && mid_pitch == 2048);
#endif
            constexpr uint32_t piece = mid_pitch, mine = xt/per_page/2;
            const auto from = [&](uint32_t i) { return x.get_noc_addr(i); };
#endif
            constexpr uint32_t cut = mine >= 4 ? mine/2 : 0;            // pieces of the first part, if the first half is two
            constexpr uint32_t ends[] = {cut*piece, mine*piece, image}, begin = cut ? 0 : 1, parts = 3-begin;
            static_assert(cut*piece % (m*64) == 0 && mine*piece % (m*64) == 0);
            // of the parts so far: how many tiles
            const auto tiles = [&](uint32_t n) { return n ? ends[begin+n-1]/(m*64) : 0; };
            [[maybe_unused]] uint32_t early = 0;
            const auto weights = [&] {                                  // so that compute has weights for the parts that are there
#if RAPIDTT_CAST_AHEAD
                if (early < RAPIDTT_CAST_AHEAD && reader.ready()) {
                    reader.step(xa);
                    ++early;
                    return true;
                }
#endif
                return false;
            };
            if (cast.root()) {
                for (uint32_t i = 0; i < mine; ++i) {
                    noc_async_read_set_trid(i < cut ? proj::STAGE_TRID : proj::NEXT_TRID);
                    noc_async_read_one_packet(from(i), dst+i*piece, piece);
                }
                reader.prime(xa);
                cast.wait_peers();
                for (uint32_t n = 0; n < parts; ++n) {
                    if (n+1 < parts) {
                        noc_async_read_barrier_with_trid(begin+n ? proj::NEXT_TRID : proj::STAGE_TRID);
                    } else {
                        cb_wait_front(3, 1);
                        cb_pop_front(3, 1);
                    }
                    cb_push_back(0, tiles(n+1)-tiles(n));
                    cast.publish_next(dst, tiles(n)*m*64, (tiles(n+1)-tiles(n))*m*64, n+1);
                    while (weights()) {}
                }
                cast.publish_end();
            } else {
                cast.announce();
                reader.prime(xa);
                for (uint32_t seen = 0; seen < parts; ) {
                    const uint32_t now = cast.landed();
                    if (now != seen) cb_push_back(0, tiles(now)-tiles(seen));
                    else weights();
                    seen = now;
                }
                cast.taken();
            }
#else
#if (RAPIDTT_MIDTILES && !RAPIDTT_BF16_CB) || RAPIDTT_ROWS == 1
            // The image is already CB0 (tile order from the previous program's pack, or one row-major
            // row of a one-row tile): the root reads it from DRAM and multicasts it; peers never read.
            if (cast.root()) {
                noc_async_read_set_trid(proj::STAGE_TRID);
#if RAPIDTT_MIDTILES && !RAPIDTT_BF16_CB
#ifdef RAPIDTT_TP_PAIR
                // The two O_a halves are already contiguous runs of 2 KiB
                // pages. Join on the multicast root's normal CB0 read, not
                // in another DRAM round trip before this projection.
                constexpr uint32_t half = xt/per_page/2;
                static_assert(half*2*per_page == xt && mid_pitch == 2048);
                const auto hi = TensorAccessor(xa, get_arg_val<uint32_t>(7), mid_pitch);
                for (uint32_t p = 0; p < half; ++p)
                    noc_async_read_one_packet(x.get_noc_addr(p), dst+p*mid_pitch, mid_pitch);
                for (uint32_t p = 0; p < half; ++p)
                    noc_async_read_one_packet(hi.get_noc_addr(p), dst+(half+p)*mid_pitch, mid_pitch);
#else
                for (uint32_t p = 0; p < xt/per_page; ++p)
                    noc_async_read_one_packet(x.get_noc_addr(p), dst+p*mid_pitch, mid_pitch);
#endif
#else
                noc_async_read_page(info[37]*groups+group, x, dst);
#endif
                reader.prime(xa);
                cast.wait_peers();
                noc_async_read_barrier_with_trid(proj::STAGE_TRID);
                cast.publish(dst, image);
            } else {
                cast.announce();
                reader.prime(xa);
#if RAPIDTT_CAST_AHEAD
                reader.ahead(xa, RAPIDTT_CAST_AHEAD, [&] { return cast.pending(); });
#endif
                cast.collect();
            }
#else
            // Row-major BF16 rows (2..8) become face tiles: every core of the rectangle tiles its own
            // run of 64-column slices (pcast::Slices), the peers hand their run to the root's CB0.
            static_assert((RAPIDTT_BF16_CB || RAPIDTT_CRUSH_LINEAR) && RAPIDTT_ROWS >= 2 && RAPIDTT_ROWS <= 8);
            using Tile = pcast::Slices<blocks, m, W*H>;
            const uint32_t lo = Tile::first(cast.index), n = Tile::count(cast.index);
            if (!cast.root()) cast.announce();
            noc_async_read_set_trid(proj::STAGE_TRID);
            for (uint32_t r = 0; r < rows && n; ++r)
                noc_async_read(x.get_noc_addr(info[37+r]*groups+group, lo*128), staging+r*Tile::row_run, n*128);
            reader.prime(xa);
            if (cast.root()) {
                cast.wait_peers();
                cast.go();
            }
            noc_async_read_barrier_with_trid(proj::STAGE_TRID);
            if (cast.root()) {
                Tile::tile(staging, dst+lo*Tile::slice, n, rows);
                cast.wait_arrivals();
                cast.publish(dst, image);
            } else {
                const uint32_t run = staging+Tile::staged_bytes;
                Tile::tile(staging, run, n, rows);
                cast.wait_go();
                if (n) noc_async_write(run, cast.at_root(dst+lo*Tile::slice), n*Tile::slice);
                noc_async_write_barrier();
                cast.arrived();
#if RAPIDTT_CAST_AHEAD
                reader.ahead(xa, RAPIDTT_CAST_AHEAD, [&] { return cast.pending(); });
#endif
                cast.collect();
            }
#endif
            cb_push_back(0, xt);
#endif
        }
#elif RAPIDTT_ROWS == 1
        if constexpr (input_side) {
            cb_reserve_back(0, xt);
            noc_async_read_set_trid(proj::STAGE_TRID);
            // Both faces of a one-row tile are contiguous in row order.
            noc_async_read_page(info[37]*groups+group, x, get_write_ptr(0));
        }
        reader.prime(xa);
        if constexpr (input_side) {
            noc_async_read_barrier_with_trid(proj::STAGE_TRID);
            cb_push_back(0, xt);
        }
#elif defined(RAPIDTT_TILES_L1)
        // The norm has left the rows as tiles in the L1 of 16 cores for Q_a, the same ones: v41_hyper_streams_io.cpp, TURBO_TILE_A. Each mover reads the pieces of eight cores, every worker from
        // another one on. Side 1 hands over through CB3, and side 0 publishes CB0.
        static_assert(RAPIDTT_COMPRESS_STREAM && m == 8 && xt*m*64 == 16*5120);
        {
            if constexpr (input_side) cb_reserve_back(0, xt);
            const uint32_t dst = get_write_ptr(0);
            noc_async_read_set_trid(proj::STAGE_TRID);
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t i = 8*side+(j+first_stripe)%8;
                const auto c = get_virtual_coord_from_worker_logical_coord(i%11, i/11);
                noc_async_read_one_packet(get_noc_addr(c.x, c.y, get_arg_val<uint32_t>(RAPIDTT_TILES_L1)), dst+i*5120, 5120);
            }
            reader.prime(xa);
            noc_async_read_barrier_with_trid(proj::STAGE_TRID);
            if constexpr (side) {
                cb_reserve_back(3, 1);
                cb_push_back(3, 1);
            } else {
                cb_wait_front(3, 1);
                cb_pop_front(3, 1);
                cb_push_back(0, xt);
            }
        }
#else
        // Row-major BF16 rows (2..8) become native face tiles through L1 loopback reads. Both movers
        // work on it: rows [0, share) on side 0, the rest on side 1, each half of the zero faces.
        // Side 1 hands over through CB3; side 0 publishes CB0.
        static_assert((RAPIDTT_BF16_CB || RAPIDTT_COMPRESS_STREAM || RAPIDTT_CRUSH_LINEAR) && RAPIDTT_ROWS >= 2 && RAPIDTT_ROWS <= 8);
        static_assert(32 % NOC_L1_READ_ALIGNMENT_BYTES == 0 && m*32 <= MEM_ZEROS_SIZE);
        {
            constexpr uint32_t faces = 2*xt;
            if constexpr (input_side) cb_reserve_back(0, xt);
            const uint32_t dst = get_write_ptr(0);
            const uint32_t share = (rows+1)/2;
            const uint32_t lo = side ? share : 0, hi = side ? rows : share;
            noc_async_read_set_trid(proj::STAGE_TRID);
            for (uint32_t r = lo; r < hi; ++r)
                noc_async_read_page(info[37+r]*groups+group, x, staging+r*xt*64);
            reader.prime(xa);
            noc_async_read_barrier_with_trid(proj::STAGE_TRID);
            // The weight prefetch above may have changed the transaction id of this mover's read commands.
            noc_async_read_set_trid(proj::STAGE_TRID);
            // BH DRAM reads require matching offsets mod 64: loop back in L1, where 32B face rows align.
            noc_async_read_one_packet_set_state(get_noc_addr(staging), 32);
            for (uint32_t r = lo; r < hi; ++r) {
                const uint32_t in = staging+r*xt*64, out = dst+r*32;
                for (uint32_t f0 = 0; f0 < faces; f0 += proj::CHUNK) {
                    proj::throttle(proj::STAGE_TRID);
#pragma GCC unroll 4
                    for (uint32_t f = f0; f < f0+proj::CHUNK && f < faces; ++f)
                        noc_async_read_one_packet_with_state<false>(in+f*32, out+f*m*32);
                }
            }
            uint32_t issued = (hi-lo)*faces;
            if (rows < m) {
                // One contiguous zero suffix per face on a short job, split between the movers.
                const uint32_t cut = faces/2;
                const uint32_t f0 = side ? cut : 0, f1 = side ? faces : cut;
                noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), (m-rows)*32);
                for (uint32_t f = f0; f < f1; ++f) {
                    if ((f-f0) % proj::CHUNK == 0) proj::throttle(proj::STAGE_TRID);
                    noc_async_read_one_packet_with_state<false>(MEM_ZEROS_BASE, dst+rows*32+f*m*32);
                }
                issued += f1-f0;
            }
            noc_async_read_inc_num_issued(issued);
            noc_async_read_barrier_with_trid(proj::STAGE_TRID);
            if constexpr (side) {
                cb_reserve_back(3, 1);
                cb_push_back(3, 1);
            } else {
                cb_wait_front(3, 1);
                cb_pop_front(3, 1);
                cb_push_back(0, xt);
            }
        }
#endif
#else
        if constexpr (input_side) {
            cb_reserve_back(0, xt);
#if RAPIDTT_MIDTILES && !RAPIDTT_BF16_CB
            // Consume the previous PACK's face order directly, including the
            // final tile of Q_a. No row map, face reconstruction or scratch.
            const uint32_t dst = get_write_ptr(0);
            for (uint32_t p = 0; p < xt/per_page; ++p)
                noc_async_read_one_packet(x.get_noc_addr(p), dst+p*mid_pitch, mid_pitch);
            noc_async_read_barrier();
#else
            auto *act = reinterpret_cast<uint32_t*>(get_write_ptr(0));
            // CB2 has room for eight rows, whose reads are all in flight.
            constexpr uint32_t batch = 8;
            if constexpr (m == 1) {
                // Both faces of a one-row tile are contiguous in row order.
                const uint32_t src = down ? first : info[37];
                noc_async_read_page(src*groups+group, x, get_write_ptr(0));
                noc_async_read_barrier();
            } else for (uint32_t base = 0; base < rows; base += batch) {
                const uint32_t take = rows-base < batch ? rows-base : batch;
                for (uint32_t j = 0; j < take; ++j) {
                    const uint32_t r = base+j;
                    noc_async_read_page(info[37+r]*groups+group, x, staging+j*xt*64);
                }
                noc_async_read_barrier();
#if RAPIDTT_ROWS >= 2 && RAPIDTT_ROWS <= 8
                if constexpr (RAPIDTT_BF16_CB) {
                    // BH DRAM reads require matching offsets mod 64: row 0's
                    // right half cannot land directly in an even-height face.
                    // Loop back in L1, where 32B face rows are aligned at
                    // both ends. CB0's stride is exactly one short face.
                    static_assert(32 % NOC_L1_READ_ALIGNMENT_BYTES == 0 && m*32 <= MEM_ZEROS_SIZE);
                    constexpr uint32_t faces = 2*xt;
                    const uint32_t dst = get_write_ptr(0);
                    noc_async_read_one_packet_set_state(get_noc_addr(staging), 32);
                    for (uint32_t j = 0; j < take; ++j) {
                        const uint32_t in = staging+j*xt*64, out = dst+(base+j)*32;
#pragma GCC unroll 4
                        for (uint32_t f = 0; f < faces; ++f)
                            noc_async_read_one_packet_with_state<false>(in+f*32, out+f*m*32);
                    }
                    const bool pad = base+take == rows && rows < m;
                    if (pad) {
                        // One contiguous zero suffix per face on a short job.
                        noc_async_read_one_packet_set_state(get_noc_addr(MEM_ZEROS_BASE), (m-rows)*32);
                        for (uint32_t f = 0; f < faces; ++f)
                            noc_async_read_one_packet_with_state<false>(MEM_ZEROS_BASE, dst+rows*32+f*m*32);
                    }
                    // Account once. Drain before publishing CB0 or reusing CB2.
                    noc_async_read_inc_num_issued(faces*(take+pad));
                    noc_async_read_barrier();
                    continue;
                }
#endif
                for (uint32_t j = 0; j < take; ++j) {
                    const uint32_t r = base+j;
                    const auto *src = reinterpret_cast<const uint32_t*>(staging+j*xt*64);
                    for (uint32_t i = 0; i < xt; ++i) {
                        auto *dst = act + i*m*16 + (r/16)*256 + (r%16)*8;
                        for (uint32_t v = 0; v < 8; ++v) {
                            dst[v] = src[i*16+v];
                            dst[face*8+v] = src[i*16+v+8];
                        }
                    }
                }
            }
#endif
            cb_push_back(0, xt);
        }
#endif
#if RAPIDTT_PROJ
        // The writer finishes stripe s (wait for its output, write it) only after it has published the
        // bursts of stripe s+RAPIDTT_PROJ_LAG, so the compute never waits for that epilogue to start the
        // next stripe (CB16 holds two stripes). Pass p publishes stripe p; side 1 then finishes p-LAG.
        static_assert(RAPIDTT_PROJ_LAG == 0 || (step == 1 && RAPIDTT_PROJ_LAG == 1));
        for (uint32_t pass = first_stripe; first_stripe < stop && pass < stop + (side ? RAPIDTT_PROJ_LAG : 0); pass+=step) {
            if (pass < stop) reader.stripe(xa);
            if (side == 0 || pass < first_stripe + RAPIDTT_PROJ_LAG) continue;
            [[maybe_unused]] const uint32_t stripe = pass - RAPIDTT_PROJ_LAG;
#else
        for (uint32_t stripe = first_stripe; stripe < stop; stripe += step) {
            reader.read(xa, stripe);
            if (stripe+step < stop) reader.prefetch(xa, stripe+step);
#endif
            if constexpr (side == 1) {
                cb_wait_front(16, 1);
                const auto src = get_read_ptr(16);
#if RAPIDTT_BF16_CB
                static_assert((query && RAPIDTT_BF16_CB == 17) ||
                              ((intermediate || gate) && RAPIDTT_BF16_CB == 16));
                const bool dual = query && stripe < 40;
                if (dual) cb_wait_front(17, 1);
                const auto packed = dual ? get_read_ptr(17) : src;
#if RAPIDTT_MIDTILES
                if (intermediate || gate || dual) {
                    // Inactive rows of CB0 were never staged. Clear both BF16
                    // face tails before publishing the complete tile on replay.
                    static_assert(MEM_ZEROS_SIZE >= m*32);
                    if (rows < m) {
                        const auto zeros = get_noc_addr(MEM_ZEROS_BASE);
#if RAPIDTT_PROJ
                        noc_async_read_set_trid(proj::EDGE_TRID);
#endif
                        noc_async_read(zeros, packed+rows*32, (m-rows)*32);
                        noc_async_read(zeros, packed+(m+rows)*32, (m-rows)*32);
#if RAPIDTT_PROJ
                        noc_async_read_barrier_with_trid(proj::EDGE_TRID);
#else
                        noc_async_read_barrier();
#endif
                    }
                    static_assert(RAPIDTT_OUT_STRIPE % per_page == 0);
                    const auto addr = y.get_noc_addr(stripe/per_page + RAPIDTT_OUT_STRIPE/per_page, (stripe%per_page)*tile_bytes);
                    noc_async_write(packed, addr, tile_bytes);
                }
#endif
#endif
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t row = (r/16)*32 + (r%16);
                    const uint32_t line = src + row*64;
                    if constexpr (query) {
                        // Append the unnormalised Q_a and KV to the output
                        // of Q_b. The next program only needs Q_a in BF16.
                        const auto joined = TensorAccessor(ya, get_arg_val<uint32_t>(7), 34560*4);
                        const auto addr = joined.get_noc_addr(r, (1024+stripe)*128);
                        noc_async_write(line, addr, 64);
                        noc_async_write(line+face*64, addr+64, 64);
                        if (stripe >= 40) continue;
                    }
#if RAPIDTT_BF16_CB
#if !RAPIDTT_MIDTILES
                    // BF16 face rows are 32 bytes. For M=1 the two halves
                    // are already contiguous, so a single NoC write suffices.
                    const auto dest = y.get_noc_addr(first+r, (RAPIDTT_OUT_STRIPE+stripe)*stripe_bytes);
                    const uint32_t left = packed + row*32;
                    if constexpr (m == 1) {
                        noc_async_write(left, dest, 64);
                    } else {
                        noc_async_write(left, dest, 32);
                        noc_async_write(left+face*32, dest+32, 32);
                    }
#endif
#else
#ifdef RAPIDTT_HEAD_L1
                    // A page for each head. The heads of a part are 256 stripes.
                    static_assert(mode == 4 && RAPIDTT_STRIPES == 256*dsa_l1::parts);
                    const uint32_t behind = dsa_l1::parts > 1 ? stripe/256*(dsa_l1::part-16) : 0;
                    const auto dest = dsa_l1::tile(get_arg_val<uint32_t>(12), dsa_l1::raw, r*16+stripe/16+behind)
                                      + stripe%16*128;
#elif RAPIDTT_TP_WIRE
                    // A leaf need not stage its output as a second row
                    // buffer. Every FP32 stripe fits inside one wire page.
                    const uint32_t word = (first+r)*RAPIDTT_STRIPES + stripe;
                    const auto dest = y.get_noc_addr(word/16, (word%16)*128);
#elif RAPIDTT_LINEAR2
                    const auto dest = y.get_noc_addr(first+r+(stripe >= 16 ? gate_rows : 0), (stripe & 15)*128);
#else
                    const auto dest = y.get_noc_addr(first+r, (RAPIDTT_OUT_STRIPE+stripe)*128);
#endif
                    noc_async_write(line, dest, 64);
                    noc_async_write(line+face*64, dest+64, 64);
#endif
                }
                noc_async_write_barrier();
#if RAPIDTT_BF16_CB
                if (dual) cb_pop_front(17, 1);
#endif
                cb_pop_front(16, 1);
            }
        }
    }
#if RAPIDTT_PROJ
    // Every burst and staging read has been waited for; later programs on this mover issue untagged reads.
    noc_async_read_set_trid(0);
#endif
}
