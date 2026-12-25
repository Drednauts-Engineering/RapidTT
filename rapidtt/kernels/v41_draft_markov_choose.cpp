// The two cores of a card that exchange the best three of each step of the Markov chain with the other card, choose the
// next token and start the scanners (v41_draft_markov_io.cpp) on it. The one that receives on card 0 also writes the page
// with the tokens: of one sequence with the best three of each card (MARKOV_SYNC_INLINE_PACK), of several each has 16 words: five IDs, then the best two scores of every step.
//
// Each direction has a socket and a link of its own:
//   Card 0: TX on (6,0) [edges.local[0,128], link 0], RX on (1,1) [edges.local[1,128], link 1]
//   Card 1: RX on (6,0) [edges.local[0,128], link 0], TX on (1,1) [edges.local[1,128], link 1]
//
// If the rank has one card (MARKOV_SYNC_ALONE), core (6,0) does the work of both without a link: it finds the best three of all
// scanners as TX does, and goes on as RX does when the other card has nothing better.
//
// Mailbox offsets (draft_box = 512 B; [0,80) expert_xcast (X_COUNT=0 root-only), [80,480) proj_cast,
// [480,512) exclusive to v41_draft_markov_choose; every word is reset to 0 before exit):
//   TX core: box + 480 (scanner arrival semaphore, waited == parts, reset to 0)
//   RX core: box + 0 (local TX ready semaphore, waited == 1, reset to 0)
//            box + 480..503 (24 B local top-3 payload [a1_s,a1_id,a2_s,a2_id,a3_s,a3_id], zeroed before exit)
//   alone:   as the TX core
#ifndef MARKOV_SYNC_ALONE
#define MARKOV_SYNC_ALONE 0
#endif
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#if !MARKOV_SYNC_ALONE
#include "api/socket_api.h"
#endif
#include "api/tensor/tensor_accessor.h"
#include "internal/firmware_common.h"
#ifdef ARCH_BLACKHOLE
#include "internal/tt-1xx/cache.h"
#endif

#if !MARKOV_SYNC_ALONE
static_assert(std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>);
static_assert(sizeof(PACKET_HEADER_TYPE) <= 128);
#endif

#ifndef MARKOV_SYNC_MULTI
#define MARKOV_SYNC_MULTI 0
#endif
#ifndef MARKOV_ROW_BASE
#define MARKOV_ROW_BASE 0
#endif
#ifndef MARKOV_TOK_CTRL_OFF
#define MARKOV_TOK_CTRL_OFF 0
#endif
#ifndef __riscv
#ifndef noc_async_read_one_packet
#define noc_async_read_one_packet noc_async_read
#endif
#ifndef noc_async_write_one_packet
#define noc_async_write_one_packet noc_async_write
#endif
#endif

#include "v41_draft_markov_best.hpp"


// The arguments behind those of the socket and the link. Alone they are common ones, with which a launch takes 3 us less.
#if MARKOV_SYNC_ALONE
#define SYNC_ARG(i) get_common_arg_val<uint32_t>(MARKOV_CRA_BASE + i)
#else
#define SYNC_ARG(i) get_arg_val<uint32_t>(4 + i)
#endif

void kernel_main() {
    constexpr uint32_t pitch = 128;
    constexpr uint32_t parts = MARKOV_SYNC_PARTS, psteps = MARKOV_PERSISTENT_STEPS;
#if !MARKOV_SYNC_ALONE
    const uint32_t config = get_arg_val<uint32_t>(0);
    std::size_t arg = 1;
    auto fabric = tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg);
#endif
    const uint32_t box = SYNC_ARG(0);
#if !MARKOV_SYNC_ALONE
    auto* headers = reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(get_write_ptr(1));
#endif

#if MARKOV_SYNC_TX
    // TX core: args [0]=sock_cfg, [1..3]=fabric, then SYNC_ARG [0]=draft_box, [1]=draft_mid, [2]=rx_x, [3]=rx_y
    // Open fabric and reserve socket page immediately so EDM handshake overlaps scanner execution.
    fabric.open();
    auto socket = create_sender_socket_interface(config);
    set_sender_socket_page_size(socket, pitch);
    const auto dest = get_downstream_encoding(socket, 0);
    fabric_set_unicast_route(headers, dest);
    fabric_set_unicast_route(headers + 1, dest);
    const auto downstream_bytes_sent_noc_addr = get_noc_addr(
        dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y, socket.downstream_bytes_sent_addr);
    const auto rx_c = get_virtual_coord_from_worker_logical_coord(SYNC_ARG(2), SYNC_ARG(3));
#else
    // RX core: args [0]=sock_cfg, [1..3]=fabric, then SYNC_ARG [0]=box, [1]=mid, [2]=embed_addr, [3]=tok_in_addr, and on card 0
    // [4]=ids_addr
    static_assert(psteps == MARKOV_SYNC_STEPS);
    const uint32_t mid = SYNC_ARG(1);
    const auto emb_acc = TensorAccessor(TensorAccessorArgs<0, 0>(), SYNC_ARG(2), 512u);
#if MARKOV_TOK_CTRL_OFF
    const auto tok_in_acc = TensorAccessor(TensorAccessorArgs<0, 0>(), SYNC_ARG(3), 1024u);
#elif MARKOV_SYNC_MULTI
    const auto tok_in_acc = TensorAccessor(TensorAccessorArgs<0, 0>(), SYNC_ARG(3), 64u);
#endif
    const uint32_t cb0 = get_write_ptr(0);
    const uint32_t emb_buf = cb0 + 640u;
    const uint32_t wake_addr = cb0 + 1152u;
    auto* wake_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wake_addr);

    // To all cores in two steps: RX tells the first core of every row, and these tell the others of their row, to the right on NoC 0.
    auto bcast_leaders = [&](uint32_t src_addr, uint32_t dst_addr, uint32_t bytes) {
        for (uint32_t y = 0; y < MARKOV_SCAN_ROWS; ++y) {
            const auto v = get_virtual_coord_from_worker_logical_coord(0u, y);
            noc_async_write_one_packet(src_addr, get_noc_addr(v.x, v.y, dst_addr), bytes);
        }
    };
    auto bcast_emb = [&](uint32_t tok_id, uint32_t step_seq) {
        const uint32_t safe_tok = tok_id < MARKOV_SYNC_VOCAB ? tok_id : 0u;
        noc_async_read_one_packet(emb_acc.get_noc_addr(safe_tok), emb_buf, 512u);
        noc_async_read_barrier();
        bcast_leaders(emb_buf, mid, 512u);
        noc_async_write_barrier();
        *wake_ptr = step_seq;
        const uint32_t wake = *wake_ptr;            // is in L1 before the NoC reads it
        asm volatile("and x0, x0, %0" : : "r"(wake) : "memory");
        bcast_leaders(wake_addr, box + 480u, 4u);
        noc_async_write_barrier();
    };

    // Issue seed token read first, overlap with fabric open, then broadcast step-0 emb[tok[0]] to all scanners.
#if MARKOV_SYNC_MULTI
    noc_async_read_one_packet(tok_in_acc.get_noc_addr(MARKOV_ROW_BASE / MARKOV_SYNC_STEPS), wake_addr, 4u);
#elif MARKOV_TOK_CTRL_OFF
    noc_async_read_one_packet(tok_in_acc.get_noc_addr(0, MARKOV_TOK_CTRL_OFF), wake_addr, 4u);
#endif
#if !MARKOV_SYNC_ALONE
    fabric.open();
    auto socket = create_receiver_socket_interface(config);
    set_receiver_socket_page_size(socket, pitch);
    fabric_set_unicast_route(headers, socket);
    const auto upstream_bytes_acked_noc_addr = get_noc_addr(
        socket.d2d.upstream_noc_x, socket.d2d.upstream_noc_y, socket.d2d.upstream_bytes_acked_addr);
#endif
    noc_async_read_barrier();
#ifdef ARCH_BLACKHOLE
    invalidate_l1_cache();
#endif
    uint32_t toks[MARKOV_SYNC_STEPS];
    toks[0] = *wake_ptr;
    bcast_emb(toks[0], 1u);

#if MARKOV_SYNC_INLINE_PACK
    constexpr uint32_t ids_bytes = (1 + 4 * MARKOV_SYNC_STEPS) * pitch;
    const auto ids_acc = TensorAccessor(TensorAccessorArgs<0, 0>(), SYNC_ARG(4), ids_bytes);
#elif MARKOV_SYNC_MULTI && MARKOV_SYNC_CARD == 0
    const auto ids_acc = TensorAccessor(TensorAccessorArgs<0, 0>(), SYNC_ARG(4), 64u);
    static_assert(psteps <= 5);
    uint32_t scores[2 * psteps];
#endif
#if !MARKOV_SYNC_ALONE
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box);
    auto* loc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 480);
#endif
#endif

    for (uint32_t step = 0; step < psteps; ++step) {
#if MARKOV_SYNC_TX
        socket_reserve_pages(socket, 1);
#endif
#if MARKOV_SYNC_TX || MARKOV_SYNC_ALONE
        // Wait for all `parts` windows of 640 columns: the scanners write a 24B slot for each into our L1 draft_mid.
        auto* scan_flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(box + 480);
        noc_semaphore_wait(scan_flag, parts);
        noc_semaphore_set(scan_flag, 0);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        asm volatile("" ::: "memory");
        const auto* buf = reinterpret_cast<const uint32_t*>(SYNC_ARG(1));
#if MARKOV_SYNC_TX
        const uint32_t pkt_addr = get_write_ptr(0);
#endif

        uint32_t m1_s, m1_id, m2_s, m2_id, m3_s, m3_id;
        markov_best<parts>(buf, m1_s, m1_id, m2_s, m2_id, m3_s, m3_id);
#endif
#if MARKOV_SYNC_TX
        // Pack 128B metadata packet [m1_s, m1_id, m2_s, m2_id, m3_s, m3_id, ...].
        auto* pkt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pkt_addr);
        pkt[0] = m1_s;
        pkt[1] = m1_id;
        pkt[2] = m2_s;
        pkt[3] = m2_id;
        pkt[4] = m3_s;
        pkt[5] = m3_id;

        // Send 128B packet over already-open fabric first to minimize inter-card critical path.
        const auto target = get_noc_addr(dest.d2d.downstream_noc_x, dest.d2d.downstream_noc_y,
                                         socket.downstream_fifo_addr + socket.write_ptr);
        headers->to_noc_unicast_write(NocUnicastCommandHeader{target}, pitch);
        fabric.wait_for_empty_write_slot();
        fabric.send_payload_without_header_non_blocking_from_address(pkt_addr, pitch);
        fabric.send_payload_flush_blocking_from_address(reinterpret_cast<uintptr_t>(headers), sizeof(*headers));
        socket_push_pages(socket, 1);
        (headers + 1)->to_noc_unicast_inline_write(
            NocUnicastInlineWriteCommandHeader{downstream_bytes_sent_noc_addr, socket.bytes_sent});
        fabric.wait_for_empty_write_slot();
        fabric.send_payload_flush_blocking_from_address(reinterpret_cast<uintptr_t>(headers + 1), sizeof(*headers));

        // Deliver local top-3 (24 B) to our card's RX core at box + 480, then notify box + 0.
        noc_async_write(pkt_addr, get_noc_addr(rx_c.x, rx_c.y, box + 480), 24);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(rx_c.x, rx_c.y, box), 1);
        noc_async_atomic_barrier();
#else
#if MARKOV_SYNC_ALONE
        const uint32_t l1_s = m1_s, l1_id = m1_id;
        constexpr uint32_t p1_s = 0xff800000u, p1_id = 0xffffffffu;  // below every score
        [[maybe_unused]] const uint32_t l2_s = m2_s;
        [[maybe_unused]] constexpr uint32_t p2_s = p1_s;
#if MARKOV_SYNC_INLINE_PACK
        const uint32_t l2_id = m2_id;
        const uint32_t l3_s = m3_s, l3_id = m3_id;
        constexpr uint32_t p2_id = p1_id, p3_s = p1_s, p3_id = p1_id;
#endif
#else
        socket_wait_for_pages(socket, 1);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const auto* peer = reinterpret_cast<const uint32_t*>(socket.read_ptr);
        const uint32_t p1_s = peer[0], p1_id = peer[1];
        [[maybe_unused]] const uint32_t p2_s = peer[2];
#if MARKOV_SYNC_INLINE_PACK
        const uint32_t p2_id = peer[3];
        const uint32_t p3_s = peer[4], p3_id = peer[5];
#endif
        socket_pop_pages(socket, 1);
        fabric_socket_notify_sender_stateful(socket, fabric, headers, upstream_bytes_acked_noc_addr);

        noc_semaphore_wait(flag, 1);
        noc_semaphore_set(flag, 0);
#ifdef ARCH_BLACKHOLE
        invalidate_l1_cache();
#endif
        const uint32_t l1_s = loc[0], l1_id = loc[1];
        [[maybe_unused]] const uint32_t l2_s = loc[2];
#if MARKOV_SYNC_INLINE_PACK
        const uint32_t l2_id = loc[3];
        const uint32_t l3_s = loc[4], l3_id = loc[5];
#endif
        for (uint32_t i = 0; i < 6; ++i) loc[i] = 0;
#endif

        const uint32_t a1_s = MARKOV_SYNC_CARD == 0 ? l1_s : p1_s;
        const uint32_t a1_id = MARKOV_SYNC_CARD == 0 ? l1_id : p1_id;
        const uint32_t b1_s = MARKOV_SYNC_CARD == 0 ? p1_s : l1_s;
        const uint32_t b1_id = MARKOV_SYNC_CARD == 0 ? p1_id : l1_id;
        const uint32_t ka1 = score_key(a1_s), kb1 = score_key(b1_s);
        uint32_t best_s, best_id;
        if (ka1 > kb1 || (ka1 == kb1 && a1_id <= b1_id)) {
            best_s = a1_s;
            best_id = a1_id;
        } else {
            best_s = b1_s;
            best_id = b1_id;
        }
        if (best_s == 0x7f800000u) best_id = 0xffffffffu;
        else if (best_s == 0xff800000u) best_id = 0;

        // Wake all scanners for step + 1 at once before DRAM pair writes so DRAM write overlaps step + 1.
        if (step + 1u < psteps) {
            toks[step + 1u] = best_id;
            bcast_emb(best_id, step + 2u);
        }

#if MARKOV_SYNC_INLINE_PACK
        static_assert(MARKOV_SYNC_CARD == 0);
        const uint32_t a2_s = l2_s, a2_id = l2_id, a3_s = l3_s, a3_id = l3_id;
        const uint32_t b2_s = p2_s, b2_id = p2_id, b3_s = p3_s, b3_id = p3_id;
        const uint32_t p2a_s = (best_id == a1_id) ? a2_s : a1_s;
        const uint32_t p2a_id = (best_id == a1_id) ? a2_id : a1_id;
        const uint32_t p2b_s = (best_id == b1_id) ? b2_s : b1_s;
        const uint32_t p2b_id = (best_id == b1_id) ? b2_id : b1_id;

        uint32_t r3_s = 0xff800000u, r3_id = 0xffffffffu, r3_k = 0x007fffffu;
        if (best_s != 0x7f800000u && best_s != 0xff800000u) {
            const uint32_t kp2a = score_key(p2a_s), kp2b = score_key(p2b_s);
            const uint32_t r2_id = (kp2a > kp2b || (kp2a == kp2b && p2a_id <= p2b_id)) ? p2a_id : p2b_id;
            const uint32_t cand_s[6] = {a1_s, a2_s, a3_s, b1_s, b2_s, b3_s};
            const uint32_t cand_i[6] = {a1_id, a2_id, a3_id, b1_id, b2_id, b3_id};
            for (uint32_t c = 0; c < 6; ++c) {
                const uint32_t id = cand_i[c];
                if (id == best_id || id == r2_id) continue;
                const uint32_t s = cand_s[c];
                const uint32_t k = score_key(s);
                if (k > r3_k || (k == r3_k && id < r3_id)) {
                    r3_s = s;
                    r3_id = id;
                    r3_k = k;
                }
            }
        }
        noc_async_writes_flushed();
        auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0);
        for (uint32_t i = 0; i < 128; ++i) out[i] = 0;
        out[0] = a1_s;  out[1] = a1_id;  out[2] = r3_s; out[3] = r3_id;
        out[32] = b1_s; out[33] = b1_id;
        out[64] = p2a_s; out[65] = p2a_id;
        out[96] = p2b_s; out[97] = p2b_id;
        noc_async_write(cb0, ids_acc.get_noc_addr(0, (1u + 4u * step) * pitch), 512u);

        if (step + 1u == psteps) {
            auto* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0 + 512u);
            for (uint32_t i = 0; i < 32; ++i) hdr[i] = 0;
            bool invalid = toks[0] >= MARKOV_SYNC_VOCAB;
            for (uint32_t r = 0; r < MARKOV_SYNC_STEPS; ++r) {
                const uint32_t tk = (r + 1u < MARKOV_SYNC_STEPS) ? toks[r + 1u] : best_id;
                invalid = invalid || tk >= MARKOV_SYNC_VOCAB;
                hdr[r] = invalid ? 0xffffffffu : tk;
            }
            noc_async_write(cb0 + 512u, ids_acc.get_noc_addr(0, 0), pitch);
        }
#elif MARKOV_SYNC_MULTI && MARKOV_SYNC_CARD == 0
        if constexpr (MARKOV_SYNC_CARD == 0) {
            const uint32_t left = best_id == a1_id ? l2_s : a1_s, right = best_id == a1_id ? b1_s : p2_s;       // what is left on each card
            scores[2 * step] = best_s;
            scores[2 * step + 1] = score_key(left) > score_key(right) ? left : right;
            if (step + 1u == psteps) {
                noc_async_writes_flushed();
                auto* hdr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb0);
                for (uint32_t i = 0; i < 16u; ++i) hdr[i] = 0u;
                bool invalid = toks[0] >= MARKOV_SYNC_VOCAB;
                for (uint32_t r = 0; r < MARKOV_SYNC_STEPS; ++r) {
                    const uint32_t tk = (r + 1u < MARKOV_SYNC_STEPS) ? toks[r + 1u] : best_id;
                    invalid = invalid || tk >= MARKOV_SYNC_VOCAB;
                    hdr[r] = invalid ? 0xffffffffu : tk;
                }
                for (uint32_t i = 0; i < 2 * psteps; ++i) hdr[5 + i] = scores[i];
                const uint32_t last = hdr[4 + 2 * psteps];     // wait for the last score in L1 before the NoC reads it
                asm volatile("and x0, x0, %0" : : "r"(last) : "memory");
                noc_async_write_one_packet(cb0, ids_acc.get_noc_addr(MARKOV_ROW_BASE / MARKOV_SYNC_STEPS), 64u);
                noc_async_write_barrier();
            }
        }
#endif
#endif
    }

#if !MARKOV_SYNC_ALONE
    update_socket_config(socket);
    fabric.close();
#endif
#if !MARKOV_SYNC_TX
    noc_async_write_barrier();
#endif
}
